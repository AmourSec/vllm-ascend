# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Translate HiSparse's paged, variable-width batches to and from SparseKvPlan."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(do_not_specialize=["requests"])
def _short_indices(ends, lengths, output, requests, REQUEST_TILE: tl.constexpr, K: tl.constexpr):
    row = tl.program_id(0)
    req = tl.arange(0, REQUEST_TILE)
    boundaries = tl.load(ends + req, req < requests, other=2147483647)
    owner = tl.sum((boundaries <= row).to(tl.int32), axis=0)
    end = tl.load(ends + owner, owner < requests, other=0)
    length = tl.load(lengths + owner, owner < requests, other=0)
    visible = tl.where(owner < requests, length - (end - row - 1), 0)
    col = tl.arange(0, K)
    tl.store(output + row * K + col, tl.where(col < visible, col, -1))


def short_ordered_indices(ends, lengths, output):
    """Emit all visible indices when the entire page table has fewer than K tokens."""
    _short_indices[(output.size(0),)](
        ends, lengths, output, lengths.numel(), REQUEST_TILE=triton.next_power_of_2(lengths.numel()), K=2048
    )
    return output


@triton.jit
def _lookup(table, row, tokens, columns, stride, BLOCK: tl.constexpr, HOT: tl.constexpr = False):
    page = tokens // BLOCK
    valid = (tokens >= 0) & (page < columns) & (row >= 0)
    block = tl.load(table + row * stride + page, valid, other=-1)
    return tl.where(block >= (0 if HOT else 1), block * BLOCK + tokens % BLOCK, -1)


@triton.jit
def _try_reserve_prefetch(first, second, third, control, ticket, SNAPSHOT: tl.constexpr):
    previous = tl.load(control).to(tl.uint64)
    active = (previous == 0) | (tl.load(third) != 0)
    if active:
        # Completion of the last follower retires the whole previous CPU batch.
        tl.store(first, 0)
        tl.store(second, 0)
        tl.store(third, 0)
        epoch = (previous >> 32) + 1
        message = (epoch << 32) | ticket.to(tl.uint64)
        tl.store(control, message)
        if SNAPSHOT:
            tl.store(control + 2, message)
    tl.store(control + 1, active.to(tl.int64))
    return active


@triton.jit(do_not_specialize=["rows", "num_states", "host_rows", "prefetch_ticket"])
def _prepare(
    starts,
    lengths,
    write_slots,
    states,
    valid_rows,
    source,
    resident,
    logical,
    tags,
    shadow,
    lru,
    packed,
    route,
    selected,
    slot_tokens,
    plan_lru,
    identities,
    last,
    modes,
    rows,
    source_cols,
    source_stride,
    resident_cols,
    resident_stride,
    logical_stride,
    host_rows,
    num_states,
    ready_first,
    ready_second,
    ready_third,
    prefetch_control,
    prefetch_ticket: tl.int64,
    WIDTH: tl.constexpr,
    CAP: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    tile = tl.program_id(1)
    if prefetch_control is not None:
        if (req == 0) & (tile == 0):
            _try_reserve_prefetch(ready_first, ready_second, ready_third, prefetch_control, prefetch_ticket, False)
    start = tl.load(starts + req)
    end = tl.minimum(tl.minimum(rows, tl.load(valid_rows)), tl.load(starts + req + 1))
    active = (start >= 0) & (start < end)
    state = tl.load(states + req, active, other=-1)
    state = tl.where(state < num_states, state, -1)
    first = req * WIDTH
    if tile < WIDTH:
        row = start + tile
        valid = (row < end) & (state >= 0)
        col = tl.arange(0, K)
        token = tl.load(logical + row * logical_stride + col, valid, other=-1)
        token = tl.where(token >= 0, token & 0x3FFFFFFF, -1)
        if write_slots is not None:
            # The verification span ends at the live (post-rollback)
            # sequence length. Never reload tentative or rewritten rows
            # from Host, even when no valid Resident slot was published.
            base = tl.load(lengths + req) - (end - start)
            delta = token - base
            recent = (token >= 0) & (delta >= 0)
            if WIDTH == 1:
                written = tl.load(write_slots + start, valid, other=-1)
            else:
                written = tl.load(write_slots + start + delta, valid & recent & (delta <= tile), other=-1)
            usable = (written >= BLOCK) & (written < 2147483647) & (delta <= tile)
            direct = tl.where(usable, written.to(tl.int32), -1)
            token = tl.where(recent, -1, token)
        host = _lookup(source, req, token, source_cols, source_stride, BLOCK)
        device = _lookup(resident, state, token, resident_cols, resident_stride, BLOCK)
        if write_slots is not None:
            device = tl.where(recent, direct, device)
        # Retain the original column order for SFA. A negative route encodes
        # the inverse of the stable compaction, -1 is an invalid selection.
        cold = (device < 0) & (host >= 0) & (host < host_rows)
        count = tl.cumsum(cold.to(tl.int32), axis=0)
        rank = tl.where(cold, count - 1, K - 1 - col + count)
        offset = (first + tile) * K
        tl.store(packed + offset + rank, tl.where(cold, token, -1))
        tl.store(route + offset + col, tl.where(cold, -1 - count, device))
        tl.store(selected + first + tile, tl.sum(cold.to(tl.int32), axis=0))
        if tile == 0:
            tl.store(identities + req, state.to(tl.int64))
            tl.store(last + first, state.to(tl.int64))
            tl.store(modes + first, 1 if WIDTH > 1 else 0)
    else:
        slot = (tile - WIDTH) * 1024 + tl.arange(0, 1024)
        pos = state * CAP + slot
        # Core invalidates physical Host tags on page recycling, request
        # turnover and speculative rewrites. Check those tags on *every* call,
        # even when this request kept its batch position and logical length.
        old = tl.load(shadow + pos, state >= 0, other=-1)
        tag = tl.load(tags + pos, state >= 0, other=-1)
        mapped = _lookup(source, req, old, source_cols, source_stride, BLOCK)
        retained = tl.where((tag >= 0) & (mapped == tag), old, -1)
        age = tl.load(lru + pos, state >= 0, other=0).to(tl.int32)
        tl.store(slot_tokens + first * CAP + slot, retained)
        tl.store(plan_lru + first * CAP + slot, tl.where(state >= 0, age, slot))


@triton.jit(
    do_not_specialize=["rows", "num_reqs", "num_states", "hot_rows", "count_dva", "source_dva"],
    do_not_specialize_on_alignment=["miss_count", "miss_src", "miss_dst", "device_out", "attention"],
)
def _publish(
    starts,
    states,
    requests,
    valid_rows,
    source,
    hot,
    logical,
    logical_stride,
    tags,
    shadow,
    lru,
    route,
    selected,
    slot_tokens,
    plan_lru,
    current,
    counts,
    tokens,
    slots,
    status,
    device_out,
    attention,
    miss_src,
    miss_dst,
    miss_count,
    stats,
    rows,
    num_reqs,
    source_cols,
    source_stride,
    hot_stride,
    attn_stride,
    attn_block,
    hot_rows,
    num_states,
    prefetch_control,
    count_dva: tl.int64,
    source_dva: tl.int64,
    WIDTH: tl.constexpr,
    CAP: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    MAX_ROWS: tl.constexpr,
):
    index = tl.program_id(0)
    if index < rows:
        req = tl.load(requests + index)
        live = (index < tl.load(valid_rows)) & (req >= 0) & (req < num_reqs)
        start = tl.load(starts + req, live, other=0)
        lane = index - start
        ok = live & (lane >= 0) & (lane < WIDTH)
        ok = ok & (tl.load(status + req * WIDTH, ok, other=-1) >= 0)
        row = req * WIDTH + lane
        col = tl.arange(0, K)
        offset = row * K + col
        path = tl.load(route + offset, ok, other=-1)
        cold = path < -1
        slot = tl.load(current + row * K - 2 - path, cold, other=-1)
        dev = _lookup(hot, req, slot, CAP // BLOCK, hot_stride, BLOCK, True)
        physical = tl.where(cold, dev, path)
        physical = tl.where(physical < hot_rows, physical, -1)
        tl.store(device_out + index * K + col, physical)
        mapped = physical // BLOCK * attn_block + physical % BLOCK
        # Native V2 emits strictly greater scores first and then cutoff
        # ties. One packed prefix scan restores both runs and pushes holes
        # to the tail (C8 SFA stops at the first invalid ID).
        present = physical >= 0
        tie = tl.load(logical + index * logical_stride + col) >= 0x40000000
        strong = present & ~tie
        prefix = tl.cumsum(tl.where(present, tl.where(tie, 1, 65536), 0), axis=0)
        higher = prefix >> 16
        equal = prefix & 65535
        total_higher = tl.sum(strong.to(tl.int32), axis=0)
        dest = tl.where(tie, total_higher + equal - 1, higher - 1)
        dest = tl.where(present, dest, K - 1 - col + higher + equal)
        tl.store(attention + index * attn_stride + dest, tl.where(present, mapped, -1))
        n = tl.load(counts + row, ok, other=0)
        tl.store(miss_count + index, n)
        token = tl.load(tokens + offset, col < n, other=-1)
        target = tl.load(slots + offset, col < n, other=-1)
        src = _lookup(source, req, token, source_cols, source_stride, BLOCK)
        dst = _lookup(hot, req, target, CAP // BLOCK, hot_stride, BLOCK, True)
        tl.store(miss_src + index * K + col, src)
        tl.store(miss_dst + index * K + col, dst)
        if prefetch_control is not None:
            if tl.load(prefetch_control + 1) != 0:
                # Preserve the mapped tails. The following leader refill
                # publishes the ticket after all row programs have retired.
                tl.store(count_dva.to(tl.pointer_type(tl.int32)) + index, n)
                tl.store(source_dva.to(tl.pointer_type(tl.int32)) + index * K + col, src, col < n)
    elif index == rows:
        # One writer per group stream. Count the plan's compact prefixes
        # directly, avoiding contended int64 atomics for each query.
        r = tl.arange(0, MAX_ROWS)
        mask = r < num_reqs * WIDTH
        accepted = tl.load(status + (r // WIDTH) * WIDTH, mask, other=-1) >= 0
        refs = tl.sum(tl.load(selected + r, accepted, other=0), axis=0)
        misses = tl.sum(tl.load(counts + r, accepted, other=0), axis=0)
        tl.store(stats, tl.load(stats) + (refs - misses).to(tl.int64))
        tl.store(stats + 1, tl.load(stats + 1) + misses.to(tl.int64))
    else:
        tile = (index - rows - 1) % (CAP // 1024)
        index = (index - rows - 1) // (CAP // 1024)
        first = index * WIDTH
        start = tl.load(starts + index)
        end = tl.minimum(tl.minimum(rows, tl.load(valid_rows)), tl.load(starts + index + 1))
        state = tl.load(states + index)
        if (start >= 0) & (start < end) & (state >= 0) & (state < num_states) & (tl.load(status + first) >= 0):
            offsets = tile * 1024 + tl.arange(0, 1024)
            saved = tl.load(slot_tokens + first * CAP + offsets)
            age = tl.load(plan_lru + first * CAP + offsets)
            tag = _lookup(source, index, saved, source_cols, source_stride, BLOCK)
            pos = state * CAP + offsets
            tl.store(shadow + pos, saved)
            tl.store(tags + pos, tag)
            tl.store(lru + pos, age.to(tl.int16))


def prepare_ordered(plan, starts, args, requests, current_kv=None, prefetch_plan=None):
    source, resident = args["source_block_table"], args["resident_block_table"]
    logical = args["global_indices"]
    ready, control, ticket = (None, None, None), None, 0
    if prefetch_plan is not None:
        packets, control, ticket, _, _ = prefetch_plan
        ready = tuple(packet[32:40].view(torch.int64) for packet in packets)
    _prepare[(requests, plan.width + plan.capacity // 1024)](
        starts,
        *(current_kv or (None, None)),
        args["request_state_indices"],
        args["num_valid_rows"],
        source,
        resident,
        logical,
        args["device_global_indices"],
        plan.shadow,
        args["lru_slots"],
        plan.packed,
        plan.route,
        plan.selected,
        plan.slot_tokens,
        plan.lru,
        plan.identities,
        plan.last,
        plan.modes,
        logical.size(0),
        source.size(1),
        source.stride(0),
        resident.size(1),
        resident.stride(0),
        logical.stride(0),
        args["host_cache"].size(0),
        plan.shadow.size(0),
        *ready,
        control,
        ticket,
        WIDTH=plan.width,
        CAP=plan.capacity,
        K=2048,
        BLOCK=128,
        multibuffer=False,
    )


def publish_ordered(plan, starts, args, requests, stride, prefetch_plan=None):
    source, hot = args["source_block_table"], args["hot_block_table"]
    rows = args["global_indices"].size(0)
    control, count_dva, source_dva = None, 0, 0
    if prefetch_plan is not None:
        _, control, _, count_dva, source_dva = prefetch_plan
    _publish[(rows + 1 + requests * (plan.capacity // 1024),)](
        starts,
        args["request_state_indices"],
        args["request_ids"],
        args["num_valid_rows"],
        source,
        hot,
        args["global_indices"],
        args["global_indices"].stride(0),
        args["device_global_indices"],
        plan.shadow,
        args["lru_slots"],
        plan.route,
        plan.selected,
        plan.slot_tokens,
        plan.lru,
        plan.current,
        plan.counts,
        plan.tokens,
        plan.slots,
        plan.scratch,
        args["hot_indices"],
        args["attention_indices"],
        args["swap_host_physical_rows"],
        args["swap_device_physical_rows"],
        args["swap_counts"],
        args["stats"],
        rows,
        requests,
        source.size(1),
        source.stride(0),
        hot.stride(0),
        args["attention_indices"].stride(0),
        stride,
        args["hot_cache"].size(0) * 128,
        plan.shadow.size(0),
        control,
        count_dva,
        source_dva,
        MAX_ROWS=triton.next_power_of_2(plan.selected.numel()),
        WIDTH=plan.width,
        CAP=plan.capacity,
        K=2048,
        BLOCK=128,
        multibuffer=False,
    )


@triton.jit(do_not_specialize=["ticket"])
def _reserve_prefetch(first, second, third, control, ticket: tl.int64, SNAPSHOT: tl.constexpr):
    _try_reserve_prefetch(first, second, third, control, ticket, SNAPSHOT)


@triton.jit
def _save_live_prefix(
    source, counts, saved_source, saved_counts, row, K: tl.constexpr, BLOCK: tl.constexpr, CACHE: tl.constexpr
):
    count = tl.load(counts + row)
    tl.store(saved_counts + row, count, cache_modifier=CACHE)
    col = tl.arange(0, BLOCK)
    live = (col < count) & (col < K)
    index = row * K + col
    values = tl.load(source + index, live, other=0)
    tl.store(saved_source + index, values, live, cache_modifier=CACHE)


@triton.jit(do_not_specialize_on_alignment=["source", "counts", "saved_source", "saved_counts"])
def _save_prefetch_inputs(source, counts, saved_source, saved_counts, control, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    if tl.load(control + 1) != 0:
        _save_live_prefix(source, counts, saved_source, saved_counts, row, K, BLOCK, "")


@triton.jit(
    do_not_specialize=["source_dva", "count_dva", "ticket", "rows"],
    do_not_specialize_on_alignment=["source", "counts"],
)
def _save_mapped_prefetch(
    source,
    counts,
    first,
    second,
    third,
    control,
    source_dva: tl.int64,
    count_dva: tl.int64,
    ticket: tl.int64,
    rows,
    SMALL: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    CACHE: tl.constexpr,
):
    saved_source = source_dva.to(tl.pointer_type(tl.int32))
    saved_counts = count_dva.to(tl.pointer_type(tl.int32))
    if SMALL:
        if _try_reserve_prefetch(first, second, third, control, ticket, False):
            for row in range(rows):
                _save_live_prefix(source, counts, saved_source, saved_counts, row, K, BLOCK, CACHE)
    elif tl.load(control + 1) != 0:
        _save_live_prefix(source, counts, saved_source, saved_counts, tl.program_id(0), K, BLOCK, CACHE)


@triton.jit(do_not_specialize=["mailbox_dva"])
def _publish_mapped_prefetch(control, mailbox_dva: tl.int64, CACHE: tl.constexpr):
    if tl.load(control + 1) != 0:
        message = tl.load(control).to(tl.uint64)
        tl.store(mailbox_dva.to(tl.pointer_type(tl.uint64)), message, cache_modifier=CACHE)


def reserve_prefetch(source, counts, saved_source, saved_counts, packets, control, ticket_id):
    """Reserve three staging packets together before snapshotting this step's descriptors."""
    if not 0 < ticket_id <= 0xFFFFFFFF:
        raise ValueError("The HiSparse prefetch ticket must fit in a nonzero unsigned 32-bit field.")
    _reserve_prefetch[(1,)](
        *(packet[32:40].view(torch.int64) for packet in packets), control, ticket_id, SNAPSHOT=True, multibuffer=False
    )
    rows = counts.numel()
    if rows:
        topk = source.size(1)
        _save_prefetch_inputs[(rows,)](
            source,
            counts,
            saved_source,
            saved_counts,
            control,
            K=topk,
            BLOCK=triton.next_power_of_2(topk),
            multibuffer=False,
        )


def reserve_prefetch_mapped(
    source,
    counts,
    packets,
    control,
    mailbox_dva,
    count_dva,
    source_dva,
    ticket_id,
    *,
    compile_mode=None,
    cache_modifier="",
):
    """Reserve staging and publish live descriptors through the CPU allocation's registered device addresses."""
    if not 0 < ticket_id <= 0xFFFFFFFF:
        raise ValueError("The HiSparse prefetch ticket must fit in a nonzero unsigned 32-bit field.")
    if mailbox_dva <= 0 or mailbox_dva % 8 or count_dva <= 0 or count_dva % 4 or source_dva <= 0 or source_dva % 4:
        raise ValueError("HiSparse prefetch requires aligned mailbox, count and source device addresses")
    rows, topk = source.shape
    if counts.numel() != rows:
        raise ValueError("HiSparse prefetch requires one count per source row")
    ready = tuple(packet[32:40].view(torch.int64) for packet in packets)
    small = rows <= 4
    if not small:
        _reserve_prefetch[(1,)](*ready, control, ticket_id, SNAPSHOT=False, multibuffer=False)
    options = {} if compile_mode is None else {"compile_mode": compile_mode}
    _save_mapped_prefetch[(1 if small else rows,)](
        source,
        counts,
        *ready,
        control,
        source_dva,
        count_dva,
        ticket_id,
        rows,
        SMALL=small,
        K=topk,
        BLOCK=triton.next_power_of_2(max(1, topk)),
        CACHE=cache_modifier,
        **options,
    )
    # A stream-ordered, separate launch publishes the entire 64-bit ticket
    # only after every row program has finished its mapped stores.
    _publish_mapped_prefetch[(1,)](control, mailbox_dva, CACHE=cache_modifier, **options)


@triton.jit(do_not_specialize=["rows"], do_not_specialize_on_alignment=["counts"])
def _select_prefetch_packet(packet, control, choice, totals, counts, rows, TILE: tl.constexpr):
    active = tl.load(control + 1) != 0
    # A single aligned word publishes success (1) or failure (2) after DMA.
    # Zero also selects MTE while the worker is still writing the packet.
    staged = tl.load(packet, active, other=0) == 1
    tl.store(choice, (~staged).to(tl.int32))
    row = tl.arange(0, TILE)
    moved = tl.sum(tl.load(counts + row, row < rows, other=0), axis=0).to(tl.int64)
    tl.store(totals, tl.load(totals) + 1)
    tl.store(totals + 1, tl.load(totals + 1) + tl.where(staged, moved, 0))
    tl.store(totals + 2, tl.load(totals + 2) + tl.where(staged, 0, moved))


def select_prefetch_packet(packet, control, choice, totals, counts):
    """Freeze one follower's source for all scatter programs, with zero denoting staging."""
    rows = counts.numel()
    _select_prefetch_packet[(1,)](
        packet[32:40].view(torch.int64),
        control,
        choice,
        totals,
        counts,
        rows,
        TILE=triton.next_power_of_2(max(1, rows)),
        multibuffer=False,
    )
