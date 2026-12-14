# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Mapped-DDR and prefetched HBM refill for compact HiSparse plans on Ascend 950."""

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import next_power_of_2

from vllm_ascend.hisparse.c8 import C8_ROW_BYTES
from vllm_ascend.hisparse.cache_ops import _cache_layout, _check_tensor
from vllm_ascend.hisparse.host_pool import MappedHostTensor
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

# A union of up to eight MTP queries may spill across several descriptor rows.
_ROWS_PER_TILE = 8
_ROW_BYTES = (C8_ROW_BYTES, 512 * 2, (512 + 64) * 2)
_HEADER_BYTES = 64
_GROUPED_LAYERS = 3


@triton.jit(
    do_not_specialize=[
        "host_address",
        "num_rows",
        "topk",
        "host_rows",
        "hot_rows",
        "block_size",
        "block_stride",
        "staging_rows",
        "mailbox_dva",
        "packet_layer",
    ],
    do_not_specialize_on_alignment=[
        "source_ptr",
        "destination_ptr",
        "counts_ptr",
        "hot_ptr",
        "status_ptr",
        "totals_ptr",
    ],
)
def _sparse_copy_kernel(
    host_address: tl.int64,
    hot_ptr,
    source_ptr,
    destination_ptr,
    counts_ptr,
    num_rows,
    topk,
    host_rows,
    hot_rows,
    block_size,
    block_stride: tl.int64,
    staging_ptr,
    status_ptr,
    control_ptr,
    totals_ptr,
    mailbox_dva: tl.int64,
    staging_rows,
    packet_layer,
    HEADER_BYTES: tl.constexpr,
    ROW_BYTES: tl.constexpr,
    ROWS_PER_TILE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    host_ptr = host_address.to(tl.pointer_type(tl.uint8))
    offset = tl.arange(0, BLOCK)
    if staging_ptr is None:
        if control_ptr is not None:
            # The preceding plan publication on this stream finished all
            # mapped descriptor stores. An empty miss list still has a ticket.
            if (tl.program_id(0) == 0) & (tl.program_id(1) == 0):
                if tl.load(control_ptr + 1) != 0:
                    message = tl.load(control_ptr).to(tl.uint64)
                    tl.store(mailbox_dva.to(tl.pointer_type(tl.uint64)), message)
        first = tl.program_id(1) * ROWS_PER_TILE
        end = tl.minimum(first + ROWS_PER_TILE, num_rows)
    else:
        # A single team spans the whole compact stream. Its global ordinal
        # survives row boundaries, including every eighth query. Read the
        # producer's status once per program on each graph replay.
        first = 0
        end = num_rows
        if status_ptr is None:
            # Required packets are ordered by a stream wait. This specialization
            # has no Host address, no readiness probe and no source selection.
            ready = True
        elif control_ptr is None:
            ready = tl.load(status_ptr) == 0
        else:
            # The CPU publishes 1 after the payload DMA. Every AIV may
            # sample at a different time; both sources hold the same rows.
            active = tl.load(control_ptr + 1) != 0
            ready = tl.load(status_ptr, active, other=0) == 1
        ordinal = tl.program_id(0)
    if totals_ptr is not None:
        from_staging = tl.full((), 0, tl.int32)
        from_host = tl.full((), 0, tl.int32)
    # Stripe the concatenated live prefixes across the AIVs. Carrying the
    # next column across rows balances short plans without an extra scan,
    # atomics, or a materialized vector of per-miss addresses.
    column = tl.program_id(0)
    for row in range(first, end):
        count = tl.maximum(0, tl.minimum(tl.load(counts_ptr + row), topk))
        while column < count:
            index = row * topk + column
            src = tl.load(source_ptr + index)
            dst = tl.load(destination_ptr + index)
            if (src >= 0) & (dst >= 0) & (dst < hot_rows):
                # Source pages are dense. HMA can interleave Hot blocks from
                # several layers, so a flattened destination would corrupt KV.
                dst_base = (dst // block_size).to(tl.int64) * block_stride + dst % block_size * ROW_BYTES
                if staging_ptr is not None and status_ptr is None:
                    base = staging_ptr + HEADER_BYTES + ordinal.to(tl.int64) * ROW_BYTES
                    if totals_ptr is not None:
                        from_staging += (src < host_rows).to(tl.int32)
                else:
                    base = host_ptr + src.to(tl.int64) * ROW_BYTES
                    if staging_ptr is not None:
                        staged = ready & (ordinal < staging_rows)
                        if staged:
                            payload_row = ordinal.to(tl.int64)
                            if packet_layer is not None:
                                payload_row = payload_row * 3 + packet_layer
                            base = staging_ptr + HEADER_BYTES + payload_row * ROW_BYTES
                        if totals_ptr is not None:
                            from_staging += (staged & (src < host_rows)).to(tl.int32)
                            from_host += (~staged & (src < host_rows)).to(tl.int32)
                payload = tl.load(base + offset, (src < host_rows) & (offset < ROW_BYTES), other=0)
                tl.store(hot_ptr + dst_base + offset, payload, offset < ROW_BYTES)
            if staging_ptr is not None:
                # Even invalid descriptors occupy their position in a live prefix.
                ordinal += tl.num_programs(0)
            column += tl.num_programs(0)
        column -= count
    if totals_ptr is not None:
        # A single team, one writer per counter. Replays sharing this
        # layer's totals are ordered on the caller's stream.
        core = tl.program_id(0)
        counters = totals_ptr + core * 3
        if core == 0:
            tl.store(counters, tl.load(counters) + 1)
        tl.store(counters + 1, tl.load(counters + 1) + from_staging.to(tl.int64))
        tl.store(counters + 2, tl.load(counters + 2) + from_host.to(tl.int64))


class HiSparseCopyKernel(AscendTritonJitKernel["HiSparseCopyKernel.CompileKey"]):
    kernel = _sparse_copy_kernel
    bind_launch_inputs = False

    @dataclass(frozen=True)
    class CompileKey:
        row_bytes: int
        mode: str

    def dispatch(self, *, row_bytes: int, mode: str) -> CompileKey:
        return self.CompileKey(row_bytes=row_bytes, mode=mode)

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        extra = getattr(vllm_config, "additional_config", None) or {}
        modes = ("host",)
        if extra.get("hisparse_cpu_prefetch", False):
            modes += ("leader", "required", "required_measured")
        return self._trace_dispatch(self.dispatch)(row_bytes=_ROW_BYTES, mode=modes)

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        leader = key.mode == "leader"
        required = key.mode in ("required", "required_measured")
        return dict(
            host_address=0 if required else 1 << 40,
            hot=TritonWarmupTensor(torch.uint8),
            source=TritonWarmupTensor(torch.int32),
            destination=TritonWarmupTensor(torch.int32),
            counts=TritonWarmupTensor(torch.int32),
            rows=1,
            topk=2048,
            host_rows=4096,
            hot_rows=4096,
            block_size=128,
            block_stride=128 * key.row_bytes,
            row_bytes=key.row_bytes,
            cores=1,
            control=TritonWarmupTensor(torch.int64) if leader else None,
            mailbox_dva=1 << 40 if leader else 0,
            totals=TritonWarmupTensor(torch.int64) if key.mode == "required_measured" else None,
            packet_layer=None,
            staging=TritonWarmupTensor(torch.uint8) if required else None,
            status=None,
            staging_rows=2048 if required else 0,
        )

    @kernel_launcher
    def __call__(
        self,
        host_address: int,
        hot: torch.Tensor,
        source: torch.Tensor,
        destination: torch.Tensor,
        counts: torch.Tensor,
        rows: int,
        topk: int,
        host_rows: int,
        hot_rows: int,
        block_size: int,
        block_stride: int,
        row_bytes: int,
        cores: int,
        control: torch.Tensor | None,
        mailbox_dva: int,
        totals: torch.Tensor | None,
        status: torch.Tensor | None,
        packet_layer: int | None,
        staging: torch.Tensor | None,
        staging_rows: int,
    ) -> LaunchSpec:
        teams = max(1, triton.cdiv(rows, _ROWS_PER_TILE)) if staging is None else 1
        return (cores, teams), dict(
            host_address=host_address,
            hot_ptr=hot,
            source_ptr=source,
            destination_ptr=destination,
            counts_ptr=counts,
            num_rows=rows,
            topk=topk,
            host_rows=host_rows,
            hot_rows=hot_rows,
            block_size=block_size,
            block_stride=block_stride,
            staging_ptr=staging,
            status_ptr=status,
            control_ptr=control,
            totals_ptr=totals,
            mailbox_dva=mailbox_dva,
            staging_rows=staging_rows,
            packet_layer=packet_layer,
            HEADER_BYTES=_HEADER_BYTES,
            ROW_BYTES=row_bytes,
            ROWS_PER_TILE=_ROWS_PER_TILE,
            BLOCK=next_power_of_2(row_bytes),
            multibuffer=False,
        )


# One compile-only registration and runtime launcher. Host mappings and device
# tensors stay with the bound HiSparse cache, through graph destruction.
_SPARSE_COPY = HiSparseCopyKernel()


def register_sparse_copy_warmup(vllm_config) -> None:
    _SPARSE_COPY.register_warmup(vllm_config)


def sparse_copy(
    host_mapping: MappedHostTensor,
    host_cache: torch.Tensor,
    hot_cache: torch.Tensor,
    miss_host_rows: torch.Tensor,
    miss_hot_rows: torch.Tensor,
    miss_counts: torch.Tensor,
    *,
    signal: tuple[torch.Tensor, int] | None = None,
) -> None:
    """Refill unique physical Hot rows in place on the current stream.

    Plan outputs are per-query compact prefixes of physical row pairs. The
    caller orders Host mirror completion, refill and the subsequent SFA read.
    """
    control, mailbox_dva = None, 0
    if signal is not None:
        control, mailbox_dva = signal
        _check_tensor(control, "prefetch control", hot_cache.device, (torch.int64,), shape=(3,))
        if mailbox_dva <= 0 or mailbox_dva % 8:
            raise ValueError("HiSparse leader refill requires an aligned mailbox device address")
    _launch_copy(
        host_mapping,
        host_cache,
        hot_cache,
        miss_host_rows,
        miss_hot_rows,
        miss_counts,
        None,
        control=control,
        mailbox_dva=mailbox_dva,
    )


def scatter_prefetched(
    staging: torch.Tensor,
    mapping: MappedHostTensor,
    host_cache: torch.Tensor,
    hot_cache: torch.Tensor,
    source: torch.Tensor,
    destination: torch.Tensor,
    counts: torch.Tensor,
    status: torch.Tensor | None = None,
) -> None:
    """Scatter packed HBM rows, falling back to mapped Host on a nonzero status.

    The caller orders header and payload publication before this launch and
    retains the staging tensor until all consumers, including replays, finish.
    """
    _check_tensor(staging, "staging", hot_cache.device, (torch.uint8,), ndim=1)
    if staging.numel() < _HEADER_BYTES or staging.storage_offset() % 4:
        raise ValueError("HiSparse staging requires an aligned 64-byte status header")
    if status is None:
        status = staging[:4].view(torch.int32)
    _check_tensor(status, "prefetch status", hot_cache.device, (torch.int32,), shape=(1,))
    _launch_copy(mapping, host_cache, hot_cache, source, destination, counts, staging, status)


def scatter_required(
    staging: torch.Tensor,
    host_cache: torch.Tensor,
    hot_cache: torch.Tensor,
    source: torch.Tensor,
    destination: torch.Tensor,
    counts: torch.Tensor,
    totals: torch.Tensor | None = None,
) -> None:
    """Consume a fully published packet. Host cache metadata supplies only shape and dtype."""
    _check_tensor(staging, "staging", hot_cache.device, (torch.uint8,), ndim=1)
    _launch_copy(None, host_cache, hot_cache, source, destination, counts, staging, totals=totals)


def scatter_opportunistic(
    staging: torch.Tensor,
    control: torch.Tensor,
    mapping: MappedHostTensor,
    host_cache: torch.Tensor,
    hot_cache: torch.Tensor,
    source: torch.Tensor,
    destination: torch.Tensor,
    counts: torch.Tensor,
    totals: torch.Tensor | None = None,
    packet_layer: int | None = None,
) -> None:
    """Refill each AIV's rows from a completed snapshot or its equivalent Host mirror."""
    device = hot_cache.device
    _check_tensor(staging, "staging", device, (torch.uint8,), ndim=1)
    if staging.numel() < _HEADER_BYTES or staging.storage_offset() % 8:
        raise ValueError("HiSparse staging requires a 64-byte header with an aligned int64 completion word")
    _check_tensor(control, "prefetch control", device, (torch.int64,), shape=(3,))
    if packet_layer is not None and (type(packet_layer) is not int or not 0 <= packet_layer < _GROUPED_LAYERS):
        raise ValueError("HiSparse grouped packet layer must be a Python integer from 0 to 2")
    # Pass a typed view to avoid a device pointer cast across element widths.
    completion = staging[32:40].view(torch.int64)
    _launch_copy(
        mapping,
        host_cache,
        hot_cache,
        source,
        destination,
        counts,
        staging,
        completion,
        control,
        totals,
        packet_layer=packet_layer,
    )


def _launch_copy(
    host_mapping,
    host_cache,
    hot_cache,
    miss_host_rows,
    miss_hot_rows,
    miss_counts,
    staging,
    status=None,
    control=None,
    totals=None,
    mailbox_dva=0,
    packet_layer=None,
):
    row_bytes, block_size, hot_rows, block_stride = _cache_layout(host_cache, hot_cache)
    device = hot_cache.device
    required = staging is not None and status is None
    if not required and (not host_mapping.is_memfabric or host_mapping.device != device):
        raise ValueError("HiSparse ordered refill requires a MemFabric mapping on the cache NPU")
    if row_bytes not in _ROW_BYTES:
        raise ValueError(f"Unsupported packed HiSparse row width in bytes: {row_bytes}")
    _check_tensor(miss_host_rows, "miss_host_rows", device, (torch.int32,), ndim=2)
    rows, topk = miss_host_rows.shape
    _check_tensor(miss_hot_rows, "miss_hot_rows", device, (torch.int32,), shape=(rows, topk))
    _check_tensor(miss_counts, "miss_counts", device, (torch.int32,), shape=(rows,))
    if host_cache.size(0) >= 2**31 or rows * topk >= 2**31:
        raise ValueError("HiSparse host row IDs and descriptor offsets must fit int32")
    if (not rows or not topk) and totals is None and not mailbox_dva:
        return
    staging_rows = 0
    if staging is not None:
        packet_row_bytes = row_bytes * (_GROUPED_LAYERS if packet_layer is not None else 1)
        staging_rows = (staging.numel() - _HEADER_BYTES) // packet_row_bytes
        if required and staging_rows < rows * topk:
            raise ValueError("Required HiSparse staging must fit the entire plan")
    host_address = 0 if required else host_mapping.address_of(host_cache)
    init_device_properties_triton()
    cores = get_vectorcore_num()
    if totals is not None:
        _check_tensor(totals, "prefetch totals", device, (torch.int64,), shape=(cores, 3))
    _SPARSE_COPY(
        host_address,
        hot_cache.view(torch.uint8),
        miss_host_rows,
        miss_hot_rows,
        miss_counts,
        rows,
        topk,
        host_cache.size(0),
        hot_rows,
        block_size,
        block_stride,
        row_bytes,
        cores,
        control,
        mailbox_dva,
        totals,
        status,
        packet_layer,
        staging,
        staging_rows,
    )
