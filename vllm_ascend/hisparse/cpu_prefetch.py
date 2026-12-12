# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Graph-captured lookahead for the three followers of an ordered HiSparse index group."""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch
from vllm.logger import logger

from vllm_ascend.hisparse.host_pool import NativeHostMappingUnavailable, NativePrefetchControl
from vllm_ascend.ops.triton.hisparse_plan import reserve_prefetch, reserve_prefetch_mapped
from vllm_ascend.ops.triton.hisparse_sparse_copy import scatter_opportunistic
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_FOLLOWERS = 3
_HEADER = 64
_MAX_PACKED_ROWS = 16384


class _DeviceBuffers(NamedTuple):
    packets: torch.Tensor
    source: torch.Tensor
    counts: torch.Tensor
    control: torch.Tensor


@dataclass
class _PrefetchGeometry:
    storage: PrefetchStorage | None = None
    budget: _DeviceBuffers | None = None


class PrefetchStorage:
    """One transfer stream and polling thread shared by equal-sized index groups."""

    def __init__(self, device, rows, topk, row_bytes, *, budget: _DeviceBuffers | None = None, layerwise: bool = False):
        self.layerwise = layerwise
        payload_bytes = min(rows * topk, _MAX_PACKED_ROWS) * row_bytes
        self.stream = torch.npu.Stream(device=device)
        self.control = budget.control.zero_() if budget else torch.zeros(3, dtype=torch.int64, device=device)
        self.saved_source = self.saved_counts = None
        # Isolate the mailbox and align the descriptor vectors. Device stores
        # use the explicitly registered DVA, even on systems where HVA == DVA.
        source_offset = (64 + rows * 4 + 63) // 64 * 64
        try:
            self.native_control = NativePrefetchControl(source_offset + rows * topk * 4)
        except NativeHostMappingUnavailable:
            if layerwise:
                # Keep the same mapped producer when comparing transfer policies.
                raise
            self.native_control = None
        if layerwise:
            # Per-layer headers let each follower consume its own completed
            # transfer. Both policies reserve the same total KV payload.
            packet_bytes = _HEADER + payload_bytes
            size = _FOLLOWERS * packet_bytes
            packets = budget.packets if budget else torch.empty(size, dtype=torch.uint8, device=device)
            self.staging = list(packets.split(packet_bytes))
            for packet in self.staging:
                packet[:_HEADER].zero_()
        elif self.native_control is not None:
            size = _HEADER + _FOLLOWERS * payload_bytes
            shared = budget.packets[:size] if budget else torch.empty(size, dtype=torch.uint8, device=device)
            shared[:_HEADER].zero_()
            self.staging = [shared] * _FOLLOWERS
        else:
            size = _HEADER + payload_bytes
            self.staging = (
                list(budget.packets.split(size))
                if budget
                else [torch.empty(size, dtype=torch.uint8, device=device) for _ in range(_FOLLOWERS)]
            )
            for packet in self.staging:
                packet[:_HEADER].zero_()
        self.packed = torch.empty(size, device="cpu", pin_memory=True, dtype=torch.uint8)
        if self.native_control is None:
            self.source = torch.empty((rows, topk), device="cpu", pin_memory=True, dtype=torch.int32)
            self.counts = torch.empty(rows, device="cpu", pin_memory=True, dtype=torch.int32)
            self.mailbox = torch.zeros(1, dtype=torch.int64, device="cpu", pin_memory=True)
            self.worker = torch.classes._C_ascend.HiSparsePrefetchWorker(self.mailbox)
            self.saved_source = budget.source if budget else torch.empty_like(self.source, device=device)
            self.saved_counts = budget.counts if budget else torch.empty_like(self.counts, device=device)
            self.worker.configure_snapshot(self.saved_source, self.saved_counts)
        else:
            owner = self.native_control
            buffer = owner.tensor
            self.mailbox = buffer[:8].view(torch.int64).zero_()
            self.counts = buffer[64 : 64 + rows * 4].view(torch.int32)
            self.source = buffer[source_offset:].view(torch.int32).view(rows, topk)
            self.mapped_dvas = owner.device_ptr, owner.device_ptr + 64, owner.device_ptr + source_offset
            self.worker = torch.classes._C_ascend.HiSparsePrefetchWorker(self.mailbox, True)
            owner.attach_worker(self.worker)
            self.worker.configure_mapped()
        logger.info_once(
            "[hisparse] CPU prefetch descriptors use %s.",
            "registered Host memory" if self.native_control is not None else "D2H snapshots",
            scope="process",
        )

    @classmethod
    def for_group(cls, runtime, *, cpu_accessible: bool | None = True):
        from vllm.v1.worker.workspace import current_workspace_manager

        group = runtime.index_group
        if not getattr(group, "_ascend_cpu_prefetch", False) or len(group.followers) != _FOLLOWERS:
            return None
        topk = group.shared_topk.device_topk_rows.size(1)
        row_bytes = runtime.row_width * runtime.kv_dtype.itemsize
        geometry = (runtime.device, runtime.max_swap_rows, topk, row_bytes)
        layerwise = getattr(group, "_ascend_cpu_prefetch_layerwise", False)
        owner = current_workspace_manager().get_persistent_resource(
            ("ascend_hisparse_cpu_prefetch", *geometry, layerwise), _PrefetchGeometry
        )
        if cpu_accessible is None:
            # Before Core chooses the final Source layout, a potential TP
            # importer could still get a private pool. Budget the larger
            # snapshot transport on device without starting a CPU publisher.
            if owner.storage is None and not owner.budget:
                device, rows, _, _ = geometry
                packet = _HEADER + min(rows * topk, _MAX_PACKED_ROWS) * row_bytes
                owner.budget = _DeviceBuffers(
                    torch.empty(_FOLLOWERS * packet, device=device, dtype=torch.uint8),
                    torch.empty((rows, topk), device=device, dtype=torch.int32),
                    torch.empty(rows, device=device, dtype=torch.int32),
                    torch.empty(3, device=device, dtype=torch.int64),
                )
            return None
        if not cpu_accessible:
            owner.budget = None
            return None
        if owner.storage is None:
            owner.storage = cls(*geometry, budget=owner.budget, layerwise=layerwise)
            owner.budget = None
        return owner.storage


class CpuPrefetch:
    """Per-binding transfer jobs retained by the leader and its three followers."""

    def __init__(self, storage: PrefetchStorage, *, measure=False):
        self.storage = storage
        self.active = False
        self.layers = [None] * _FOLLOWERS
        device = storage.staging[0].device
        self.totals = None
        if measure:
            init_device_properties_triton()
            self.totals = torch.zeros((_FOLLOWERS, get_vectorcore_num(), 3), dtype=torch.int64, device=device)
        self.layer_ready = [torch.npu.Event() for _ in range(_FOLLOWERS)]
        self.staged = [False] * _FOLLOWERS
        self.jobs = {}
        self.ticket_ids = {}
        self.pending = None
        self.single_row = False

    def bind(self, layer, mapping, host, hot):
        mapping.add_prefetch_binding(self)
        self.layers[layer] = (mapping, host, hot)

    def _jobs_for(self, rows):
        # Graph shapes may differ in their valid prefix. Each capture keeps a
        # stable callback payload, with no reference to a temporary view.
        if rows not in self.jobs:
            storage = self.storage
            packed = storage.packed.chunk(_FOLLOWERS) if storage.layerwise else [storage.packed] * _FOLLOWERS
            jobs = [
                torch.classes._C_ascend.HiSparseCpuPrefetch(
                    host.view(torch.uint8),
                    storage.source[:rows],
                    storage.counts[:rows],
                    buffer,
                    packet,
                    storage.native_control is not None,
                )
                for (_, host, _), packet, buffer in zip(self.layers, storage.staging, packed, strict=True)
            ]
            if storage.native_control is not None and not storage.layerwise:
                ticket = storage.worker.add_grouped(*jobs)
            else:
                ticket = storage.worker.add(*jobs)
            self.jobs[rows] = jobs
            self.ticket_ids[rows] = ticket

    def _prepare_step(self, source, destination, counts):
        rows = counts.numel()
        self._jobs_for(rows)
        self.pending = source, destination, counts
        self.single_row = rows == 1 and self.storage.native_control is not None
        self.staged = [False] * _FOLLOWERS
        return self.ticket_ids[rows]

    def prepare_plan(self, source, destination, counts):
        """Pass the mapped output addresses and this binding's ticket to the ordered plan."""
        storage = self.storage
        if storage.native_control is None:
            return None
        ticket = self._prepare_step(source, destination, counts)
        _, count_dva, source_dva = storage.mapped_dvas
        return storage.staging, storage.control, ticket, count_dva, source_dva

    def start(self, source, destination, counts):
        """Publish this group's descriptor snapshot before the leader's MTE refill."""
        storage = self.storage
        ticket = self._prepare_step(source, destination, counts)
        if storage.native_control is not None:
            reserve_prefetch_mapped(source, counts, storage.staging, storage.control, *storage.mapped_dvas, ticket)
            return
        storage.stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(storage.stream):
            reserve_prefetch(
                source,
                counts,
                storage.saved_source,
                storage.saved_counts,
                storage.staging,
                storage.control,
                ticket,
            )
            storage.mailbox.copy_(storage.control[2:3], non_blocking=True)

    def _scatter(self, layer):
        source, destination, counts = self.pending
        mapping, host, hot = self.layers[layer]
        storage = self.storage
        scatter_opportunistic(
            storage.staging[layer],
            storage.control,
            mapping,
            host,
            hot,
            source,
            destination,
            counts,
            totals=self.totals[layer] if self.totals is not None else None,
            packet_layer=layer if storage.native_control is not None and not storage.layerwise else None,
        )

    def stage(self, layer):
        """Start a multi-row refill alongside QKV without waiting for the CPU."""
        if self.single_row:
            return
        storage = self.storage
        storage.stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(storage.stream):
            self._scatter(layer)
            self.layer_ready[layer].record(storage.stream)
        self.staged[layer] = True

    def wait(self, layer):
        if self.single_row:
            # A single query has a short scatter. Read the ready word at SFA
            # consumption and avoid two cross-stream events per follower.
            self._scatter(layer)
            return
        if not self.staged[layer]:
            self.stage(layer)
        torch.npu.current_stream().wait_event(self.layer_ready[layer])

    def consumption(self):
        """Device observations, staged rows, and fallback rows per follower."""
        if self.totals is None:
            raise RuntimeError("HiSparse prefetch consumption counters require a measured binding.")
        return [tuple(values) for values in self.totals.sum(dim=1).cpu().tolist()]

    def stats(self):
        """Read counters after synchronization in a diagnostic worker."""
        result = []
        for layer in range(_FOLLOWERS):
            samples = [jobs[layer].stats() for jobs in self.jobs.values()]
            result.append(tuple(map(sum, zip(*samples))) if samples else (0, 0, 0))
        return result
