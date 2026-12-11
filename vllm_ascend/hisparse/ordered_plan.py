# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Persistent SparseKvPlan storage shared by one HiSparse index group."""

import torch

from vllm_ascend.ops.triton.hisparse_plan import prepare_ordered, publish_ordered

_TOPK = 2048
_MAX_TOKEN = 1 << 20


class OrderedPlan:
    def __init__(self, requests: int, capacity: int, max_union_rows: int, device: torch.device):
        self.width, rem = divmod(max_union_rows, _TOPK)
        if rem or not 1 <= self.width <= 8:
            raise ValueError("Ordered HiSparse requires K=2048 and 1 to 8 query rows per request")
        required = 4096 if self.width <= 2 else (8192 if self.width <= 4 else 16384)
        if capacity != required:
            raise ValueError(f"Ordered HiSparse requires hisparse_config.device_buffer_size={required}")
        from cann_ops_transformer_sparsekvplan.ops.attention.sparse_kv_plan import sparse_kv_plan

        self.op = sparse_kv_plan
        self.capacity = capacity
        rows = requests * self.width

        def full(shape, value=-1, dtype=torch.int32):
            return torch.full(shape, value, dtype=dtype, device=device)

        self.shadow = full((requests, capacity))
        self.identities = full((requests,), dtype=torch.int64)
        self.packed = full((rows, _TOPK))
        self.route = full((rows, _TOPK))
        # Ordered QLI applies the causal bound. The page check additionally
        # validates retained tokens against the live physical Host tags.
        self.stable = full((rows,), _MAX_TOKEN)
        self.visible = full((rows,), _MAX_TOKEN)
        self.to_req = torch.arange(requests, dtype=torch.int32, device=device).repeat_interleave(self.width)
        self.active = torch.arange(1, requests + 1, dtype=torch.int32, device=device) * self.width
        self.last = full((rows,), dtype=torch.int64)
        self.slot_tokens = full((rows, capacity))
        self.lru = torch.arange(capacity, dtype=torch.int32, device=device).repeat(rows, 1)
        self.current = full((rows, _TOPK))
        self.counts = full((rows,), 0)
        self.selected = full((rows,), 0)
        self.tokens = full((rows, _TOPK))
        self.slots = full((rows, _TOPK))
        self.scratch = full((rows * 1024,), torch.iinfo(torch.int32).max)
        self.modes = full((rows,), 0)
        self.resident_rows = full((rows,))
        self.table = full((rows, capacity // 128))

    def resolve(self, starts, args, attention_stride, current_kv=None, *, prefetch_plan=None):
        requests = min(starts.numel() - 1, self.identities.numel(), args["global_indices"].shape[0])
        if (
            requests <= 0
            or args["source_block_size"] != 128
            or args["resident_block_size"] != 128
            or args["hot_cache"].size(1) != 128
            or args["global_indices"].shape[1] != _TOPK
            or args["resident_block_table"].size(0) < self.shadow.size(0)
            or args["source_block_table"].size(0) < requests
            or args["request_state_indices"].numel() < requests
            or args["device_global_indices"].shape != self.shadow.shape
            or args["valid_counts"] is not None
            or starts.dtype != torch.int32
            or not starts.is_contiguous()
        ):
            raise ValueError("Ordered HiSparse requires 128-token pages, contiguous int32 offsets and 2048 columns")
        if current_kv is not None:
            lengths, slots = current_kv
            if (
                lengths.numel() < requests
                or slots.numel() < args["global_indices"].size(0)
                or lengths.dtype != torch.int32
                or slots.dtype not in (torch.int32, torch.int64)
                or any(t.device != starts.device or t.ndim != 1 or not t.is_contiguous() for t in current_kv)
            ):
                raise ValueError("Expected live int32 lengths and contiguous Resident write slots for every query")
        if prefetch_plan is not None:
            packets, control, ticket, count_dva, source_dva = prefetch_plan
            if (
                not 0 < ticket <= 0xFFFFFFFF
                or count_dva <= 0
                or count_dva % 4
                or source_dva <= 0
                or source_dva % 4
                or control.device != starts.device
                or control.dtype != torch.int64
                or control.shape != (3,)
                or not control.is_contiguous()
                or len(packets) != 3
                or any(
                    packet.device != starts.device
                    or packet.dtype != torch.uint8
                    or packet.ndim != 1
                    or not packet.is_contiguous()
                    or packet.numel() < 64
                    or packet.storage_offset() % 8
                    for packet in packets
                )
            ):
                raise ValueError("Invalid HiSparse prefetch control, staging headers, ticket or descriptor addresses")
        rows = requests * self.width
        prepare_ordered(self, starts, args, requests, current_kv, prefetch_plan)
        self.op(
            self.identities[:requests],
            self.packed[:rows],
            self.stable[:rows],
            self.visible[:rows],
            self.to_req[:rows],
            self.active[requests - 1 : requests],
            self.last[:rows],
            self.slot_tokens[:rows],
            self.lru[:rows],
            self.current[:rows],
            self.counts[:rows],
            self.tokens[:rows],
            self.slots[:rows],
            self.scratch[: rows * 1024],
            self.modes[:rows],
            self.resident_rows[:rows],
            self.table[:rows],
            capacity=self.capacity,
            max_token=_MAX_TOKEN,
            block_size=128,
        )
        publish_ordered(self, starts, args, requests, attention_stride or args["attention_block_stride"], prefetch_plan)
