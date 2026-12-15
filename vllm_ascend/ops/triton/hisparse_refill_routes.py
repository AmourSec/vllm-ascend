# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Join a group's compact CPU refill plan with its ordered SFA selection on device."""

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.hisparse.cache_ops import _check_tensor
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

_PAGE = 128
_TOPK = 2048
_MAX_ROWS = 32
_TILE = 512
_INT32_MAX = 2**31 - 1


@triton.jit(
    do_not_specialize=["rows", "logical_rows", "stride_rows"],
    do_not_specialize_on_alignment=["destinations", "counts", "reverse", "table"],
)
def _index_refill_kernel(
    destinations,
    counts,
    reverse,
    table,
    rows,
    logical_rows,
    stride_rows,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    MAX_ROWS: tl.constexpr,
    TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tile // (TOPK // TILE)
    pos = tile * TILE + tl.arange(0, TILE)
    col = pos % TOPK
    r = tl.arange(0, MAX_ROWS)
    sizes = tl.minimum(TOPK, tl.maximum(tl.load(counts + r, r < rows, other=0), 0))
    prefix = tl.sum(tl.where(r < row, sizes, 0), axis=0)
    count = tl.sum(tl.where(r == row, sizes, 0), axis=0)
    total = tl.sum(sizes, axis=0)
    live = col < count
    slot = tl.load(destinations + pos, live, other=-1)
    valid = live & (slot >= 0) & (slot < logical_rows)
    safe = tl.where(valid, slot, 0)
    physical = safe // PAGE * stride_rows + safe % PAGE
    ordinal = prefix + col
    # Compact live descriptors and fill the unused suffix in the same pass.
    # Invalid destinations still occupy their original packet ordinals.
    out = tl.where(live, ordinal, total + pos - prefix - count)
    tl.store(table + out, tl.where(valid, physical, -1))
    tl.store(table + rows * TOPK + pos, 2147483647)
    tl.store(reverse + safe, ordinal, valid)


@triton.jit(
    do_not_specialize=["rows", "capacity", "stride_rows"],
    do_not_specialize_on_alignment=["ordered", "lengths", "counts", "reverse", "table", "routes"],
)
def _route_refill_kernel(
    ordered,
    lengths,
    counts,
    reverse,
    table,
    routes,
    rows,
    capacity,
    stride_rows,
    TOPK: tl.constexpr,
    PAGE: tl.constexpr,
    MAX_ROWS: tl.constexpr,
    TILE: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tile // (TOPK // TILE)
    pos = tile * TILE + tl.arange(0, TILE)
    r = tl.arange(0, MAX_ROWS)
    sizes = tl.minimum(TOPK, tl.maximum(tl.load(counts + r, r < rows, other=0), 0))
    total = tl.sum(sizes, axis=0)
    physical = tl.load(ordered + pos)
    valid = (pos % TOPK < tl.load(lengths + row)) & (physical >= 0) & (physical < capacity)
    safe = tl.where(valid, physical, 0)
    offset = safe % stride_rows
    in_page = valid & (offset < PAGE)
    slot = safe // stride_rows * PAGE + offset
    # HMA gaps can be valid Resident rows, but can never be Hot destinations.
    # Unwritten reverse entries may contain arbitrary data from a previous replay.
    ordinal = tl.load(reverse + tl.where(in_page, slot, 0), in_page, other=-1)
    candidate = in_page & (ordinal >= 0) & (ordinal < total)
    checked = tl.where(candidate, ordinal, 0)
    refill = candidate & (tl.load(table + checked, candidate, other=-1) == physical)
    tl.store(routes + pos, tl.where(refill, -2 - checked, tl.where(valid, physical, -1)))
    # Every reference reads staging. Exactly one reference writes the Hot row.
    tl.atomic_min(table + rows * TOPK + checked, pos, mask=refill)


class HiSparseRefillIndexKernel(AscendTritonJitKernel["HiSparseRefillIndexKernel.CompileKey"]):
    kernel = _index_refill_kernel
    bind_launch_inputs = False

    @dataclass(frozen=True)
    class CompileKey:
        tile: int

    def dispatch(self, *, tile: int) -> CompileKey:
        return self.CompileKey(tile=tile)

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        extra = getattr(vllm_config, "additional_config", None) or {}
        return [self.dispatch(tile=_TILE)] if extra.get("hisparse_fused_refill", False) else []

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        return dict(
            destinations=TritonWarmupTensor(torch.int32),
            counts=TritonWarmupTensor(torch.int32),
            reverse=TritonWarmupTensor(torch.int32),
            table=TritonWarmupTensor(torch.int32),
            rows=4,
            logical_rows=16384,
            stride_rows=512,
            tile=key.tile,
        )

    @kernel_launcher
    def __call__(self, destinations, counts, reverse, table, rows, logical_rows, stride_rows, tile) -> LaunchSpec:
        return (rows * (_TOPK // tile),), dict(
            destinations=destinations,
            counts=counts,
            reverse=reverse,
            table=table,
            rows=rows,
            logical_rows=logical_rows,
            stride_rows=stride_rows,
            TOPK=_TOPK,
            PAGE=_PAGE,
            MAX_ROWS=_MAX_ROWS,
            TILE=tile,
            multibuffer=False,
        )


class HiSparseRefillRouteKernel(AscendTritonJitKernel["HiSparseRefillRouteKernel.CompileKey"]):
    kernel = _route_refill_kernel
    bind_launch_inputs = False

    @dataclass(frozen=True)
    class CompileKey:
        tile: int

    def dispatch(self, *, tile: int) -> CompileKey:
        return self.CompileKey(tile=tile)

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        extra = getattr(vllm_config, "additional_config", None) or {}
        return [self.dispatch(tile=_TILE)] if extra.get("hisparse_fused_refill", False) else []

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        return dict(
            ordered=TritonWarmupTensor(torch.int32),
            lengths=TritonWarmupTensor(torch.int32),
            counts=TritonWarmupTensor(torch.int32),
            reverse=TritonWarmupTensor(torch.int32),
            table=TritonWarmupTensor(torch.int32),
            routes=TritonWarmupTensor(torch.int32),
            rows=4,
            capacity=65536,
            stride_rows=512,
            tile=key.tile,
        )

    @kernel_launcher
    def __call__(
        self, ordered, lengths, counts, reverse, table, routes, rows, capacity, stride_rows, tile
    ) -> LaunchSpec:
        return (rows * (_TOPK // tile),), dict(
            ordered=ordered,
            lengths=lengths,
            counts=counts,
            reverse=reverse,
            table=table,
            routes=routes,
            rows=rows,
            capacity=capacity,
            stride_rows=stride_rows,
            TOPK=_TOPK,
            PAGE=_PAGE,
            MAX_ROWS=_MAX_ROWS,
            TILE=tile,
            multibuffer=False,
        )


_REFILL_INDEX = HiSparseRefillIndexKernel()
_REFILL_ROUTE = HiSparseRefillRouteKernel()


def register_refill_routes_warmup(vllm_config) -> None:
    _REFILL_INDEX.register_warmup(vllm_config)
    _REFILL_ROUTE.register_warmup(vllm_config)


def prepare_refill_routes(
    ordered: torch.Tensor,
    lengths: torch.Tensor,
    destinations: torch.Tensor,
    counts: torch.Tensor,
    capacity: int,
    stride_rows: int,
    *,
    stream=None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build one group-wide selection and destination/owner table for fused SFA."""
    device = ordered.device
    i32 = (torch.int32,)
    _check_tensor(ordered, "ordered", device, i32, ndim=2)
    rows, topk = ordered.shape
    if device.type != "npu" or topk != _TOPK or not 1 <= rows <= _MAX_ROWS:
        raise ValueError("HiSparse refill routes require 1..32 NPU selections with top-k 2048")
    _check_tensor(lengths, "lengths", device, i32, shape=(rows,))
    _check_tensor(destinations, "destinations", device, i32, shape=(rows, _TOPK))
    _check_tensor(counts, "counts", device, i32, shape=(rows,))
    if any(type(x) is not int or not 0 < x <= _INT32_MAX or x % _PAGE for x in (capacity, stride_rows)):
        raise ValueError("HiSparse refill capacity and page stride must be positive int32 multiples of 128 rows")

    logical_rows = ((capacity - 1) // stride_rows + 1) * _PAGE
    table = ordered.new_empty((rows, 2 * _TOPK))
    routes = torch.empty_like(ordered)
    # Allocate the outputs on the consuming stream. Only the temporary
    # reverse map belongs to the side stream. Join before consuming or
    # dropping the selection, including on a skipped attention call.
    if stream is not None:
        stream.wait_stream(torch.npu.current_stream())
    try:
        with torch.npu.stream(stream) if stream is not None else nullcontext():
            reverse = ordered.new_empty((logical_rows,))
            _REFILL_INDEX(destinations, counts, reverse, table, rows, logical_rows, stride_rows, _TILE)
            _REFILL_ROUTE(ordered, lengths, counts, reverse, table, routes, rows, capacity, stride_rows, _TILE)
    except Exception:
        if stream is not None:
            torch.npu.current_stream().wait_stream(stream)
        raise
    return routes, table
