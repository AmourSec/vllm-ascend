# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Direct mapped-DDR refill for compact HiSparse ordered plans on Ascend 950."""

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


@triton.jit(
    do_not_specialize=["host_address", "num_rows", "topk", "host_rows", "hot_rows", "block_size", "block_stride"],
    do_not_specialize_on_alignment=["source_ptr", "destination_ptr", "counts_ptr", "hot_ptr"],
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
    ROW_BYTES: tl.constexpr,
    ROWS_PER_TILE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    host_ptr = host_address.to(tl.pointer_type(tl.uint8))
    offset = tl.arange(0, BLOCK)
    first = tl.program_id(1) * ROWS_PER_TILE
    # Stripe the concatenated live prefixes across the AIVs. Carrying the
    # next column across rows balances short plans without an extra scan,
    # atomics, or a materialized vector of per-miss addresses.
    column = tl.program_id(0)
    for row in range(first, tl.minimum(first + ROWS_PER_TILE, num_rows)):
        count = tl.maximum(0, tl.minimum(tl.load(counts_ptr + row), topk))
        while column < count:
            index = row * topk + column
            src = tl.load(source_ptr + index)
            dst = tl.load(destination_ptr + index)
            if (src >= 0) & (dst >= 0) & (dst < hot_rows):
                # Source pages are dense. HMA can interleave Hot blocks from
                # several layers, so a flattened destination would corrupt KV.
                dst_base = (dst // block_size).to(tl.int64) * block_stride + dst % block_size * ROW_BYTES
                payload = tl.load(
                    host_ptr + src.to(tl.int64) * ROW_BYTES + offset,
                    (src < host_rows) & (offset < ROW_BYTES),
                    other=0,
                )
                tl.store(hot_ptr + dst_base + offset, payload, offset < ROW_BYTES)
            column += tl.num_programs(0)
        column -= count


class HiSparseCopyKernel(AscendTritonJitKernel["HiSparseCopyKernel.CompileKey"]):
    kernel = _sparse_copy_kernel
    bind_launch_inputs = False

    @dataclass(frozen=True)
    class CompileKey:
        row_bytes: int

    def dispatch(self, *, row_bytes: int) -> CompileKey:
        return self.CompileKey(row_bytes=row_bytes)

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        return self._trace_dispatch(self.dispatch)(row_bytes=_ROW_BYTES)

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        return dict(
            host_address=1 << 40,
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
    ) -> LaunchSpec:
        return (cores, triton.cdiv(rows, _ROWS_PER_TILE)), dict(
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
) -> None:
    """Refill unique physical Hot rows in place on the current stream.

    Plan outputs are per-query compact prefixes of physical row pairs. The
    caller orders Host mirror completion, refill and the subsequent SFA read.
    """
    row_bytes, block_size, hot_rows, block_stride = _cache_layout(host_cache, hot_cache)
    device = hot_cache.device
    if not host_mapping.is_memfabric or host_mapping.device != device:
        raise ValueError("HiSparse ordered refill requires a MemFabric mapping on the cache NPU")
    if row_bytes not in _ROW_BYTES:
        raise ValueError(f"Unsupported packed HiSparse row width in bytes: {row_bytes}")
    _check_tensor(miss_host_rows, "miss_host_rows", device, (torch.int32,), ndim=2)
    rows, topk = miss_host_rows.shape
    _check_tensor(miss_hot_rows, "miss_hot_rows", device, (torch.int32,), shape=(rows, topk))
    _check_tensor(miss_counts, "miss_counts", device, (torch.int32,), shape=(rows,))
    if host_cache.size(0) >= 2**31 or rows * topk >= 2**31:
        raise ValueError("HiSparse host row IDs and descriptor offsets must fit int32")
    if not rows or not topk:
        return
    host_address = host_mapping.address_of(host_cache)
    init_device_properties_triton()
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
        get_vectorcore_num(),
    )
