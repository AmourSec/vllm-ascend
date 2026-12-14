# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Split GLM-5.2 QKV A output while refilling HiSparse Hot pages from a completed HBM packet."""

from dataclasses import dataclass
from typing import Any

import torch
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import LaunchSpec, TritonWarmupTensor
from vllm.triton_utils import tl, triton

from vllm_ascend.hisparse.cache_ops import _check_packed_cache, _check_tensor
from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel
from vllm_ascend.ops.triton.triton_utils import get_vectorcore_num, init_device_properties_triton

_Q_RANK = 2048
_KV_WIDTH = 576
_PAGE = 128
_TOPK = 2048


@triton.jit(
    do_not_specialize=["rows", "split_cores", "hot_rows", "page_stride"],
    do_not_specialize_on_alignment=["qkv_ptr", "payload_ptr", "hot_ptr", "destination_ptr", "counts_ptr"],
)
def _qkv_split_scatter_kernel(
    qkv_ptr,
    q_ptr,
    kv_ptr,
    payload_ptr,
    hot_ptr,
    destination_ptr,
    counts_ptr,
    rows,
    split_cores,
    hot_rows,
    page_stride: tl.int64,
    Q_RANK: tl.constexpr,
    KV_WIDTH: tl.constexpr,
    PAGE: tl.constexpr,
    TOPK: tl.constexpr,
):
    core = tl.program_id(0)
    kv_offset = tl.arange(0, 1024)
    if core < split_cores:
        # Materialize both dense slices in parallel with the historical writes.
        q_offset = tl.arange(0, Q_RANK)
        for row in range(core, rows, split_cores):
            base = qkv_ptr + row * (Q_RANK + KV_WIDTH)
            q = tl.load(base + q_offset)
            kv = tl.load(base + Q_RANK + kv_offset, kv_offset < KV_WIDTH, other=0)
            tl.store(q_ptr + row * Q_RANK + q_offset, q)
            tl.store(kv_ptr + row * KV_WIDTH + kv_offset, kv, kv_offset < KV_WIDTH)
    else:
        # Stripe the concatenation of live prefixes. The compact packet
        # ordinal advances even for a skipped destination.
        team = tl.num_programs(0) - split_cores
        ordinal = core - split_cores
        col = ordinal
        for query in range(rows):
            count = tl.minimum(TOPK, tl.maximum(tl.load(counts_ptr + query), 0))
            while col < count:
                slot = tl.load(destination_ptr + query * TOPK + col)
                if (slot >= 0) & (slot < hot_rows):
                    dst = (slot // PAGE).to(tl.int64) * page_stride + slot % PAGE * KV_WIDTH
                    src = ordinal.to(tl.int64) * KV_WIDTH
                    payload = tl.load(payload_ptr + src + kv_offset, kv_offset < KV_WIDTH, other=0)
                    tl.store(hot_ptr + dst + kv_offset, payload, kv_offset < KV_WIDTH)
                ordinal += team
                col += team
            col -= count


class HiSparseQkvSplitKernel(AscendTritonJitKernel["HiSparseQkvSplitKernel.CompileKey"]):
    kernel = _qkv_split_scatter_kernel
    bind_launch_inputs = False

    @dataclass(frozen=True)
    class CompileKey:
        q_rank: int

    def dispatch(self, *, q_rank: int) -> CompileKey:
        return self.CompileKey(q_rank=q_rank)

    def get_warmup_keys(self, vllm_config: Any) -> list[CompileKey]:
        extra = getattr(vllm_config, "additional_config", None) or {}
        return [self.dispatch(q_rank=_Q_RANK)] if extra.get("hisparse_qkv_refill") == "split" else []

    def warmup_inputs(self, key: CompileKey) -> dict[str, Any]:
        return dict(
            qkv=TritonWarmupTensor(torch.bfloat16),
            q=TritonWarmupTensor(torch.bfloat16),
            kv=TritonWarmupTensor(torch.bfloat16),
            payload=TritonWarmupTensor(torch.bfloat16),
            hot=TritonWarmupTensor(torch.bfloat16),
            destination=TritonWarmupTensor(torch.int32),
            counts=TritonWarmupTensor(torch.int32),
            rows=4,
            cores=64,
            hot_rows=4096,
            page_stride=4 * _PAGE * _KV_WIDTH,
            q_rank=key.q_rank,
        )

    @kernel_launcher
    def __call__(
        self, qkv, q, kv, payload, hot, destination, counts, rows, cores, hot_rows, page_stride, q_rank
    ) -> LaunchSpec:
        # At ~71 misses per query the split accounts for 2624 / (71*576 + 2624)
        # of the copy traffic. Always leave a nonempty refill team.
        split_cores = min(rows, max(1, cores // 16))
        return (cores,), dict(
            qkv_ptr=qkv,
            q_ptr=q,
            kv_ptr=kv,
            payload_ptr=payload,
            hot_ptr=hot,
            destination_ptr=destination,
            counts_ptr=counts,
            rows=rows,
            split_cores=split_cores,
            hot_rows=hot_rows,
            page_stride=page_stride,
            Q_RANK=q_rank,
            KV_WIDTH=_KV_WIDTH,
            PAGE=_PAGE,
            TOPK=_TOPK,
            multibuffer=False,
        )


_QKV_SPLIT = HiSparseQkvSplitKernel()


def register_qkv_split_warmup(vllm_config) -> None:
    _QKV_SPLIT.register_warmup(vllm_config)


def split_and_scatter(
    qkv: torch.Tensor,
    payload: torch.Tensor,
    hot: torch.Tensor,
    destination: torch.Tensor,
    counts: torch.Tensor,
    q_rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split dense BF16 QKV and write the already-published payload to unique Hot slots."""
    _check_packed_cache(hot)
    device = hot.device
    bf16 = (torch.bfloat16,)
    if q_rank != _Q_RANK or hot.shape[1:] != (_PAGE, _KV_WIDTH) or hot.dtype != torch.bfloat16:
        raise ValueError("HiSparse QKV split requires rank 2048 and BF16 Hot pages [128, 576]")
    _check_tensor(qkv, "qkv", device, bf16, ndim=2)
    rows = qkv.size(0)
    if qkv.size(1) != _Q_RANK + _KV_WIDTH or not 0 < rows < 2**31 // (_Q_RANK + _KV_WIDTH):
        raise ValueError("HiSparse QKV split requires nonempty [rows, 2624] within int32 indexing range")
    _check_tensor(destination, "destination", device, (torch.int32,), shape=(rows, _TOPK))
    _check_tensor(counts, "counts", device, (torch.int32,), shape=(rows,))
    _check_tensor(payload, "payload", device, bf16, ndim=4)
    if payload.shape[1:] != (1, 1, _KV_WIDTH) or payload.size(0) < rows * _TOPK:
        raise ValueError("HiSparse QKV split requires a full [capacity, 1, 1, 576] payload")
    start = hot.data_ptr()
    end = start + ((hot.size(0) - 1) * hot.stride(0) + _PAGE * _KV_WIDTH) * hot.element_size()
    for tensor in (qkv, payload, destination, counts):
        if tensor.data_ptr() < end and start < tensor.data_ptr() + tensor.numel() * tensor.element_size():
            raise ValueError("HiSparse QKV split inputs must not overlap Hot storage")
    init_device_properties_triton()
    cores = get_vectorcore_num()
    if cores < 2:
        raise RuntimeError("HiSparse QKV split requires at least two vector cores")
    q = qkv.new_empty((rows, _Q_RANK))
    kv = qkv.new_empty((rows, _KV_WIDTH))
    hot_rows = hot.size(0) * _PAGE
    _QKV_SPLIT(qkv, q, kv, payload, hot, destination, counts, rows, cores, hot_rows, hot.stride(0), _Q_RANK)
    return q, kv
