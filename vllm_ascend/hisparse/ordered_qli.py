# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Position-ordered FP8 index selection for HiSparse decode on Ascend 950."""

import torch


def supports_ordered_qli(wrapper) -> bool:
    """Check the per-layer cache contract, including mixed BF16/FP8 checkpoints."""
    # The attention implementation holds an IndexerWrapper. The scale and
    # cache dtypes are properties of the worker's underlying backend.
    indexer = getattr(wrapper, "impl", None)
    return (
        getattr(indexer, "enable_sparse_li_c8", False)
        and indexer.c8_k_cache_dtype == torch.float8_e4m3fn
        and indexer.c8_k_scale_cache_dtype == torch.float32
        and indexer.head_dim == 128
        and indexer.n_head in (8, 16, 24, 32, 64)
        and indexer.topk_tokens == 2048
    )


def _ordered_weights(weights: torch.Tensor, head_dim: int) -> torch.Tensor:
    """Expose [K | W] as a contiguous view so the kernel can DMA only W."""
    rows, heads = weights.shape
    width = head_dim + heads
    if weights.stride() == (width, 1) and weights.storage_offset() >= head_dim:
        return weights.as_strided((rows, width), (width, 1), weights.storage_offset() - head_dim)
    return weights.contiguous()


def ordered_qli(query, weights, indexer, metadata, query_scale) -> torch.Tensor:
    """Return ascending positions with bit 30 marking ties at the cutoff.

    Only the ordered resolver consumes these private indices. It strips
    the tag before planning and restores the native GT/EQ order for SFA.
    """
    from vllm_ascend.attention.indexer import QLIMetadataConfig, get_qli_metadata

    key, key_scale = indexer.k_cache.kv_cache
    if (
        query.dtype != torch.float8_e4m3fn
        or key.dtype != query.dtype
        or query_scale is None
        or query_scale.dtype != torch.float32
        or key_scale.dtype != torch.float32
        or weights.dtype != torch.bfloat16
        or key.shape[1:] != (128, 1, 128)
        or key_scale.shape != (*key.shape[:3], 1)
    ):
        raise ValueError("Ordered HiSparse QLI requires E4M3 Q/K, FP32 scales, BF16 weights and 128-token pages.")
    if metadata.block_table.size(1) * key.size(1) < indexer.topk_tokens:
        # No cutoff exists if the whole table fits strictly below K. The
        # shape bound is static, causal row lengths remain live in the graph.
        from vllm_ascend.ops.triton.hisparse_plan import short_ordered_indices

        output = torch.empty((weights.size(0), 1, indexer.topk_tokens), dtype=torch.int32, device=query.device)
        return short_ordered_indices(metadata.actual_seq_lengths_query, metadata.actual_seq_lengths_key, output)
    inputs = get_qli_metadata(
        getattr(metadata, "ordered_qli_inputs", None),
        QLIMetadataConfig(indexer.n_head, indexer.head_dim, 1, topk=indexer.topk_tokens),
        metadata.actual_seq_lengths_query,
        metadata.actual_seq_lengths_key,
        torch.ops._C_ascend.npu_quant_lightning_indexer_v2_metadata,
    )
    return torch.ops._C_ascend.npu_quant_lightning_indexer_v3(
        query.view(-1, indexer.n_head, indexer.head_dim),
        key,
        _ordered_weights(weights, indexer.head_dim),
        query_scale.view(-1, indexer.n_head),
        key_scale.squeeze(-1),
        indexer.topk_tokens,
        1,
        cu_seqlens_q=inputs.query_start_loc,
        seqused_k=inputs.seq_lens,
        block_table=metadata.block_table,
        metadata=inputs.metadata,
        layout_q="TND",
        layout_k="PA_BBND",
        mask_mode=3,
        cmp_ratio=1,
        candidate_mode=4,
        return_value=0,
    )[0]
