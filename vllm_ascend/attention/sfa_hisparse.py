# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ascend SFA execution over upstream HiSparse's resident and hot cache pool."""

import math
from dataclasses import dataclass
from typing import cast

import torch
from torch.overrides import TorchFunctionMode
from vllm.config.compilation import CUDAGraphMode
from vllm.distributed import get_pcp_group
from vllm.forward_context import get_forward_context
from vllm.logger import logger
from vllm.v1.attention.backends.mla.index_group import HiSparseMLAIndexGroup, SparseMLAIndexGroupBuilder
from vllm.v1.attention.ops.metadata import compute_token_to_req_indices
from vllm.v1.hisparse.runtime import HiSparsePrefillStagingPlan
from vllm.v1.hisparse.runtime import build_hisparse_prefill_staging_plan as build_core_prefill_plan
from vllm.v1.worker.workspace import current_workspace_manager

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.attention.context_parallel.common_cp import get_cp_max_num_reqs
from vllm_ascend.attention.sfa_v1 import (
    AscendSFAImpl,
    AscendSFAMetadata,
    AscendSFAMetadataBuilder,
    needs_pcp_kv_gather,
)
from vllm_ascend.distributed.utils import all_gather_async
from vllm_ascend.hisparse import cache_ops
from vllm_ascend.hisparse.binding import PA_BLOCK_ALIGNMENT
from vllm_ascend.hisparse.c8 import C8_ROW_BYTES, c8_storage_view
from vllm_ascend.hisparse.cpu_prefetch import PrefetchSelection
from vllm_ascend.hisparse.ordered_qli import ordered_qli, supports_ordered_qli
from vllm_ascend.hisparse.pcp import hisparse_write_target, prepare_pcp_query_metadata, prepare_pcp_query_states
from vllm_ascend.ops.triton.hisparse import _TRITON_SCATTER_MIN_REPRESENTATIVES, scatter_min_representatives
from vllm_ascend.ops.triton.hisparse_qkv_split import register_qkv_split_warmup, split_and_scatter
from vllm_ascend.ops.triton.hisparse_refill_routes import prepare_refill_routes, register_refill_routes_warmup
from vllm_ascend.ops.triton.hisparse_sparse_copy import register_sparse_copy_warmup

# Bound the temporary D2D packing workspace independently of prefill length.
_ATTENTION_CHUNK_ROWS = 32


@dataclass
class _PendingPack:
    # None reserves a direct read. No split workspace has been written yet.
    stream: "torch.npu.Stream | None"
    selection: PrefetchSelection
    cache: torch.Tensor
    latent: torch.Tensor
    rope: torch.Tensor

    def matches(self, indices, cache, latent, rope):
        # Compare views without dispatching a device operator during capture.
        return all(
            original is view
            or (
                original.device == view.device
                and original.dtype == view.dtype
                and original.data_ptr() == view.data_ptr()
                and original.shape == view.shape
                and original.stride() == view.stride()
            )
            for original, view in (
                (self.selection.indices, indices),
                (self.cache, cache),
                (self.latent, latent),
                (self.rope, rope),
            )
        )


def finish_hisparse_kv_update(cache, metadata) -> None:
    """Publish real writes; capture forwards have no connector step to mirror.

    V2 runs both FULL-graph warmup and capture with runtime mode NONE.
    Preserve the device KV writes in those forwards, but leave Host mirror
    submission to the real connector step after graph replay.
    """
    if getattr(metadata, "hisparse_for_capture", False):
        return
    # Core finish_kv_update uses local query metadata; PCP mirror submission
    # must use gathered writes, which can include prefill from another rank.
    # Core exposes no backend hook to override this submission policy.
    if getattr(metadata, "hisparse_num_write_tokens", None) is None:
        cache.finish_kv_update()
    elif (
        not cache.dummy_batch
        and metadata.pcp_has_global_prefill
        and cache.submit_layer_mirror is not None
        and get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.FULL
    ):
        cache.submit_layer_mirror()


class _PrefillSourceSelection(TorchFunctionMode):
    """Keep Core's prefill source selection on NPU with its original semantics.

    torch-npu 2.10.0.post7 / CANN 9.2.1 can interleave rows for ``x[:, ids]``
    when x has one column. index_select has the same semantics and returns
    correct rows. Its int64 scatter amin also falls back to CPU; use a scoped
    device atomic min for the representative-page reduction. Remove these
    workarounds when the supported device stack handles both operations.
    """

    def __torch_function__(self, func, types, args=(), kwargs=None):
        options = kwargs or {}
        if func is torch.Tensor.scatter_reduce_ and len(args) == 4:
            tensor, dim, index, source = args
            if (
                tensor.device.type == "npu"
                and dim == 0
                and options.get("reduce") == "amin"
                and options.get("include_self", True)
            ):
                return scatter_min_representatives(tensor, index, source)
        if func is torch.Tensor.__getitem__:
            tensor, index = args
            if (
                tensor.device.type == "npu"
                and tensor.ndim == 2
                and isinstance(index, tuple)
                and len(index) == 2
                and isinstance(index[0], slice)
                and index[0] == slice(None)
                and isinstance(index[1], torch.Tensor)
                and index[1].ndim == 1
            ):
                return torch.index_select(tensor, 1, index[1])
        return func(*args, **(kwargs or {}))


class AscendHiSparsePrefillStagingPlan(HiSparsePrefillStagingPlan):
    def ensure_gpu_sources(self, resident_state_rows, state_indices, resident_block_size) -> None:
        # Core retains source-key caching, representative-page selection and
        # current Resident/Host masks. The override affects only this call.
        with _PrefillSourceSelection():
            super().ensure_gpu_sources(resident_state_rows, state_indices, resident_block_size)


def build_hisparse_prefill_staging_plan(
    block_table: torch.Tensor,
    seq_lens: torch.Tensor,
    block_size: int,
    staging_block_capacity: int,
) -> AscendHiSparsePrefillStagingPlan:
    plan = build_core_prefill_plan(block_table, seq_lens, block_size, staging_block_capacity)
    return AscendHiSparsePrefillStagingPlan(
        block_table=plan.block_table,
        row_ids=plan.row_ids,
        dst_rows=plan.dst_rows,
        miss_mask=plan.miss_mask,
        block_size=plan.block_size,
    )


@dataclass
class AscendHiSparsePrefillMetadata:
    host_staging_plan: AscendHiSparsePrefillStagingPlan


@dataclass
class AscendHiSparseMetadata(AscendSFAMetadata):
    req_id_per_token: torch.Tensor | None = None
    num_reqs: int = 0
    prefill: AscendHiSparsePrefillMetadata | None = None
    prefill_valid_token_mask: torch.Tensor | None = None
    hisparse_for_capture: bool = False


class AscendHiSparseMetadataBuilder(AscendSFAMetadataBuilder):
    def build_for_cudagraph_capture(self, common_attn_metadata, **kwargs):
        metadata = cast(AscendHiSparseMetadata, super().build_for_cudagraph_capture(common_attn_metadata, **kwargs))
        metadata.hisparse_for_capture = True
        return metadata

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device, **kwargs):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device, metadata_cls=AscendHiSparseMetadata, **kwargs)
        _TRITON_SCATTER_MIN_REPRESENTATIVES.register_warmup(vllm_config)
        if device.type == "npu" and get_ascend_config().hisparse_ordered_plan:
            register_sparse_copy_warmup(vllm_config)
            if get_ascend_config().hisparse_fused_refill:
                register_refill_routes_warmup(vllm_config)
            if get_ascend_config().hisparse_qkv_refill == "split":
                register_qkv_split_warmup(vllm_config)
        self._request_row_buffers: dict[int | None, torch.Tensor] = {}
        if self.use_pcp:
            # Core PCP creates a new int64 idx_mapping per batch; the resolver
            # needs a fixed int32 input. Later draft decode uses Core's global map.
            self._pcp_request_state_indices = torch.empty(
                get_cp_max_num_reqs(vllm_config), dtype=torch.int32, device=device
            )
        self._row_capacity = max(
            vllm_config.scheduler_config.max_num_batched_tokens,
            vllm_config.compilation_config.max_cudagraph_capture_size or 0,
        )

    def _build(
        self,
        common_attn_metadata,
        draft_index=None,
        pcp_context=None,
    ):
        metadata = cast(AscendHiSparseMetadata, super()._build(common_attn_metadata, draft_index, pcp_context))
        metadata.num_reqs = common_attn_metadata.num_reqs
        if draft_index not in self._request_row_buffers:
            self._request_row_buffers[draft_index] = torch.empty(
                self._row_capacity, device=self.device, dtype=torch.int32
            )
        # Use Core's device-boundary mapping with Ascend's padded input extent.
        # Keep separate backing storage for each captured MTP graph owner.
        # Map padding to the last request so prefill staging stays in bounds
        # after subtracting num_decodes. Actual query boundaries stay unchanged.
        metadata.req_id_per_token = compute_token_to_req_indices(
            metadata.query_start_loc,
            self._request_row_buffers[draft_index],
            metadata.num_input_tokens,
            metadata.num_input_tokens,
        )
        if pcp_context is not None:
            local_states = pcp_context.local_request_state_indices
            assert local_states is not None
            write_world_size = (
                get_pcp_group().world_size if needs_pcp_kv_gather(metadata, self.is_pcp_decode_sharded) else 1
            )
            prepare_pcp_query_metadata(metadata, self._pcp_request_state_indices, local_states, write_world_size)
        if metadata.num_prefills:
            # All layers in this metadata batch share the same token extent.
            rows = torch.arange(metadata.num_input_tokens, dtype=torch.int32, device=self.device)
            assert metadata.query_start_loc is not None
            metadata.prefill_valid_token_mask = rows[:, None] < metadata.query_start_loc[-1]
            seq_lens_cpu = metadata.seq_lens_cpu
            if seq_lens_cpu is None:
                # Capacity may use an upper bound; the staging plan receives
                # current device lengths to decide the actual copied rows.
                seq_lens_cpu = common_attn_metadata.seq_lens_cpu_upper_bound
            if seq_lens_cpu is None:
                raise RuntimeError("HiSparse prefill requires scheduler sequence-length bounds on CPU")
            prefill_lens = seq_lens_cpu[metadata.num_decodes :]
            capacity = int(((prefill_lens + metadata.block_size - 1) // metadata.block_size).sum())
            metadata.prefill = AscendHiSparsePrefillMetadata(
                build_hisparse_prefill_staging_plan(
                    metadata.block_table[metadata.num_decodes :],
                    metadata.seq_lens[metadata.num_decodes :],
                    metadata.block_size,
                    capacity,
                )
            )
        return metadata


class AscendHiSparseImpl(AscendSFAImpl):
    """Keep HiSparse residency decisions on device, with an SFA layout bridge."""

    _ordered_qli: bool = False
    _packed_sfa: bool = False
    _fused_refill: bool = False
    _defer_refill: bool = False
    _route_stream: "torch.npu.Stream | None" = None
    _qkv_refill: str = "off"
    _qkv_job: tuple | None = None
    _qkv_done: bool = False
    _observe_plan = None
    _pending_pack: _PendingPack | None = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if self.enable_sparse_sfa_turboquant:
            raise ValueError("Ascend HiSparse does not support TurboQuant")
        if self.enable_sparse_sfa_c8:
            if (
                self.c8_cache_dtype not in (torch.int8, torch.float8_e4m3fn)
                or (self.kv_lora_rank, self.qk_rope_head_dim) != (512, 64)
                or self.sfa_qsfa_tile_size != 128
            ):
                raise ValueError("HiSparse C8 requires native INT8/E4M3FN NoPE512/RoPE64 with FP32 scales")
        parallel = self.vllm_config.parallel_config
        if parallel.decode_context_parallel_size > 1:
            raise ValueError("Ascend HiSparse does not support DCP")
        builder = kwargs.get("index_group_builder")
        if builder is None:
            if self.topk_indices_buffer is None:
                raise ValueError("Ascend HiSparse requires a model sparse-index group")
            builder = SparseMLAIndexGroupBuilder(self.topk_indices_buffer)
        if self.enable_sparse_sfa_c8:
            row_width = C8_ROW_BYTES
        else:
            row_width = self.kv_lora_rank + self.qk_rope_head_dim
        self.index_group, self.index_group_index = builder.register_layer(
            self.has_indexer and not self.skip_topk,
            self.vllm_config,
            row_width=row_width,
            kv_cache_dtype=self.vllm_config.cache_config.cache_dtype,
        )
        if not isinstance(self.index_group, HiSparseMLAIndexGroup):
            raise RuntimeError("Ascend HiSparse was initialized without a HiSparse index group")
        self.hisparse_cache = self.index_group.cache(self.index_group_index)
        self.topk = self.index_group.logical_topk_indices.shape[-1]
        self._packed_sfa = get_ascend_config().hisparse_packed_sfa and not self._is_mtp_layer
        self._fused_refill = self._packed_sfa and get_ascend_config().hisparse_fused_refill
        mode = get_ascend_config().hisparse_qkv_refill
        if (
            mode != "off"
            and self.index_group_index > 0
            # Only a leader with an ordered plan can publish CPU packets.
            # Skip the extra projection weights for ordinary index-sharing groups.
            and getattr(self.hisparse_cache.runtime.index_group, "_ascend_cpu_prefetch", False)
            and not getattr(self.hisparse_cache.runtime.index_group, "_ascend_measure_prefetch", False)
            and not self._is_mtp_layer
            and not self.enable_sparse_sfa_c8
            and parallel.tensor_parallel_size == 1
            and self.vllm_config.lora_config is None
            and (self.topk, self.q_lora_rank, self.kv_lora_rank, self.qk_rope_head_dim) == (2048, 2048, 512, 64)
        ):
            self._configure_qkv_refill(mode)
        self._ordered_qli = (
            get_ascend_config().hisparse_ordered_plan
            and self.has_indexer
            and not self.skip_topk
            # A draft can reuse a previous mixed batch's untagged top-k.
            and not self._is_mtp_layer
            and supports_ordered_qli(self.indexer)
        )
        if self._ordered_qli:
            self.hisparse_cache.runtime.index_group._ascend_ordered = True
            self.hisparse_cache.runtime.index_group._ascend_cpu_prefetch = get_ascend_config().hisparse_cpu_prefetch
            extension = self.vllm_config.parallel_config.worker_extension_cls
            if extension:
                from vllm.utils.import_utils import resolve_obj_by_qualname

                self._observe_plan = getattr(resolve_obj_by_qualname(extension), "observe_hisparse_plan", None)
            self.hisparse_cache.runtime.index_group._ascend_measure_prefetch = self._observe_plan is not None
            logger.info_once("[hisparse] Ordered FP8 indexer and SparseKvPlan enabled.", scope="process")
        if self.topk % 128:
            raise ValueError("Ascend HiSparse SFA requires top-k to be divisible by 128")
        max_rows = max(
            self.vllm_config.scheduler_config.max_num_batched_tokens,
            self.vllm_config.compilation_config.max_cudagraph_capture_size or 0,
        )
        self._kv_staging_capacity = (max_rows + 127) // 128 * 128

    def _prepare_indexer_metadata(self, indexer_metadata, attn_metadata) -> None:
        # Metadata may be reused across layers. Clear the selector on mixed
        # batches and rollback layers so they retain the native LI/QLI path.
        pure_decode = attn_metadata.num_decode_tokens > 0 and not attn_metadata.num_prefills
        indexer_metadata.topk_selector = ordered_qli if self._ordered_qli and pure_decode else None

    def _fused_preprocess_type(self):
        # Reuse SFA's supported quantization/weight preparation. The HiSparse
        # handle supplies the final Resident cache and current write mapping.
        if self.enable_sparse_sfa_c8:
            from vllm_ascend.quantization.methods import (
                AscendW8A8DynamicLinearMethod,
                AscendW8A8MXFP8DynamicLinearMethod,
            )

            # Native Prolog ties its C8 payload dtype to the weight scheme.
            # Match the native INT8 or FP8 cache to its projection
            # scheme; other combinations retain SFA's separate quantizer.
            method = self._get_layer_quant_method(self.fused_qkv_a_proj)
            if (self.c8_cache_dtype == torch.int8 and type(method) is AscendW8A8DynamicLinearMethod) or (
                self.c8_cache_dtype == torch.float8_e4m3fn and type(method) is AscendW8A8MXFP8DynamicLinearMethod
            ):
                return super()._fused_preprocess_type()
        return None

    def _compose_sfa_kv_cache(self, kv_cache):
        return (kv_cache,)

    def _workspace(self, dtype):
        key = ("ascend_hisparse_attention", self.topk, self.kv_lora_rank, self.qk_rope_head_dim, dtype)

        def allocate():
            device = self.index_group.logical_topk_indices.device
            shape = (_ATTENTION_CHUNK_ROWS, self.topk, 1)
            return (
                torch.empty((*shape, self.kv_lora_rank), dtype=dtype, device=device),
                torch.empty((*shape, self.qk_rope_head_dim), dtype=dtype, device=device),
                torch.arange(_ATTENTION_CHUNK_ROWS * self.topk // 128, dtype=torch.int32, device=device).view(
                    _ATTENTION_CHUNK_ROWS, self.topk // 128
                ),
                torch.arange(self.topk, dtype=torch.int32, device=device).view(1, 1, self.topk),
                torch.arange(1, _ATTENTION_CHUNK_ROWS + 1, dtype=torch.int32, device=device),
            )

        return current_workspace_manager().get_persistent_resource(key, allocate)

    def _kv_workspace(self, dtype):
        # Non-C8 preprocessing consumes all gathered rank rows.
        capacity = self._kv_staging_capacity * self.vllm_config.parallel_config.prefill_context_parallel_size
        key = (
            "ascend_hisparse_kv_preprocess",
            capacity,
            self.kv_lora_rank,
            self.qk_rope_head_dim,
            dtype,
        )

        def allocate():
            device = self.index_group.logical_topk_indices.device
            shape = (capacity // 128, 128, 1)
            return (
                torch.empty((*shape, self.kv_lora_rank), dtype=dtype, device=device),
                torch.empty((*shape, self.qk_rope_head_dim), dtype=dtype, device=device),
                torch.arange(capacity, dtype=torch.int64, device=device),
            )

        return current_workspace_manager().get_persistent_resource(key, allocate)

    def _c8_length_workspace(self):
        def allocate():
            device = self.index_group.logical_topk_indices.device
            return tuple(torch.empty(1, dtype=torch.int32, device=device) for _ in range(2))

        return current_workspace_manager().get_persistent_resource(("ascend_hisparse_c8_lengths",), allocate)

    def _pcp_prolog_workspace(self):
        def allocate():
            device = self.index_group.logical_topk_indices.device
            return (
                torch.empty(
                    (self._kv_staging_capacity // 128, 128, 1, C8_ROW_BYTES),
                    dtype=self.c8_cache_dtype,
                    device=device,
                ),
                torch.arange(self._kv_staging_capacity, dtype=torch.int64, device=device),
            )

        # Layers execute sequentially on the same stream. Share scratch across
        # layers while keeping its address fixed for graph capture/replay.
        key = ("ascend_hisparse_pcp_prolog", self._kv_staging_capacity, self.c8_cache_dtype)
        return current_workspace_manager().get_persistent_resource(key, allocate)

    def _prolog_slot_mapping(self, mapping, num_input_rows):
        context = get_forward_context()
        scope = getattr(context, "_ascend_hisparse_resident_i64", None)
        if scope is None:
            scope = context._ascend_hisparse_resident_i64 = {}
        # Exact slot aliases across layers share one cast. The captured cast
        # reads current slots again on replay, even when the address is stable.
        key = (
            mapping.data_ptr(),
            mapping.numel(),
            num_input_rows,
            mapping.device,
            torch.npu.current_stream().npu_stream,
        )
        cached = scope.get(key)
        if cached is None:
            slots = mapping.to(torch.int64)
            # Core returns the effective write prefix. Prolog computes queries
            # for every input row and skips cache writes at -1 slots. Graph
            # replay's changing padding is already set by the slot producer.
            if mapping.numel() < num_input_rows:
                slots = torch.nn.functional.pad(slots, (0, num_input_rows - mapping.numel()), value=-1)
            cached = (mapping.untyped_storage(), slots)
            scope[key] = cached
        return cached[1]

    def _sfa_preprocess_prolog_v3(self, hidden_states, kv_cache, cos, sin, slot_mapping, *, attn_metadata=None):
        if attn_metadata is None:
            raise ValueError("HiSparse Prolog requires current row-validity metadata")
        rows = hidden_states.shape[0]
        if self.pcp_enabled and needs_pcp_kv_gather(attn_metadata, self.is_pcp_decode_sharded):
            # Prolog writes local rows before the collective. Its cache indices
            # cannot use the rank-major global Resident write mapping yet.
            scratch, local_slots = self._pcp_prolog_workspace()
            return super()._sfa_preprocess_prolog_v3(
                hidden_states,
                (scratch,),
                cos,
                sin,
                local_slots[:rows],
                attn_metadata=attn_metadata,
            )
        cache = self.hisparse_cache
        destination, mapping, _ = hisparse_write_target(cache, attn_metadata, rows, slot_mapping.numel())
        result = super()._sfa_preprocess_prolog_v3(
            hidden_states,
            (destination.unsqueeze(2),),
            cos,
            sin,
            self._prolog_slot_mapping(mapping, rows),
            attn_metadata=attn_metadata,
        )
        finish_hisparse_kv_update(cache, attn_metadata)
        return result

    def _sync_pcp_kv_cache(self, kv_cache, attn_metadata):
        scratch, _ = self._pcp_prolog_workspace()
        rows = attn_metadata.num_input_tokens
        packed = scratch.view(torch.int8).view(-1, scratch.shape[-1])[:rows]
        # Preserve C8 latent, BF16 RoPE and FP32 scales byte-for-byte. The
        # collective has the same rank-major ordering as gathered slot mapping.
        gathered = get_pcp_group().all_gather(packed, dim=0)
        self._scatter_c8_kv(gathered.view(torch.uint8), gathered.shape[0], attn_metadata)

    def _scatter_c8_kv(self, packed, num_slot_rows, attn_metadata):
        cache = self.hisparse_cache
        destination, mapping, count = hisparse_write_target(cache, attn_metadata, packed.shape[0], num_slot_rows)
        payload = packed[:count]
        cache_ops.scatter_packed_kv(
            payload,
            payload[:, :0],
            destination.view(torch.uint8),
            mapping,
            getattr(attn_metadata, "hisparse_num_valid_write_rows", attn_metadata.query_start_loc[-1:]),
        )
        finish_hisparse_kv_update(cache, attn_metadata)

    def forward(self, layer_name, hidden_states, kv_cache, attn_metadata, output=None):
        if self.enable_sparse_sfa_c8:
            self._c8_length_workspace()
            if self.pcp_enabled:
                self._pcp_prolog_workspace()
        else:
            self._workspace(hidden_states.dtype)
        if self.qk_rope_head_dim and not self.enable_sparse_sfa_c8:
            # Include preprocessing scratch in profiling and allocate it before
            # graph capture, including dummy forwards without attention metadata.
            self._kv_workspace(hidden_states.dtype)
        self.index_group.prepare_for_batch(self.index_group_index, attn_metadata)
        ops = getattr(getattr(self.hisparse_cache, "runtime", None), "cache_ops", None)
        prefetch = getattr(ops, "prefetch", None)
        if self.index_group_index == 0:
            prepare_pcp_query_states(self.hisparse_cache, attn_metadata)
            # A prefill or an empty batch can bypass the leader's decode plan.
            if prefetch is not None:
                prefetch.active = False
                prefetch.attention_rows = None
        elif attn_metadata is not None and not attn_metadata.num_prefills and attn_metadata.num_decode_tokens:
            if prefetch is not None and prefetch.active and ops.follower is not None:
                self._stage_refill(prefetch, ops.follower, attn_metadata)
        try:
            result = super().forward(layer_name, hidden_states, kv_cache, attn_metadata, output)
            if self._defer_refill or self._qkv_job is not None:
                # A padded follower can skip attention. Its Hot state must
                # still reflect the leader's plan before the next decode.
                prefetch.wait(ops.follower)
            return result
        finally:
            self._defer_refill = False
            self._qkv_job = None
            self._qkv_done = False
            self._join_refill_routes()
            # Drain a submitted pack even if this forward skipped attention.
            if self._pending_pack is not None:
                self._join_attention_pack()

    def _configure_qkv_refill(self, mode):
        if mode == "projection":
            from vllm_ascend.quantization.methods import AscendW8A8MXFP8DynamicLinearMethod

            proj = self.fused_qkv_a_proj
            method = self._get_layer_quant_method(proj)
            if (
                type(method) is not AscendW8A8MXFP8DynamicLinearMethod
                or method.group_size != 32
                or proj.bias is not None
            ):
                return
            proj._hisparse_qkv_projection = True
        self._qkv_refill = mode

    def _project_qkv_a(self, hidden_states):
        if self._qkv_job is None:
            return super()._project_qkv_a(hidden_states)

        pf, layer = self._qkv_job
        _, destination, counts = pf.pending
        hot = pf.layers[layer][2]
        proj = self.fused_qkv_a_proj
        self._qkv_job = None
        if hidden_states.dtype == torch.bfloat16 and hidden_states.shape == (counts.numel(), 6144):
            if self._qkv_refill == "split":
                qkv = proj(hidden_states)[0]
                if qkv.dtype != torch.bfloat16 or not qkv.is_contiguous():
                    pf.stage(layer)
                    return qkv.split([2048, 576], dim=-1)
                result = split_and_scatter(qkv, pf.fused_payload(layer), hot, destination, counts, self.q_lora_rank)
            else:
                method = self._get_layer_quant_method(proj)
                x, xs = method._quantize_input(proj, hidden_states)
                result = torch.ops._C_ascend.hisparse_qkv_scatter(
                    x,
                    proj._hisparse_qkv_weight,
                    xs.view(torch.uint8),
                    proj._hisparse_qkv_scale,
                    pf.fused_payload(layer),
                    hot,
                    destination,
                    counts,
                )
            # Hot and both outputs are now ordered on the current stream.
            self._qkv_done = True
            return result
        pf.stage(layer)
        return super()._project_qkv_a(hidden_states)

    def _stage_refill(self, pf, layer, metadata):
        """Choose one owner of this layer's strict wait and Hot write."""
        self._defer_refill = False
        if (
            self._qkv_refill != "off"
            and layer == self.index_group_index - 1
            and pf.totals is None
            and pf.storage.native_control is not None
            and pf.pending is not None
            and not self.pcp_enabled
            and 1 < metadata.num_decode_tokens <= 16
            and (self._qkv_refill == "split" or hasattr(self.fused_qkv_a_proj, "_hisparse_qkv_weight"))
        ):
            hot = pf.layers[layer][2]
            _, destination, counts = pf.pending
            rows = metadata.num_decode_tokens
            if (
                hot.dtype == torch.bfloat16
                and hot.shape[1:] == (128, 576)
                and hot.stride()[1:] == (576, 1)
                and hot.stride(0) >= 128 * 576
                and hot.stride(0) % 576 == 0
                and destination.shape == (rows, 2048)
                and counts.shape == (rows,)
                and all(t.dtype == torch.int32 and t.is_contiguous() for t in (destination, counts))
            ):
                self._qkv_job = (pf, layer)
                return
        if (
            self._fused_refill
            and layer == self.index_group_index - 1
            and pf.totals is None
            and pf.storage.native_control is not None
            and pf.attention_rows is not None
            and pf.pending is not None
            and not self.pcp_enabled
        ):
            cache = self.index_group.physical_kv_cache(self.index_group_index)
            hot = pf.layers[layer][2]
            _, destination, counts = pf.pending
            rows = metadata.num_decode_tokens
            # An HMA view starts at this layer's first page, but consecutive
            # logical Hot pages may be several physical pages apart.
            if (
                self._can_read_packed(cache, pf.attention_rows)
                and pf.attention_rows.ordered.size(0) == rows
                and hot.data_ptr() == cache.data_ptr()
                and hot.dtype == cache.dtype
                and hot.shape[1:] == (128, 576)
                and hot.stride()[1:] == (576, 1)
                and hot.stride(0) >= 128 * 576
                and hot.stride(0) % (128 * 576) == 0
                and (hot.size(0) - 1) * hot.stride(0) + 128 * 576 <= cache.numel()
                and destination.shape == (rows, 2048)
                and counts.shape == (rows,)
                and destination.is_contiguous()
                and counts.is_contiguous()
            ):
                # An HMA view may include trailing pages from other layers.
                # Only the span through this layer's last Hot page identifies
                # the layout. Build once alongside the first follower's QKV.
                stride = hot.stride(0) // 576
                span = (hot.size(0) - 1) * stride + 128
                selection = pf.attention_rows
                cached = selection.refill_routes
                if cached is None or cached[:2] != (span, stride):
                    stream = pf.storage.stream
                    routes, table = prepare_refill_routes(
                        selection.ordered, selection.lengths, destination, counts, span, stride, stream=stream
                    )
                    self._route_stream = stream
                    pf.attention_rows = selection._replace(refill_routes=(span, stride, routes, table))
                # Only defer after a successful dispatch. A failed graph
                # capture can reuse this layer before the next decode.
                self._defer_refill = True
                return
        pf.stage(layer)

    def _join_refill_routes(self):
        if self._route_stream is not None:
            torch.npu.current_stream().wait_stream(self._route_stream)
            self._route_stream = None

    def _can_read_packed(self, cache, selection):
        """Check graph-static properties before skipping the side-stream pack."""
        rows = selection.ordered.shape[0]
        return (
            self._packed_sfa
            and not self.enable_sparse_sfa_c8
            and (self.topk, self.kv_lora_rank, self.qk_rope_head_dim, self.num_kv_heads) == (2048, 512, 64, 1)
            and 1 < rows <= _ATTENTION_CHUNK_ROWS
            and cache.dtype == torch.bfloat16
            and cache.shape[1:] == (128, 576)
            and 0 < cache.size(0) <= (2**31 - 1) // 128
            and cache.is_contiguous()
            and cache.data_ptr() % 32 == 0
            and selection.ordered.shape == (rows, 2048)
            and selection.lengths.shape == (rows,)
            and all(
                t.dtype == torch.int32 and t.device == cache.device and t.is_contiguous()
                for t in (selection.ordered, selection.lengths)
            )
        )

    def _prefetch_attention(self, metadata, dtype):
        if (
            self.pcp_enabled
            or not self.index_group_index
            or dtype != torch.bfloat16
            or metadata.num_prefills
            or not metadata.num_actual_tokens
        ):
            return
        ops = self.hisparse_cache.runtime.cache_ops
        pf = getattr(ops, "prefetch", None)
        if (
            pf is None
            or not pf.active
            or pf.storage.native_control is None
            or pf.attention_rows is None
            or ops.follower is None
            or not (pf.staged[ops.follower] or self._defer_refill or self._qkv_done)
        ):
            return
        selection = pf.attention_rows
        count = selection.ordered.shape[0]
        if metadata.num_decode_tokens != count:
            return
        cache = self.index_group.physical_kv_cache(self.index_group_index)
        latent, rope, *_ = self._workspace(dtype)
        if ops.follower == self.index_group_index - 1 and self._can_read_packed(cache, selection):
            # The main stream writes current KV and joins the layer's historical
            # refill via prefetch.wait before consuming this selection.
            self._pending_pack = _PendingPack(None, selection, cache, latent[:count], rope[:count])
            return
        if self._defer_refill:
            # A mismatched selection must join a separate refill before packing.
            return
        stream = pf.storage.stream
        # The same stream has already enqueued this layer's historical refill.
        # Join the current KV write and the previous reader of the shared SFA
        # workspace before packing in parallel with the query projection.
        stream.wait_stream(torch.npu.current_stream())
        pack = _PendingPack(stream, selection, cache, latent[:count], rope[:count])
        self._pending_pack = pack
        with torch.npu.stream(stream):
            cache_ops.pack_attention_rows(cache, selection.ordered, pack.latent, pack.rope, self.kv_lora_rank)

    def _join_attention_pack(self):
        pack = self._pending_pack
        if pack is not None:
            if pack.stream is not None:
                torch.npu.current_stream().wait_stream(pack.stream)
            self._pending_pack = None
        return pack

    def exec_kv(self, kv_no_split, cos, sin, kv_cache, slots, attn_metadata, *, defer_wait=False):
        if not self.pcp_enabled or not needs_pcp_kv_gather(attn_metadata, self.is_pcp_decode_sharded):
            return super().exec_kv(kv_no_split, cos, sin, kv_cache, slots, attn_metadata, defer_wait=defer_wait)

        # HiSparse PCP retains rank-major rows, including invalid duplicate
        # decode slots, to match the Resident and Host-mirror write layout.
        if not self.qk_rope_head_dim:
            # The NoPE projection omits padding, while slots retain the rank stride.
            pad = attn_metadata.num_input_tokens - kv_no_split.shape[0]
            if pad < 0:
                raise ValueError("SFA PCP KV exceeds the rank-local padded token count.")
            if pad:
                kv_no_split = torch.nn.functional.pad(kv_no_split, (0, 0, 0, pad))
        inputs = (kv_no_split, cos, sin) if self.qk_rope_head_dim else (kv_no_split,)
        group = get_pcp_group()
        sends = tuple(value.contiguous() for value in inputs)
        pending = tuple(all_gather_async(value, group) for value in sends)
        slots = slots[: group.world_size * kv_no_split.shape[0]]

        def finish():
            # Keep the communication inputs alive until every gather completes.
            _ = sends
            for _, work in pending:
                if work is not None:
                    work.wait()
            if not self.qk_rope_head_dim:
                return self._exec_kv_local(pending[0][0], cos, sin, kv_cache, slots, attn_metadata)
            gathered_kv, gathered_cos, gathered_sin = (value for value, _ in pending)
            return self._exec_kv_local(gathered_kv, gathered_cos, gathered_sin, kv_cache, slots, attn_metadata)

        return finish if defer_wait else finish()

    def _exec_kv_local(self, kv_no_split, cos, sin, kv_cache, slots, attn_metadata):
        from vllm_ascend.hisparse.cache_ops import scatter_packed_kv

        assert self.kv_a_layernorm is not None
        if self.enable_sparse_sfa_c8:
            from vllm_ascend.hisparse.c8 import pack_c8_components

            rope, latent, scales = super()._exec_kv_local(kv_no_split, cos, sin, kv_cache, slots, attn_metadata)
            packed = pack_c8_components(latent.contiguous(), rope.contiguous(), scales.contiguous())
            self._scatter_c8_kv(packed, slots.numel(), attn_metadata)
            return rope, latent, scales
        values = kv_no_split.reshape(-1, self.kv_lora_rank + self.qk_rope_head_dim)
        num_tokens = values.shape[0]
        if self.qk_rope_head_dim:
            latent_cache, rope_cache, local_slots = self._kv_workspace(values.dtype)
            if num_tokens > local_slots.numel():
                raise ValueError("HiSparse KV preprocessing exceeds its profiled token capacity")
            # Match ordinary SFA's fused RMSNorm/RoPE rounding. Separate RMSNorm
            # can differ by a BF16 ULP near a rounding midpoint. Local slots
            # isolate padding from the real resident/hot destination below.
            super()._exec_kv_local(
                values, cos, sin, (latent_cache, rope_cache), local_slots[:num_tokens], attn_metadata
            )
            latent = latent_cache.view(-1, self.kv_lora_rank)[:num_tokens]
            rope = rope_cache.view(-1, self.qk_rope_head_dim)[:num_tokens]
        else:
            # The native NoPE path uses the layer's normalization implementation.
            latent = self.kv_a_layernorm(values)
            rope = values[:, self.kv_lora_rank :]
        cache = self.hisparse_cache
        destination, mapping, num_rows = hisparse_write_target(cache, attn_metadata, num_tokens, slots.numel())
        num_valid_rows = getattr(attn_metadata, "hisparse_num_valid_write_rows", attn_metadata.query_start_loc[-1:])
        scatter_packed_kv(latent[:num_rows], rope[:num_rows], destination, mapping, num_valid_rows)
        # The common connector mirrors resident rows after this write. Draft
        # rows are deferred until the next step, and FULL graphs are mirrored
        # by finish_forward after replay.
        finish_hisparse_kv_update(cache, attn_metadata)
        self._prefetch_attention(attn_metadata, values.dtype)
        return rope, latent

    def _store_packed_kv_cache(self, k_pe, k_nope, knope_scale, kv_cache, slot_mapping_sfa, attn_metadata) -> None:
        # exec_kv has already written through the current HiSparse destination
        # and row mapping. The ordinary C8 store uses source slots instead,
        # which would duplicate the write and can overwrite unrelated slab rows.
        return

    def _c8_physical_attention(self, query, query_rope, cache, indices, *, indices_are_mapped=False, lengths=None):
        """Adapt native packed rows to the existing quantized SFA operation.

        Keep compaction stable, including duplicates. Decode lengths describe
        binding/graph geometry; Prefill retains current device writes. Neither
        path introduces a Host read or a new stream/event policy.
        """
        from vllm_ascend.hisparse.c8 import compact_c8_indices, map_c8_physical_indices

        query_ends, key_length = self._c8_length_workspace() if lengths is None else lengths
        scale = self.scale
        view, block, stride_rows, capacity = c8_storage_view(cache)
        rows = query.shape[0]
        if query.ndim != 3 or query.dtype != torch.bfloat16 or query.shape[-1] != self.kv_lora_rank or rows <= 0:
            raise ValueError("HiSparse C8 query must be nonempty BF16 [queries, heads, 512]")
        if query_rope.shape != (*query.shape[:-1], 64) or query_rope.dtype != query.dtype:
            raise ValueError("HiSparse C8 requires matching BF16 query RoPE")
        if indices.ndim != 2 or indices.shape[0] != rows or indices.shape[1] <= 0 or indices.shape[1] % 128:
            raise ValueError("HiSparse C8 top-k width must be positive and divisible by 128")
        if query.device.type != "npu" or any(
            tensor.device != query.device for tensor in (query_rope, cache, indices, query_ends, key_length)
        ):
            raise ValueError("HiSparse C8 inputs must share one NPU")
        if any(tensor.shape != (1,) or tensor.dtype != torch.int32 for tensor in (query_ends, key_length)):
            raise ValueError("HiSparse C8 lengths must be int32 scalar tensors")
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("HiSparse C8 attention scale must be finite and positive")
        mapped = (
            indices
            if indices_are_mapped
            else compact_c8_indices(map_c8_physical_indices(indices, block, stride_rows, capacity))
        )
        packed_query = torch.cat((query, query_rope), dim=-1)
        if lengths is None:
            query_ends.fill_(rows)
            key_length.fill_(view.shape[0])
        result = torch.ops._C_ascend.npu_kv_quant_sparse_flash_attention_vllm(
            query=packed_query,
            key=view,
            value=view,
            sparse_indices=mapped.unsqueeze(1),
            scale_value=scale,
            sparse_block_size=1,
            actual_seq_lengths_query=query_ends,
            actual_seq_lengths_kv=key_length,
            layout_query="TND",
            layout_kv="TND",
            sparse_mode=0,
            attention_mode=2,
            quant_scale_repo_mode=1,
            tile_size=128,
            key_quant_mode=2,
            value_quant_mode=2,
            rope_head_dim=64,
            return_softmax_lse=False,
        )
        if isinstance(result, tuple):
            result = result[0]
        # Native C8 clears empty query/head ranges, including graph padding.
        # Avoid rescanning indices and allocating a second masked output.
        return result

    def _attention_physical(
        self,
        query,
        query_rope,
        packed_cache,
        physical_topk,
        *,
        indices_are_mapped=False,
        lengths=None,
        prefetch=None,
    ):
        """Join the prepared selection and any required refill before reading physical KV."""
        if self.enable_sparse_sfa_c8:
            return self._c8_physical_attention(
                query,
                query_rope,
                packed_cache,
                physical_topk,
                indices_are_mapped=indices_are_mapped,
                lengths=lengths,
            )
        from vllm_ascend.hisparse.cache_ops import pack_attention_rows

        latent, rope, block_table, indices, query_ends = self._workspace(query.dtype)
        # Join even on a mismatch. A synchronous fallback writes the same
        # scratch space as the side stream. Core publishes a single immutable
        # physical index matrix for all members of the ordered decode group.
        pending = self._join_attention_pack()
        rows = query.shape[0]
        shared = None
        packed_kv = None
        if prefetch is not None and pending is not None and pending.selection is prefetch.attention_rows:
            # Only one whole decode chunk can share the leader's selection.
            if rows <= _ATTENTION_CHUNK_ROWS and pending.matches(
                physical_topk, packed_cache, latent[:rows], rope[:rows]
            ):
                if pending.stream is not None:
                    shared = pending.selection
                elif (
                    query.ndim == 3
                    and query.shape[-1] == 512
                    and (1 <= query.shape[1] <= 64 or query.shape[1] == 128)
                    and query_rope is not None
                    and query_rope.shape == (*query.shape[:2], 64)
                    and query.dtype == query_rope.dtype == torch.bfloat16
                    and query.device == query_rope.device == packed_cache.device
                    and rows == pending.selection.ordered.size(0)
                    and not indices_are_mapped
                ):
                    shared = pending.selection
                    packed_kv = packed_cache.unsqueeze(2)
            if self.index_group_index == len(prefetch.staged):
                prefetch.attention_rows = None
        if self._defer_refill:
            self._join_refill_routes()
            layer = self.index_group_index - 1
            self._defer_refill = False
            if packed_kv is not None:
                # One whole decode chunk, with no outstanding side-stream pack.
                # After dispatch the operator owns the Hot mutation. Never
                # retry a failed operator with partially updated pages.
                _, _, counts = prefetch.pending
                _, stride_rows, routes, table = shared.refill_routes
                bounded = shared.bounded if shared.bounded is not None else shared.lengths.clamp_min(1)
                result = torch.ops._C_ascend.hisparse_scatter_sfa(
                    query,
                    packed_kv,
                    prefetch.fused_payload(layer),
                    routes.unsqueeze(1),
                    table,
                    counts,
                    query_ends[:rows],
                    bounded,
                    query_rope,
                    self.scale,
                    stride_rows,
                )
                empty = shared.empty if shared.empty is not None else shared.lengths == 0
                cache_ops.clear_empty_attention(result, shared.lengths, empty)
                return result
            # Q, RoPE, or the physical selection changed after staging. A
            # separate scatter still waits for the very same CPU packet.
            prefetch.wait(layer)
        positions = indices.view(1, -1).to(torch.float32) if shared is None else None
        outputs = []
        for start in range(0, query.shape[0], _ATTENTION_CHUNK_ROWS):
            end = min(start + _ATTENTION_CHUNK_ROWS, query.shape[0])
            count = end - start
            selected_latent, selected_rope = latent[:count], rope[:count]
            publish_selection = False
            if shared is not None:
                valid_lengths = shared.lengths
                selected_indices = shared.ordered.unsqueeze(1) if packed_kv is not None else shared.sparse_indices
            else:
                # Move holes to the tail without changing valid order, duplicates
                # or BF16 reductions. Unique FP32 keys avoid ArgSort on AiCPU.
                physical = physical_topk[start:end]
                keys = positions + (physical < 0).to(torch.float32) * physical.shape[-1]
                physical = physical.gather(1, keys.sort(dim=-1).indices)
                valid = physical >= 0
                valid_lengths = valid.sum(dim=-1, dtype=torch.int32)
                pack_attention_rows(packed_cache, physical, selected_latent, selected_rope, self.kv_lora_rank)
                selected_indices = torch.where(valid[:, None, :], indices, -1)
                if (
                    prefetch is not None
                    and self._ordered_qli
                    and prefetch.storage.native_control is not None
                    and not self.pcp_enabled
                    and query.dtype == torch.bfloat16
                    and 1 < rows <= _ATTENTION_CHUNK_ROWS
                    and (self.topk, self.kv_lora_rank, self.qk_rope_head_dim) == (2048, 512, 64)
                ):
                    publish_selection = True
            bounded = shared.bounded if shared is not None else None
            bounded = valid_lengths.clamp_min(1) if bounded is None else bounded
            if packed_kv is not None:
                key = key_rope = packed_kv
            else:
                key = selected_latent.view(-1, 128, 1, self.kv_lora_rank)
                key_rope = selected_rope.view(-1, 128, 1, self.qk_rope_head_dim) if self.qk_rope_head_dim else None
            result = torch.ops._C_ascend.npu_sparse_flash_attention(
                query=query[start:end],
                key=key,
                value=key,
                sparse_indices=selected_indices,
                scale_value=self.scale,
                sparse_block_size=1,
                block_table=block_table[:count],
                actual_seq_lengths_query=query_ends[:count],
                actual_seq_lengths_kv=bounded,
                query_rope=query_rope[start:end] if self.qk_rope_head_dim else None,
                key_rope=key_rope,
                layout_query="TND",
                layout_kv="PA_BSND_PACKED" if packed_kv is not None else "PA_BSND",
                sparse_mode=3,
                attention_mode=2,
            )
            if isinstance(result, tuple):
                result = result[0]
            empty = shared.empty if shared is not None else None
            empty = valid_lengths == 0 if empty is None else empty
            if publish_selection:
                prefetch.attention_rows = PrefetchSelection(
                    physical_topk, physical, valid_lengths, selected_indices, bounded, empty
                )
            if packed_kv is not None:
                # The packed operator allocates its own output, distinct from Q and KV.
                cache_ops.clear_empty_attention(result, valid_lengths, empty)
            else:
                result = result.masked_fill(empty[:, None, None], 0)
            outputs.append(result)
        return torch.cat(outputs, dim=0) if len(outputs) > 1 else outputs[0]

    def _can_use_paged_prefill(self, query, query_rope, logical_topk, metadata, query_ends, key_lengths) -> bool:
        num_prefill_tokens = metadata.num_actual_tokens - metadata.num_decode_tokens
        return (
            query_rope is not None
            and not metadata.hisparse_for_capture
            and num_prefill_tokens > 0
            and metadata.num_reqs == metadata.num_decodes + metadata.num_prefills
            and min(query.shape[0], query_rope.shape[0], logical_topk.shape[0]) >= num_prefill_tokens
            and query_ends.shape == key_lengths.shape == (metadata.num_reqs,)
        )

    def _run_paged_prefill(
        self, query, query_rope, logical_topk, metadata, query_ends, key_lengths, kv_cache, block_table
    ):
        num_decodes = metadata.num_decodes
        num_decode_tokens = metadata.num_decode_tokens
        num_prefill_tokens = metadata.num_actual_tokens - num_decode_tokens
        if num_decodes:
            query_ends = query_ends[num_decodes:] - num_decode_tokens
            key_lengths = key_lengths[num_decodes:]
        return super()._execute_sparse_flash_attention_process(
            query[:num_prefill_tokens],
            query_rope[:num_prefill_tokens],
            kv_cache,
            logical_topk[:num_prefill_tokens].unsqueeze(1),
            metadata,
            query_ends,
            key_lengths,
            block_table=block_table,
        )

    def _try_c8_resident_prefill(self, query, query_rope, logical_topk, metadata, query_ends, key_lengths):
        if not self.enable_sparse_sfa_c8 or not self._can_use_paged_prefill(
            query, query_rope, logical_topk, metadata, query_ends, key_lengths
        ):
            return None
        cache = self.hisparse_cache
        view = cache.view
        state_indices = cache.runtime.request_state_indices
        if (
            not cache.all_context_pages_resident
            or cache.dummy_batch
            or cache.draft_layer
            or view is None
            or cache.block_table is None
            or state_indices is None
            or state_indices.numel() < metadata.num_reqs
            or get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE
            or torch.npu.is_current_stream_capturing()
        ):
            return None

        # Read the exact layer's live Resident table after the connector updates
        # it. Reinterpret the HMA-strided C8 slab as sub-pages of size
        # gcd(stride_rows, block_size) so PA_BSND reads it directly with 0 copy.
        try:
            flat_view, block, stride_rows, _ = c8_storage_view(view.cache)
        except ValueError:
            return None
        pa_block_size = math.gcd(stride_rows, block)
        if pa_block_size % PA_BLOCK_ALIGNMENT:
            return None
        sub_pages = block // pa_block_size
        page_stride = stride_rows // pa_block_size
        storage = flat_view.view(-1, pa_block_size, 1, C8_ROW_BYTES)

        num_decodes = metadata.num_decodes
        prefill_states = state_indices[num_decodes : metadata.num_reqs].clamp_min(0).to(torch.long)
        table = cache.block_table.index_select(0, prefill_states).clamp_min_(0).mul_(page_stride)
        if sub_pages > 1:
            offsets = torch.arange(sub_pages, device=table.device, dtype=table.dtype)
            table = (table.unsqueeze(-1) + offsets).flatten(1)
        output = self._run_paged_prefill(
            query, query_rope, logical_topk, metadata, query_ends, key_lengths, (storage,), table
        )
        logger.info_once(
            "[hisparse] Resident paged Prefill active: mixed=%s, pa_block_size=%d",
            bool(num_decodes),
            pa_block_size,
            scope="process",
        )
        return output

    def _execute_sparse_flash_attention_process(
        self,
        ql_nope,
        q_pe,
        kv_cache,
        topk_indices,
        attn_metadata,
        actual_seq_lengths_query,
        actual_seq_lengths_key,
        block_table=None,
    ):
        metadata = attn_metadata
        logical = topk_indices.squeeze(1) if topk_indices.ndim == 3 else topk_indices
        assert metadata.req_id_per_token is not None
        assert metadata.query_start_loc is not None
        if metadata.num_prefills:
            assert metadata.prefill_valid_token_mask is not None
            logical = torch.where(metadata.prefill_valid_token_mask[: logical.shape[0]], logical, -1)
        # Decode's resolver already masks graph padding from this same device
        # scalar. Keep that validation at the producer of physical indices.
        self.index_group.set_logical_topk_ready(self.index_group_index)
        outputs = []
        num_decode = metadata.num_decode_tokens
        cache = self.hisparse_cache
        if num_decode:
            assert cache.source_block_table is not None
            if self._ordered_qli:
                # The writer and Core's Host mirror both use these Resident
                # slots. Each group member writes its own payload at the same
                # row before consuming the leader's shared physical indices.
                cache.runtime.cache_ops.ordered_inputs = (
                    None if metadata.num_prefills else (metadata.query_start_loc, metadata.seq_lens, cache.slot_mapping)
                )
                prefetch = getattr(cache.runtime.cache_ops, "prefetch", None)
                if prefetch is not None:
                    prefetch.active = not metadata.num_prefills and cache.prefetch_decode_group
                if self._observe_plan and not metadata.num_prefills:
                    # Optional worker diagnostics capture device inputs before
                    # later groups and the drafter reuse their backing buffers.
                    self._observe_plan(
                        cache.runtime.cache_ops.workspace.ordered,
                        metadata.query_start_loc,
                        metadata.seq_lens,
                        cache.slot_mapping,
                        cache.mirror_slot_mapping,
                        logical[:num_decode],
                    )
            # Keep mixed prefill/decode batches on the NPU residency resolver.
            # The generic index-group resident shortcut uses the CUDA sparse
            # index converter when a batch also contains prefill tokens.
            physical = cache.swap_in(
                metadata.req_id_per_token[:num_decode],
                block_table=cache.source_block_table,
                logical_topk_indices=logical[:num_decode],
                block_size=metadata.block_size,
                num_valid_rows=metadata.query_start_loc[-1:],
            )
            ops = cache.runtime.cache_ops
            prefetch = getattr(ops, "prefetch", None)
            if prefetch is not None and (not prefetch.active or metadata.num_prefills):
                prefetch = None
            if prefetch is not None and ops.follower is not None and not (self._defer_refill or self._qkv_done):
                prefetch.wait(ops.follower)
            lengths = None
            if self.enable_sparse_sfa_c8:
                query_lengths, key_length = cache.runtime.cache_ops.attention_lengths
                lengths = query_lengths[num_decode : num_decode + 1], key_length
            outputs.append(
                self._attention_physical(
                    ql_nope[:num_decode],
                    q_pe[:num_decode] if q_pe is not None else None,
                    self.index_group.physical_kv_cache(self.index_group_index),
                    physical,
                    indices_are_mapped=cache.runtime.cache_ops.attention_capacity > 0,
                    lengths=lengths,
                    prefetch=prefetch,
                )
            )
        if metadata.num_prefills:
            query = ql_nope[num_decode:]
            query_rope = q_pe[num_decode:] if q_pe is not None else None
            selected = logical[num_decode:]
            prefill_args = (query, query_rope, selected, metadata, actual_seq_lengths_query, actual_seq_lengths_key)
            prefill_output = self._try_c8_resident_prefill(*prefill_args)
            if prefill_output is None:
                host = cache.runtime.host_cache
                host = host.view(-1, metadata.prefill.host_staging_plan.block_size, host.shape[-1])
                staged, staged_table, req_ids = self.index_group.stage_prefill_rows(
                    self.index_group_index, host, metadata
                )
                if (
                    (self.enable_sparse_sfa_c8 or self.qk_rope_head_dim)
                    and staged.shape[1] % PA_BLOCK_ALIGNMENT == 0
                    and self._can_use_paged_prefill(*prefill_args)
                ):
                    if self.enable_sparse_sfa_c8:
                        staged_kv: tuple[torch.Tensor, ...] = (staged.unsqueeze(2),)
                    else:
                        latent, rope = staged.unsqueeze(2).split((self.kv_lora_rank, self.qk_rope_head_dim), dim=-1)
                        staged_kv = (latent.contiguous(), rope.contiguous())
                    prefill_output = self._run_paged_prefill(*prefill_args, staged_kv, staged_table)
                else:
                    nonnegative = selected.clamp_min(0)
                    block_ids = nonnegative.to(torch.int64) // metadata.block_size
                    request_tables = staged_table[req_ids.to(torch.int64)]
                    physical = torch.gather(request_tables, 1, block_ids) * metadata.block_size
                    physical = physical + nonnegative % metadata.block_size
                    physical = physical.masked_fill(selected < 0, -1).to(torch.int32)
                    prefill_output = self._attention_physical(query, query_rope, staged, physical)
            outputs.append(prefill_output)
        if not outputs:
            return torch.zeros_like(ql_nope)
        result = torch.cat(outputs, dim=0) if len(outputs) > 1 else outputs[0]
        if result.shape[0] < ql_nope.shape[0]:
            result = torch.cat((result, torch.zeros_like(ql_nope[result.shape[0] :])), dim=0)
        return result
