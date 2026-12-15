# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU boundary checks using the installed Core and Ascend implementations."""

import gc
import math
import mmap
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import Mock, call, patch
from weakref import ref

import pytest
import torch

from tests.ut.model_executor.warmup.helpers import make_mock_vllm_config, make_registry

pytest.importorskip("vllm.v1.hisparse.backend")
from vllm.v1 import kv_cache_spec_registry
from vllm.v1.attention.backend import MultipleOf
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.hisparse import runtime as hisparse_runtime
from vllm.v1.hisparse.binding import resolve_hisparse_specs
from vllm.v1.hisparse.layout import get_hisparse_kv_cache_config, get_hisparse_kv_cache_groups
from vllm.v1.kv_cache_interface import (
    HiSparseHotSpec,
    HiSparseResidentSpec,
    KVCacheSpec,
    KVCacheTensor,
    MLAAttentionSpec,
    SparseCacheRole,
    UniformTypeKVCacheSpecs,
    create_kv_cache_views,
)
from vllm.v1.kv_cache_layout import KVCacheLayout

from vllm_ascend.attention import sfa_hisparse
from vllm_ascend.attention.indexer import AscendHiSparseIndexerBackend
from vllm_ascend.attention.sfa_hisparse import (
    AscendHiSparseImpl,
    AscendHiSparseMetadataBuilder,
    finish_hisparse_kv_update,
)
from vllm_ascend.attention.sfa_v1 import AscendSFAMetadataBuilder
from vllm_ascend.core.kv_cache_interface import AscendSFAIndexerCacheSpec, register_ascend_kv_cache_specs
from vllm_ascend.hisparse import cache_ops as hisparse_ops
from vllm_ascend.hisparse import host_pool
from vllm_ascend.hisparse.backend import AscendHiSparseBackend  # noqa: E402
from vllm_ascend.hisparse.binding import (
    _bind_indexer_views,
    align_hisparse_indexer_specs,
)
from vllm_ascend.hisparse.c8 import (
    C8_ROW_BYTES,
    c8_storage_view,
    compact_c8_indices,
    map_c8_physical_indices,
    pack_c8_components,
)
from vllm_ascend.ops.triton import sfa_indexer_store


@pytest.fixture(params=[False, True], ids=["standalone", "profiled"])
def prepare_workspaces(request):
    from vllm.v1.worker.workspace import init_workspace_manager, reset_workspace_manager

    from vllm_ascend.hisparse.backend import prepare_hisparse_workspaces

    reset_workspace_manager()
    try:
        if request.param:
            init_workspace_manager(torch.device("cpu"))

        @torch.inference_mode()
        def prepare(runtimes):
            layers = {str(i): NS(hisparse_cache=NS(runtime=runtime)) for i, runtime in enumerate(runtimes)}
            layers.update(ordinary_layer=NS(), unbound_layer=NS(hisparse_cache=None))
            prepare_hisparse_workspaces(layers)

        yield prepare if request.param else None
    finally:
        reset_workspace_manager()


@pytest.mark.parametrize("cache_dtype", [torch.int8, torch.float8_e4m3fn])
@pytest.mark.parametrize("mxfp8", [False, True])
def test_c8_prolog_requires_matching_fp8_weight_scheme(mxfp8, cache_dtype):
    from vllm_ascend.attention.utils import PreprocessType
    from vllm_ascend.quantization.methods import AscendW8A8DynamicLinearMethod, AscendW8A8MXFP8DynamicLinearMethod

    method = AscendW8A8MXFP8DynamicLinearMethod if mxfp8 else AscendW8A8DynamicLinearMethod
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.enable_sparse_sfa_c8 = True
    impl.pcp_enabled = True
    impl.c8_cache_dtype = cache_dtype
    impl.fused_qkv_a_proj = NS(quant_method=NS(quant_method=method.__new__(method)))
    impl.is_kv_consumer, impl.has_indexer = False, False
    impl.dcp_group = None
    impl.qk_rope_head_dim = 64
    impl.q_a_layernorm = impl.kv_a_layernorm = NS()
    impl.q_proj = NS(_chunk_size=0)
    impl.enable_sparse_sfa_turboquant = False
    expected = PreprocessType.PROLOG_V3 if mxfp8 == (cache_dtype == torch.float8_e4m3fn) else None
    assert impl._fused_preprocess_type() is expected


@pytest.mark.parametrize("hisparse", [False, True], ids=["sfa", "hisparse"])
def test_indexer_backend_choice_survives_model_construction_context(hisparse, monkeypatch):
    from vllm.config import CacheConfig, VllmConfig, get_layers_from_vllm_config, set_current_vllm_config
    from vllm.config.attention import HiSparseConfig
    from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
    from vllm.model_executor.models.deepseek_v2 import DeepseekV32IndexerCache

    from vllm_ascend.attention import indexer as indexer_module
    from vllm_ascend.attention.indexer import (
        AscendHiSparseIndexerMetadataBuilder,
        AscendSFAIndexerBackend,
        AscendSFAIndexerMetadataBuilder,
    )
    from vllm_ascend.ops.mla import IndexerWrapper
    from vllm_ascend.patch.worker import patch_attn_utils  # noqa: F401

    config = VllmConfig(cache_config=CacheConfig(block_size=128))
    config.attention_config.hisparse_config = HiSparseConfig() if hisparse else None
    hf_config = NS(model_type="deepseek_v32", index_topk=2048)
    config.model_config = NS(dtype=torch.bfloat16, hf_config=hf_config, hf_text_config=hf_config)
    monkeypatch.setattr(
        indexer_module,
        "get_ascend_config",
        lambda: NS(is_sparse_li_c4_layer=lambda _: False, is_sparse_li_c8_layer=lambda _: False),
    )
    expected = AscendHiSparseIndexerBackend if hisparse else AscendSFAIndexerBackend
    expected_builder = AscendHiSparseIndexerMetadataBuilder if hisparse else AscendSFAIndexerMetadataBuilder
    prefix = "model.layers.0.self_attn.indexer.k_cache"
    head_dim = 128
    with set_current_vllm_config(config):
        cache = DeepseekV32IndexerCache(head_dim + 4, torch.uint8, prefix, config.cache_config)
        indexer = NS(
            n_head=64,
            head_dim=head_dim,
            topk_tokens=hf_config.index_topk,
            q_lora_rank=1536,
            wq_b=None,
            wk_weights_proj=None,
            k_norm=None,
            softmax_scale=head_dim**-0.5,
            k_cache=cache,
        )
        wrapper = IndexerWrapper(indexer, qk_rope_head_dim=64)
        assert type(wrapper.impl) is expected

    # Worker metadata discovery uses the registered owner after construction.
    owner = get_layers_from_vllm_config(config, AttentionLayerBase, [prefix])[prefix]
    assert owner is wrapper.k_cache
    assert owner.get_attn_backend() is expected
    assert owner.get_attn_backend().get_builder_cls() is expected_builder
    # Another model's configuration must not change this owner's backend.
    other = VllmConfig()
    other.attention_config.hisparse_config = None if hisparse else HiSparseConfig()
    with set_current_vllm_config(other):
        assert owner.get_attn_backend() is expected


def test_failed_unregister_retains_host_owner_for_safe_retry(monkeypatch):
    tensor = torch.empty(64, dtype=torch.uint8)
    events = []

    class Registration:
        def __init__(self, allocation):
            self.tensor = allocation

        def close(self):
            events.append("close")
            if len(events) == 1:
                raise RuntimeError("driver did not retire registration")

    monkeypatch.setattr(host_pool, "MappedHostTensor", Registration)
    backend = AscendHiSparseBackend()
    backend.pin_tensor(tensor)
    registration = tensor._hisparse_registration
    assert registration.tensor is tensor
    with pytest.raises(RuntimeError, match="driver did not retire"):
        backend.unpin_tensor(tensor)
    assert tensor._hisparse_registration is registration
    backend.unpin_tensor(tensor)
    assert not hasattr(tensor, "_hisparse_registration")
    assert events == ["close", "close"]


@pytest.fixture
def shared_offload_sdk(monkeypatch):
    import sys

    from vllm.v1.hisparse import runtime

    configs, messages, allocations, dva_queries = [], [], [], []
    group = NS(rank_in_group=0, world_size=2, barrier=lambda: None, cpu_all_reduce_=lambda tensor: tensor)

    def broadcast(value, src):
        if group.rank_in_group == 0:
            messages.append(value)
            return value
        return messages.pop(0)

    def allocate(shape, **kwargs):
        allocations.append(shape[0])
        owner = torch.empty(shape[0] + 4096, dtype=kwargs["dtype"])
        offset = -owner.data_ptr() % 4096
        return owner[offset : offset + shape[0]]

    def get_dva(ptr):
        dva_queries.append(group.rank_in_group)
        if group.rank_in_group != 0:
            raise RuntimeError("host pointer outside local contribution")
        return ptr

    def initialize(config):
        configs.append(config)
        return 0

    group.broadcast_object = broadcast
    sdk = NS(
        OffloadConfig=NS,
        Scene=NS(SHARED="shared"),
        initialize=initialize,
        empty=allocate,
        get_dva=get_dva,
    )
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", NS(offload=sdk))
    monkeypatch.setattr(runtime, "check_hisparse_host_memory", lambda size: None)
    monkeypatch.setattr(torch, "npu", NS(current_device=lambda: group.rank_in_group), raising=False)
    monkeypatch.setattr(host_pool, "_shared_owners", [])
    return sdk, group, configs, allocations, dva_queries


def test_single_rank_memfabric_offload_uses_shared_scene(shared_offload_sdk):
    _, _, configs, allocations, dva_queries = shared_offload_sdk
    region = host_pool.MemFabricSharedHostRegion([4096])

    assert allocations == [1024**3]
    (config,) = configs
    assert config.scene == "shared"
    assert (config.world_size, config.rank_id) == (1, 0)
    assert config.alloc_size == config.reserve_size == allocations[0]
    assert dva_queries == [0]
    assert region.base_tensor.data_ptr() % 4096 == 0
    assert region.base_tensor._hisparse_registration.cpu_accessible


def test_shared_offload_contributes_once_and_exposes_real_zero_copy_views(shared_offload_sdk, monkeypatch):
    _, group, configs, allocations, dva_queries = shared_offload_sdk
    leader = host_pool.MemFabricSharedHostRegion([32, 64], group=group)
    group.rank_in_group = 1
    follower = host_pool.MemFabricSharedHostRegion([32, 64], group=group)
    assert allocations == [1024**3]
    assert [config.alloc_size for config in configs] == [1024**3, 0]
    assert all(not getattr(config, "flags", 0) for config in configs)
    assert all(config.scene == "shared" for config in configs)
    assert [config.rank_id for config in configs] == [0, 1]
    assert all(config.world_size == 2 for config in configs)
    assert configs[0].store_url == configs[1].store_url
    assert leader.base_tensor.data_ptr() == follower.base_tensor.data_ptr()
    assert dva_queries == [0]
    first = leader.base_tensor[:32]
    second = leader.base_tensor[32:96]
    assert follower.base_tensor[32:96].data_ptr() == second.data_ptr()
    assert leader.base_tensor._hisparse_registration.cpu_accessible
    assert not follower.base_tensor._hisparse_registration.cpu_accessible
    assert second.data_ptr() == first.data_ptr() + 32
    events = Mock()
    monkeypatch.setattr(torch.npu, "synchronize", events.sync, raising=False)
    binding = NS(storage=NS(worker=NS(drain=events.drain)))
    leader.base_tensor._hisparse_registration.add_prefetch_binding(binding)
    with pytest.raises(RuntimeError, match="CPU-accessible"):
        follower.base_tensor._hisparse_registration.add_prefetch_binding(binding)
    leader.cleanup()
    leader.cleanup()
    follower.cleanup()
    assert events.mock_calls == [call.sync(leader.base_tensor._hisparse_registration.device), call.drain()]


def test_shared_offload_resolves_distinct_device_mapping_per_rank(shared_offload_sdk):
    sdk, group, _, allocations, _ = shared_offload_sdk
    sdk.get_dva = lambda ptr: ptr + (group.rank_in_group + 1) * 4096
    leader = host_pool.MemFabricSharedHostRegion([32], group=group)
    group.rank_in_group = 1
    follower = host_pool.MemFabricSharedHostRegion([32], group=group)
    assert allocations == [1024**3]
    for region, offset in [(leader, 4096), (follower, 8192)]:
        mapping = region.base_tensor._hisparse_registration
        assert mapping.device_ptr == mapping.host_address + offset
        assert mapping.address_of(region.base_tensor[:32]) == mapping.device_ptr


@pytest.mark.parametrize("raises", [False, True], ids=["nonzero-status", "exception"])
def test_shared_offload_follower_init_failure_stops_all_ranks(shared_offload_sdk, monkeypatch, raises):
    sdk, _, _, _, _ = shared_offload_sdk
    bound = []
    barriers = []
    rank = threading.local()
    sync = threading.Barrier(2)

    class Group:
        world_size = 2
        flags = [0, 0]

        @property
        def rank_in_group(self):
            return rank.value

        def broadcast_object(self, value, src):
            if rank.value == src:
                self.message = value
            sync.wait(timeout=5)
            result = self.message
            sync.wait(timeout=5)
            return result

        def cpu_all_reduce_(self, failure):
            self.flags[rank.value] = failure.item()
            sync.wait(timeout=5)
            failure.fill_(sum(self.flags))
            sync.wait(timeout=5)

        def barrier(self):
            barriers.append(rank.value)

    group = Group()
    monkeypatch.setattr(torch.npu, "current_device", lambda: rank.value)

    def initialize(config):
        if config.rank_id == 1 and raises:
            raise RuntimeError("follower SDK failure")
        return int(config.rank_id == 1)

    sdk.initialize = initialize
    monkeypatch.setattr(host_pool.MemFabricSharedHostRegion, "_bind_host_pool", lambda *args, **kwargs: bound.append(1))

    def initialize_rank(rank_id):
        rank.value = rank_id
        try:
            host_pool.MemFabricSharedHostRegion([32], group=group)
        except RuntimeError as exc:
            return str(exc)
        return None

    with ThreadPoolExecutor(max_workers=2) as executor:
        errors = list(executor.map(initialize_rank, (0, 1)))
    assert all(error and "initialization failed" in error for error in errors)
    assert bound == barriers == []


def test_shared_offload_checks_rounded_capacity_before_initialization(monkeypatch, shared_offload_sdk):
    from vllm.v1.hisparse import runtime

    _, group, configs, allocations, _ = shared_offload_sdk
    checked = []

    def reject(size):
        checked.append(size)
        raise ValueError("insufficient host memory")

    monkeypatch.setattr(runtime, "check_hisparse_host_memory", reject)
    for rank in (0, 1):
        group.rank_in_group = rank
        with pytest.raises(RuntimeError, match="insufficient host memory"):
            host_pool.MemFabricSharedHostRegion([32], group=group)

    assert checked == [1024**3]
    assert configs == allocations == []


def test_shared_offload_allocation_error_reaches_followers(shared_offload_sdk):
    sdk, group, _, _, _ = shared_offload_sdk

    def fail(*args, **kwargs):
        raise RuntimeError("allocation failed")

    sdk.empty = fail
    with pytest.raises(RuntimeError, match="allocation failed"):
        host_pool.MemFabricSharedHostRegion([32], group=group)
    group.rank_in_group = 1
    with pytest.raises(RuntimeError, match="allocation failed"):
        host_pool.MemFabricSharedHostRegion([32], group=group)


def test_shared_offload_mapping_error_reaches_followers(shared_offload_sdk):
    sdk, group, _, _, _ = shared_offload_sdk

    def fail(ptr):
        raise RuntimeError("device mapping unavailable")

    sdk.get_dva = fail
    with pytest.raises(RuntimeError, match="device mapping unavailable"):
        host_pool.MemFabricSharedHostRegion([32], group=group)
    group.rank_in_group = 1
    with pytest.raises(RuntimeError, match="device mapping unavailable"):
        host_pool.MemFabricSharedHostRegion([32], group=group)


def test_private_host_allocator_keeps_other_backends_on_core_path(monkeypatch):
    from vllm.v1.hisparse import backend as core_backend
    from vllm.v1.hisparse import runtime

    from vllm_ascend.hisparse.host_pool import install

    class OtherBackend(core_backend.HiSparseBackend):
        def pin_tensor(self, tensor):
            tensor._test_registration = self

    backend = OtherBackend()
    monkeypatch.setattr(runtime, "get_hisparse_backend", lambda: backend)
    monkeypatch.setattr(core_backend, "get_hisparse_backend", lambda: backend)
    # Restore the process-wide binding when this test exits.
    monkeypatch.setattr(runtime.HiSparseHostPool, "allocate", runtime.HiSparseHostPool.allocate)
    monkeypatch.setattr(runtime, "allocate_pinned_host_pool", runtime.allocate_pinned_host_pool)
    monkeypatch.setattr(runtime, "allocate_hisparse_host_pools", runtime.allocate_hisparse_host_pools)
    install()
    installed = runtime.HiSparseHostPool.allocate
    install()
    assert runtime.HiSparseHostPool.allocate is installed
    pool = runtime.HiSparseHostPool(None, NS(hisparse_shared_host_pool=False))
    payload = pool.allocate(1001)
    registered = pool.registered
    assert registered._test_registration is backend
    assert payload.numel() == 1001 and registered.data_ptr() % 4096 == 0
    payload.fill_(17)
    torch.testing.assert_close(registered[:1001], payload)


@pytest.mark.parametrize(
    "connector, transfer_backend, active_config, nested, ordered, expected",
    [
        ("HiSparseConnector", "memfabric", True, False, False, True),
        ("HiSparseConnector", "memfabric", False, False, False, True),
        ("HiSparseConnector", "memfabric", False, True, False, True),
        ("HiSparseConnector", None, False, False, False, False),
        ("HiSparseConnector", None, False, False, True, True),
        ("MooncakeConnectorV2", "memfabric", False, True, False, False),
        ("MooncakeConnectorV2", "memfabric", False, False, False, False),
    ],
)
def test_private_host_allocator_selects_explicit_memfabric(
    monkeypatch, connector, transfer_backend, active_config, nested, ordered, expected
):
    from vllm import config
    from vllm.v1.hisparse import backend as core_backend
    from vllm.v1.hisparse import runtime

    from vllm_ascend import ascend_config

    transfer = NS(
        kv_connector=connector,
        kv_connector_extra_config={"transfer_backend": transfer_backend},
    )
    if nested:
        transfer = NS(kv_connector="MultiConnector", kv_connector_extra_config={"connectors": [vars(transfer)]})
    vllm_config = NS(kv_transfer_config=transfer)
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: vllm_config if active_config else None)
    monkeypatch.setattr(ascend_config, "_INIT_VLLM_CONFIG", None if active_config else vllm_config)
    monkeypatch.setattr(ascend_config, "_ASCEND_CONFIG", NS(hisparse_ordered_plan=ordered))
    monkeypatch.setattr(core_backend, "get_hisparse_backend", AscendHiSparseBackend)
    monkeypatch.setattr(runtime, "allocate_pinned_host_pool", runtime.allocate_pinned_host_pool)
    allocation = torch.empty(32, dtype=torch.int8)
    registration = NS(tensor=allocation)
    allocation._hisparse_registration = registration

    def allocate_mapped_host(shape, dtype, *, memfabric=False):
        assert (shape, dtype) == ((17,), torch.int8)
        assert memfabric is expected
        return allocation

    monkeypatch.setattr(host_pool, "allocate_mapped_host", allocate_mapped_host)
    host_pool.install()
    payload, registered = runtime.allocate_pinned_host_pool(17)
    payload.fill_(7)
    assert registered.numel() == 32
    assert registered._hisparse_registration is registration
    torch.testing.assert_close(registered[:17], torch.full((17,), 7, dtype=torch.int8))


@pytest.mark.parametrize("device_address", [0, 4096])
@pytest.mark.parametrize("legacy", [False, True])
def test_memfabric_host_pool_releases_arena(monkeypatch, device_address, legacy):
    from vllm.utils import network_utils

    initialized = []
    released = []
    backing = torch.empty(2 * mmap.PAGESIZE, dtype=torch.uint8)
    offset = -backing.data_ptr() % mmap.PAGESIZE

    def initialize(config):
        initialized.append(config)
        return 0

    arena = NS(
        initialize=initialize,
        empty=lambda size, **kwargs: backing[offset : offset + size[0]],
        get_dva=lambda addr: device_address,
        uninitialize=lambda: released.append(True),
    )
    offload = NS(OffloadConfig=NS, Scene=NS(LOCAL=0, SHARED=1))
    if legacy:
        vars(offload).update(vars(arena))
    else:
        offload.Offload = lambda: arena
    monkeypatch.setitem(sys.modules, "memfabric_hybrid", NS(offload=offload))
    monkeypatch.setattr(torch, "npu", NS(current_device=lambda: 0), raising=False)
    monkeypatch.setattr(network_utils, "get_open_port", lambda: 12345)

    if not device_address:
        with pytest.raises(RuntimeError, match="device address"):
            host_pool.allocate_mapped_host((128,), torch.uint8, memfabric=True)
    else:
        tensor = host_pool.allocate_mapped_host((128,), torch.uint8, memfabric=True)
        mapping = tensor._hisparse_registration
        assert mapping.is_memfabric
        assert mapping.cpu_accessible
        assert mapping.address_of(tensor[16:]) == device_address + 16
        if legacy:
            with pytest.raises(RuntimeError, match="one HiSparse Host pool"):
                host_pool.allocate_mapped_host((128,), torch.uint8, memfabric=True)
        mapping.close()
        mapping.close()
        assert mapping.closed

    (config,) = initialized
    assert config.scene == offload.Scene.SHARED
    assert config.world_size == 1 and config.rank_id == 0
    assert config.store_url == "tcp://127.0.0.1:12345"
    assert released == [True]
    assert not host_pool._LEGACY_MEMFABRIC_POOL.locked()


def test_mapped_addresses_retain_offsets_and_reject_expired_or_external_views():
    backing = torch.arange(128, dtype=torch.uint8)
    mapping = host_pool.MappedHostTensor.__new__(host_pool.MappedHostTensor)
    mapping.tensor = backing
    mapping.host_address = backing.data_ptr()
    mapping.nbytes = backing.numel()
    mapping.device_ptr = 4096
    mapping.closed = False
    assert mapping.address_of(backing[17:43]) == 4113
    with pytest.raises(ValueError, match="outside"):
        mapping.address_of(torch.empty(256, dtype=torch.uint8))
    with pytest.raises(ValueError, match="contiguous"):
        mapping.address_of(backing[::2])
    mapping.closed = True
    with pytest.raises(ValueError, match="live mapped"):
        mapping.address_of(backing)


@pytest.mark.parametrize("max_rows,hot_rows,union_rows", [(1, 16, 8), (9, 48, 24), (37, 128, 72)])
def test_resolver_scratch_follows_group_geometry_and_is_not_shared_across_groups(
    monkeypatch, max_rows, hot_rows, union_rows, prepare_workspaces
):
    # Loading a device extension is the only mocked boundary; the group-owned
    # tensors below are real CPU storage, not a replacement resolver algorithm.
    native = NS(hisparse_resolver_validate_scratch=lambda hot, union: None)
    monkeypatch.setattr(hisparse_ops, "_load_resolver", lambda: native)
    backend = AscendHiSparseBackend()

    def group():
        owner = NS(
            copy_stream=NS(device=torch.device("cpu")),
            shared_topk=NS(device_topk_rows=torch.empty((max_rows, union_rows), dtype=torch.int32)),
        )
        leader = NS(
            index_group=owner,
            max_swap_rows=max_rows,
            region_stride=hot_rows,
            max_union_rows=union_rows,
            device=torch.device("cpu"),
            kv_dtype=torch.bfloat16,
            registered_host_pool=NS(_hisparse_registration=object()),
        )
        owner.leader = leader
        if prepare_workspaces is not None:
            prepare_workspaces([leader, leader])
            pending = leader._ascend_profiled_cache_ops
            prepare_workspaces([leader])
            assert leader._ascend_profiled_cache_ops is pending
        leader.cache_ops = backend.create_cache_ops(leader)
        if prepare_workspaces is not None:
            assert leader.cache_ops.workspace is pending[0]
        assert not hasattr(leader, "_ascend_profiled_cache_ops")
        follower = NS(**vars(leader))
        return leader, backend.create_cache_ops(follower)

    first, follower = group()
    second, _ = group()
    assert follower.workspace is first.cache_ops.workspace
    assert follower.host_mapping is first.registered_host_pool._hisparse_registration
    assert second.cache_ops.workspace is not first.cache_ops.workspace
    first_workspace, second_workspace = first.cache_ops.workspace, second.cache_ops.workspace
    assert first_workspace.first_refs.shape == (max_rows * union_rows,)
    assert first_workspace.errors.shape == (max_rows, 8)
    assert first_workspace.max_union_rows == union_rows
    assert not torch.is_inference(first_workspace.first_refs)
    assert not torch.is_inference(first_workspace.errors)
    first_workspace.errors.fill_(17)
    first_workspace.first_refs.fill_(13)
    second_workspace.first_refs.zero_()
    assert torch.all(follower.workspace.first_refs == 13)
    assert torch.count_nonzero(second_workspace.first_refs) == 0


@pytest.mark.parametrize("topk", [0, 17])
def test_resolver_scratch_rejects_topk_outside_hot_capacity(topk):
    with pytest.raises(ValueError, match="TopK capacity"):
        hisparse_ops.ResolverWorkspace(4, 16, 8, torch.device("cpu"), max_topk=topk)


def test_missing_native_resolver_raises_instead_of_falling_back(monkeypatch):
    monkeypatch.setattr(hisparse_ops.torch.ops, "_C_ascend", NS())
    with pytest.raises(RuntimeError, match="requires its compiled AscendC resolver"):
        hisparse_ops._load_resolver()


@pytest.fixture
def indexer_spec():
    return AscendSFAIndexerCacheSpec(
        block_size=4, num_kv_heads=1, head_size=4, dtype=torch.float32, block_stride_alignment=3
    )


@pytest.mark.parametrize("role", [SparseCacheRole.SPARSE, SparseCacheRole.INDEXER])
def test_indexer_spec_merge_retains_core_cache_role(indexer_spec, role):
    spec = replace(indexer_spec, cache_role=role)
    merged = AscendSFAIndexerCacheSpec.merge([spec, spec])
    assert merged.cache_role is role
    assert merged.block_stride_alignment == spec.block_stride_alignment


@pytest.mark.parametrize("blocks,stride", [(1, 1), (3, 2), (5, 3)])
def test_expanded_indexer_alias_preserves_shared_slab_offsets(indexer_spec, blocks, stride):
    spec = indexer_spec
    page = 16
    backing = torch.arange(blocks * stride * page + page, dtype=torch.float32)
    original = backing.as_strided((blocks, 1, 4, 4), (stride * page, page, 4, 1), storage_offset=page)
    layer = NS()
    caches = {"indexer": original}
    _bind_indexer_views(caches, {"indexer": spec}, {"indexer": layer})
    view = caches["indexer"][0]
    assert view.data_ptr() == original.data_ptr()
    assert view.storage_offset() == original.storage_offset()
    assert view.untyped_storage().data_ptr() == backing.data_ptr()
    assert layer.hisparse_block_stride == stride
    for block in range(blocks):
        torch.testing.assert_close(view[block * stride, :, 0], original[block, 0])
    view[(blocks - 1) * stride, 1, 0, 2] = -73
    assert original[-1, 0, 1, 2] == -73


@pytest.mark.parametrize("c8", [False, True])
def test_indexer_page_alignment_preserves_input_specs(indexer_spec, c8):
    source = MLAAttentionSpec(block_size=4, num_kv_heads=1, head_size=4, dtype=torch.float32)
    specs = {"source": source, "indexer": indexer_spec}
    packed_row_bytes = None
    if c8:
        indexer_spec = replace(
            indexer_spec,
            block_size=128,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            scale_dim=1,
            scale_dtype=torch.float32,
            cache_sparse_li_c8=True,
        )
        packed_row_bytes = 656
        specs.update(
            indexer=indexer_spec,
            resident=HiSparseResidentSpec(block_size=128, page_size=128 * 656, block_stride_alignment=128),
            hot=HiSparseHotSpec(block_size=128, page_size=128 * 656, blocks_per_request=1, block_stride_alignment=128),
        )
    result = align_hisparse_indexer_specs(specs, packed_row_bytes=packed_row_bytes)
    assert result["source"] is source
    assert specs["indexer"] is indexer_spec and indexer_spec.block_stride_alignment == 3
    if c8:
        alignment = math.lcm(*(spec.get_block_stride_alignment() for name, spec in result.items() if name != "source"))
        assert alignment % 656 == 0 and alignment % 128 == 0
        assert result["indexer"].page_size_padded == 128 * (128 + 4)
        assert indexer_spec.page_size_padded is None
        for name in ("resident", "hot"):
            assert specs[name].block_stride_alignment == 128
            assert packed_row_bytes is not None
            # Core #64562 includes whole-page Hot alignment in the accessor.
            assert result[name].get_block_stride_alignment() == math.lcm(
                specs[name].get_block_stride_alignment(), packed_row_bytes
            )
    else:
        assert result["indexer"].get_block_stride_alignment() == math.lcm(3, indexer_spec.page_size_bytes)


def test_c8_subpage_alignment_rules(indexer_spec):
    c8_indexer = replace(
        indexer_spec,
        block_size=128,
        head_size=128,
        dtype=torch.float8_e4m3fn,
        scale_dim=1,
        scale_dtype=torch.float32,
        cache_sparse_li_c8=True,
        block_stride_alignment=None,
    )
    base_mla = MLAAttentionSpec(
        block_size=128,
        num_kv_heads=1,
        head_size=C8_ROW_BYTES,
        dtype=torch.float8_e4m3fn,
        cache_role=SparseCacheRole.SPARSE,
    )
    specs: dict[str, KVCacheSpec] = {
        "c8_indexer": c8_indexer,
        "non_sparse": replace(base_mla, cache_role=SparseCacheRole.INDEXER),
        "sparse_none": base_mla,
        "sparse_mul8": replace(base_mla, block_stride_alignment=MultipleOf(8)),
        "sparse_mul32": replace(base_mla, block_stride_alignment=MultipleOf(32)),
        "sparse_int": replace(base_mla, block_stride_alignment=256),
        "sparse_8": replace(base_mla, block_size=8),
        "sparse_24": replace(base_mla, block_size=24),
        "resident_128": HiSparseResidentSpec(block_size=128, page_size=128 * C8_ROW_BYTES),
        "resident_24": HiSparseResidentSpec(block_size=24, page_size=24 * C8_ROW_BYTES),
        "resident_8": HiSparseResidentSpec(block_size=8, page_size=8 * C8_ROW_BYTES),
        "hot_64": HiSparseHotSpec(block_size=64, page_size=64 * C8_ROW_BYTES, blocks_per_request=1),
        "hot_8": HiSparseHotSpec(block_size=8, page_size=8 * C8_ROW_BYTES, blocks_per_request=1),
    }
    result = align_hisparse_indexer_specs(specs, packed_row_bytes=C8_ROW_BYTES)
    assert result["c8_indexer"].get_block_stride_alignment() == 128
    assert result["c8_indexer"].page_size_padded == 128 * (128 + 4)
    assert result["non_sparse"] is specs["non_sparse"]
    assert base_mla.block_stride_alignment is None
    assert result["sparse_none"].block_stride_alignment == MultipleOf(16)
    assert result["sparse_mul8"].block_stride_alignment == MultipleOf(16)
    assert result["sparse_mul32"] is specs["sparse_mul32"]
    assert result["sparse_int"].get_block_stride_alignment() == math.lcm(256, 16 * C8_ROW_BYTES)
    assert result["sparse_8"] is specs["sparse_8"]
    assert result["sparse_24"] is specs["sparse_24"]
    for name in ("resident_128", "resident_24", "resident_8", "hot_64", "hot_8"):
        spec = specs[name]
        assert result[name].get_block_stride_alignment() == math.lcm(spec.get_block_stride_alignment(), C8_ROW_BYTES)
    assert align_hisparse_indexer_specs({"sparse": base_mla}, packed_row_bytes=None)["sparse"] is base_mla


@pytest.fixture
def registered_kv_cache_specs():
    """Register Core and Ascend KVCacheSpecs and restore global registries on exit."""
    spec_registry = dict(kv_cache_spec_registry._REGISTRY_KVCACHESPEC_LIST)
    role_managers = dict(kv_cache_spec_registry._REGISTRY_ROLE_MANAGERS)
    try:
        register_all_kvcache_specs(None)
        register_ascend_kv_cache_specs()
        yield
    finally:
        # In-place clear+update also covers code holding a direct reference to
        # the global registry dicts.
        kv_cache_spec_registry._REGISTRY_KVCACHESPEC_LIST.clear()
        kv_cache_spec_registry._REGISTRY_KVCACHESPEC_LIST.update(spec_registry)
        kv_cache_spec_registry._REGISTRY_ROLE_MANAGERS.clear()
        kv_cache_spec_registry._REGISTRY_ROLE_MANAGERS.update(role_managers)


def _plan_hisparse_c8_allocation(
    monkeypatch, *, block_size: int, num_layers: int, use_c8_indexer: bool, mixed_indexer: bool = False
):
    vllm_config = NS(
        attention_config=NS(hisparse_config=NS(device_buffer_size=None, eager_host_mirror=True)),
        cache_config=NS(
            kv_cache_layout=KVCacheLayout.BLHNC,
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
            num_gpu_blocks_override=None,
            prefix_cache_retention_interval=0,
        ),
        model_config=NS(
            max_model_len=block_size * 4,
            hf_config=NS(index_topk=2048),
            hf_text_config=NS(index_topk=2048),
        ),
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            world_size=1,
            distributed_executor_backend="mp",
            nnodes_within_dp=1,
        ),
        speculative_config=None,
    )
    monkeypatch.setattr(hisparse_runtime, "get_hisparse_backend", AscendHiSparseBackend)

    source_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=C8_ROW_BYTES,
        dtype=torch.float8_e4m3fn,
        cache_role=SparseCacheRole.SPARSE,
        is_index_group_leader=True,
    )
    if use_c8_indexer:
        indexer_spec: MLAAttentionSpec = AscendSFAIndexerCacheSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            scale_dim=1,
            scale_dtype=torch.float32,
            cache_sparse_li_c8=True,
            cache_role=SparseCacheRole.INDEXER,
        )
    else:
        indexer_spec = MLAAttentionSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.float8_e4m3fn,
            cache_role=SparseCacheRole.INDEXER,
        )
    raw_specs: dict[str, KVCacheSpec] = {}
    for idx in range(num_layers):
        raw_specs[f"layer_{idx}.attn"] = source_spec
        raw_specs[f"layer_{idx}.indexer"] = indexer_spec
    if mixed_indexer:
        raw_specs["layer_0.indexer"] = AscendSFAIndexerCacheSpec(
            block_size=block_size,
            num_kv_heads=1,
            head_size=128,
            dtype=torch.bfloat16,
            cache_role=SparseCacheRole.INDEXER,
        )
    backend = NS(get_supported_kernel_block_sizes=lambda _spec=None: [block_size])
    attn_layers = {name: NS(get_attn_backend=lambda: backend) for name in raw_specs}

    resolved = resolve_hisparse_specs(vllm_config, raw_specs, attn_layers)
    aligned = align_hisparse_indexer_specs(resolved, packed_row_bytes=C8_ROW_BYTES)
    groups = get_hisparse_kv_cache_groups(vllm_config, aligned)
    assert groups is not None
    kv_cache_config = get_hisparse_kv_cache_config(
        vllm_config,
        groups,
        available_memory=64 * 1024 * 1024,
        host_budget=64 * num_layers * block_size * C8_ROW_BYTES,
    )
    return aligned, groups, kv_cache_config


@pytest.mark.usefixtures("registered_kv_cache_specs")
def test_hisparse_mixed_indexer_page_layout(monkeypatch):
    _, groups, kv_cache_config = _plan_hisparse_c8_allocation(
        monkeypatch, block_size=128, num_layers=2, use_c8_indexer=True, mixed_indexer=True
    )
    specs = {}
    for group in groups:
        spec = group.kv_cache_spec
        for name in group.layer_names:
            specs[name] = spec.kv_cache_specs[name] if isinstance(spec, UniformTypeKVCacheSpecs) else spec
    bf16, fp8 = specs["layer_0.indexer"], specs["layer_1.indexer"]
    assert (bf16.dtype, bf16.page_size_bytes) == (torch.bfloat16, 128 * 256)
    assert (fp8.dtype, fp8.page_size_bytes) == (torch.float8_e4m3fn, 128 * 132)
    strides = {tensor.block_stride for tensor in kv_cache_config.kv_cache_tensors if not tensor.host_resident}
    (stride,) = strides
    assert stride >= bf16.page_size_bytes + fp8.page_size_bytes
    assert stride % bf16.page_size_bytes == stride % C8_ROW_BYTES == 0


@pytest.mark.usefixtures("registered_kv_cache_specs")
def test_c8_subpage_alignment_planner_allocation_chain(monkeypatch):
    for num_layers, expected_rows, expected_gcd in ((22, 576, 64), (21, 544, 32)):
        aligned, groups, kv_cache_config = _plan_hisparse_c8_allocation(
            monkeypatch, block_size=128, num_layers=num_layers, use_c8_indexer=True
        )
        assert aligned["layer_0.attn"].block_stride_alignment == MultipleOf(16)
        (source_group,) = [g for g in groups if g.host_resident]
        resident_groups = [g for g in groups if isinstance(g.kv_cache_spec, HiSparseResidentSpec)]
        hot_groups = [g for g in groups if isinstance(g.kv_cache_spec, HiSparseHotSpec)]
        assert resident_groups and all(g.kv_cache_spec.block_stride_alignment is None for g in resident_groups)
        assert hot_groups

        assert source_group.kv_cache_spec.page_size_bytes == num_layers * 128 * C8_ROW_BYTES
        assert all(
            spec.page_size_bytes == 128 * C8_ROW_BYTES for spec in source_group.kv_cache_spec.kv_cache_specs.values()
        )
        (host_tensor,) = [t for t in kv_cache_config.kv_cache_tensors if t.host_resident]
        assert host_tensor.block_stride == 128 * C8_ROW_BYTES

        device_tensors = [t for t in kv_cache_config.kv_cache_tensors if not t.host_resident]
        assert len(device_tensors) == 1 + len(resident_groups) + len(hot_groups)
        device_strides = {t.block_stride for t in device_tensors}
        assert len(device_strides) == 1
        stride_bytes = device_strides.pop()
        assert stride_bytes % C8_ROW_BYTES == 0
        stride_rows = stride_bytes // C8_ROW_BYTES

        hot_spec = hot_groups[0].kv_cache_spec
        if hot_spec.block_stride_alignment == MultipleOf(16):
            assert hot_spec.get_block_stride_alignment() == 16 * C8_ROW_BYTES
            assert stride_rows == expected_rows
            assert math.gcd(stride_rows, 128) == expected_gcd
        else:
            assert hot_spec.block_stride_alignment is None
            assert hot_spec.get_block_stride_alignment() == 128 * C8_ROW_BYTES
            assert stride_rows == 640
            assert stride_rows % 128 == 0
            assert math.gcd(stride_rows, 128) == 128

    aligned, groups, kv_cache_config = _plan_hisparse_c8_allocation(
        monkeypatch, block_size=24, num_layers=22, use_c8_indexer=False
    )
    assert aligned["layer_0.attn"].block_stride_alignment is None
    resident_groups = [g for g in groups if isinstance(g.kv_cache_spec, HiSparseResidentSpec)]
    hot_groups = [g for g in groups if isinstance(g.kv_cache_spec, HiSparseHotSpec)]
    assert resident_groups and all(g.kv_cache_spec.block_stride_alignment is None for g in resident_groups)
    hot_spec = hot_groups[0].kv_cache_spec
    assert hot_spec.block_stride_alignment is None

    device_strides = {t.block_stride for t in kv_cache_config.kv_cache_tensors if not t.host_resident}
    assert len(device_strides) == 1
    stride_bytes = device_strides.pop()
    assert stride_bytes % C8_ROW_BYTES == 0
    stride_rows = stride_bytes // C8_ROW_BYTES
    if hot_spec.get_block_stride_alignment() == C8_ROW_BYTES:
        assert stride_rows == 104
        assert stride_rows % 16 != 0
    else:
        assert hot_spec.get_block_stride_alignment() == 24 * C8_ROW_BYTES
        assert stride_rows == 120
        assert stride_rows % 24 == 0


@pytest.mark.parametrize("field", ["scale_dim", "cache_sparse_li_c8", "cache_sparse_li_c4"])
def test_unsupported_indexer_formats_are_rejected_before_pool_binding(indexer_spec, field):
    spec = replace(indexer_spec, **{field: 1})
    config = NS(kv_cache_groups=[NS(layer_names=["indexer"], kv_cache_spec=spec)])
    with pytest.raises(ValueError, match="C4|C8|scales"):
        AscendHiSparseBackend().validate_kv_cache_config(config)


def test_capture_metadata_prevents_warmup_host_mirrors(monkeypatch):
    capture_metadata = NS(hisparse_for_capture=False)
    monkeypatch.setattr(
        AscendSFAMetadataBuilder, "build_for_cudagraph_capture", lambda *args, **kwargs: capture_metadata
    )
    builder = AscendHiSparseMetadataBuilder.__new__(AscendHiSparseMetadataBuilder)
    builder.build_for_cudagraph_capture(NS())
    real_metadata = NS(hisparse_for_capture=False)
    submitted = []
    cache = NS(finish_kv_update=lambda: submitted.append(True))
    finish_hisparse_kv_update(cache, capture_metadata)
    assert submitted == []
    finish_hisparse_kv_update(cache, real_metadata)
    assert submitted == [True]


def test_metadata_builder_registers_representative_warmup(monkeypatch):
    config = make_mock_vllm_config()
    config.compilation_config.max_cudagraph_capture_size = 0
    registry = make_registry(config)
    # Isolate parent setup while exercising HiSparse's real constructor and registration.
    monkeypatch.setattr(
        AscendSFAMetadataBuilder, "__init__", lambda self, *args, **kwargs: setattr(self, "use_pcp", False)
    )
    with registry.activate():
        AscendHiSparseMetadataBuilder(NS(block_size=128), ["layer"], config, torch.device("cpu"))
    launcher = sfa_hisparse._TRITON_SCATTER_MIN_REPRESENTATIVES
    assert registry._registrations[launcher] == [((config,), {})]


@pytest.mark.parametrize("enabled", [False, True])
def test_metadata_builder_registers_refill_routes_for_fused_sfa(monkeypatch, enabled):
    from vllm_ascend.ops.triton import hisparse_refill_routes

    config = make_mock_vllm_config()
    config.compilation_config.max_cudagraph_capture_size = 0
    config.additional_config = {
        "hisparse_ordered_plan": True,
        "hisparse_cpu_prefetch": True,
        "hisparse_packed_sfa": True,
        "hisparse_fused_refill": enabled,
    }
    ascend = NS(**config.additional_config, hisparse_qkv_refill="off")
    monkeypatch.setattr(sfa_hisparse, "get_ascend_config", lambda: ascend)
    monkeypatch.setattr(
        AscendSFAMetadataBuilder, "__init__", lambda self, *args, **kwargs: setattr(self, "use_pcp", False)
    )
    registry = make_registry(config)
    with registry.activate():
        AscendHiSparseMetadataBuilder(NS(block_size=128), ["layer"], config, NS(type="npu"))
    for launcher in (hisparse_refill_routes._REFILL_INDEX, hisparse_refill_routes._REFILL_ROUTE):
        assert (launcher in registry._registrations) is enabled


@pytest.fixture
def prefill_mask_builder(monkeypatch):
    builder = AscendHiSparseMetadataBuilder.__new__(AscendHiSparseMetadataBuilder)
    builder.device = torch.device("cpu")
    builder._row_capacity = 16
    builder._request_row_buffers = {}
    monkeypatch.setattr(AscendSFAMetadataBuilder, "_build", lambda self, common, *args: common.metadata)
    monkeypatch.setattr(sfa_hisparse, "compute_token_to_req_indices", lambda query, buffer, actual, rows: buffer[:rows])
    monkeypatch.setattr(sfa_hisparse, "build_hisparse_prefill_staging_plan", lambda *args: NS())

    def build(boundaries, rows, num_decodes=0, draft_index=None):
        query = torch.tensor(boundaries, dtype=torch.int32)
        num_reqs = len(boundaries) - 1
        metadata = NS(
            num_input_tokens=rows,
            num_actual_tokens=boundaries[-1],
            query_start_loc=query,
            num_decodes=num_decodes,
            num_decode_tokens=num_decodes,
            num_prefills=num_reqs - num_decodes,
            seq_lens_cpu=torch.diff(query),
            seq_lens=torch.diff(query),
            block_table=torch.ones((num_reqs, 1), dtype=torch.int32),
            block_size=128,
            prefill_valid_token_mask=None,
        )
        common = NS(num_reqs=num_reqs, query_start_loc_cpu=query, metadata=metadata)
        return builder._build(common, draft_index=draft_index)

    return build


@pytest.mark.parametrize("boundaries,rows,num_decodes", [([0, 4], 4, 0), ([0, 1, 5], 8, 1)])
def test_prefill_mask_is_reused_without_mutating_layer_topk(
    prefill_mask_builder, monkeypatch, boundaries, rows, num_decodes
):
    metadata = prefill_mask_builder(boundaries, rows, num_decodes)
    mask = metadata.prefill_valid_token_mask
    expected_mask = (torch.arange(rows) < boundaries[-1])[:, None]
    torch.testing.assert_close(mask, expected_mask)
    assert mask.dtype == torch.bool

    observed = []
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.index_group_index = 0
    impl.index_group = NS(set_logical_topk_ready=lambda index: None, physical_kv_cache=lambda index: None)
    impl.enable_sparse_sfa_c8 = False
    impl.hisparse_cache = NS(
        source_block_table=metadata.block_table,
        swap_in=lambda *args, **kwargs: None,
        runtime=NS(cache_ops=NS(attention_capacity=0)),
    )

    def resident_prefill(query, query_rope, logical, *args):
        observed.append(logical.clone())
        return query

    impl._try_c8_resident_prefill = resident_prefill
    impl._attention_physical = lambda query, *args, **kwargs: query
    query = torch.zeros((rows, 1, 4))
    logical = torch.arange(rows * 4, dtype=torch.int32).reshape(rows, 4)
    logical[0, 0] = -1
    original = logical.clone()

    def unexpected_arange(*args, **kwargs):
        pytest.fail("Per-layer forward must reuse the metadata mask")

    monkeypatch.setattr(torch, "arange", unexpected_arange)
    for layer_topk in (logical, logical + 100):
        result = impl._execute_sparse_flash_attention_process(query, None, None, layer_topk, metadata, None, None)
        torch.testing.assert_close(result, query)
        expected = torch.where(expected_mask, layer_topk, -1)[num_decodes:]
        torch.testing.assert_close(observed[-1], expected)
        assert metadata.prefill_valid_token_mask is mask
    torch.testing.assert_close(logical, original)
    torch.testing.assert_close(mask, expected_mask)


def test_prefill_mask_refreshes_for_new_batches_and_draft_owners(prefill_mask_builder):
    first = prefill_mask_builder([0, 7], 8)
    second = prefill_mask_builder([0, 2], 8)
    draft = prefill_mask_builder([0, 1, 4], 8, num_decodes=1, draft_index=0)
    assert first.prefill_valid_token_mask.sum() == 7
    assert second.prefill_valid_token_mask.sum() == 2
    assert draft.prefill_valid_token_mask.sum() == 4
    assert first.prefill_valid_token_mask.data_ptr() != second.prefill_valid_token_mask.data_ptr()
    assert second.prefill_valid_token_mask.data_ptr() != draft.prefill_valid_token_mask.data_ptr()


def test_decode_metadata_does_not_allocate_prefill_mask(prefill_mask_builder):
    metadata = prefill_mask_builder([0, 1, 2], 8, num_decodes=2)
    assert metadata.prefill_valid_token_mask is None


@pytest.mark.parametrize("group_swap", [True, False])
def test_ordered_leader_passes_live_writer_slots_and_clears_them_for_mixed_batches(prefill_mask_builder, group_swap):
    calls = []
    active_at_swap = []
    events = Mock()

    def resolve(starts, args, stride, current_kv):
        calls.append((starts, stride, *current_kv))

    workspace = NS(ordered=NS(resolve=resolve))
    ops = hisparse_ops.HiSparseNPUOps(None, workspace, attention_block_stride=256)
    ops.prefetch = NS(active=False, wait=events.wait)

    def swap_in(*args, **kwargs):
        events.swap(ops.follower)
        if ops.follower is None:
            active_at_swap.append(ops.prefetch.active)
            if ops.ordered_inputs is not None:
                ops._resolve(workspace, {})

    def attention(query, *args, **kwargs):
        events.attention(ops.follower)
        return query

    slots = torch.tensor([510, 511, 256, 257], dtype=torch.int64)
    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.index_group_index = 0
    impl.index_group = NS(set_logical_topk_ready=lambda index: None, physical_kv_cache=lambda index: None)
    impl.enable_sparse_sfa_c8 = False
    impl._ordered_qli = True
    impl._attention_physical = attention
    impl._try_c8_resident_prefill = lambda query, *args: query
    impl.hisparse_cache = NS(
        slot_mapping=slots,
        mirror_slot_mapping=slots + 1024,
        source_block_table=torch.ones((2, 3), dtype=torch.int32),
        prefetch_decode_group=group_swap,
        runtime=NS(cache_ops=ops),
        swap_in=swap_in,
    )
    query = torch.zeros((4, 1, 4))
    logical = torch.full((4, 2048), -1, dtype=torch.int32)

    def run_group(metadata, *, active):
        events.reset_mock()
        expected = []
        for index, follower in enumerate((None, 0, 1, 2)):
            impl.index_group_index = index
            impl._ordered_qli = follower is None
            ops.follower = follower
            impl._execute_sparse_flash_attention_process(query, None, None, logical, metadata, None, None)
            expected.append(call.swap(follower))
            if active and follower is not None:
                expected.append(call.wait(follower))
            expected.append(call.attention(follower))
        assert events.mock_calls == expected

    target = prefill_mask_builder([0, 4], 4, num_decodes=1)
    target.num_decode_tokens = 4
    target.seq_lens.fill_(258)
    target.slot_mapping = slots + 2048
    run_group(target, active=group_swap)
    ((starts, stride, lengths, mapping),) = calls
    assert starts is target.query_start_loc and lengths is target.seq_lens
    assert stride == 256 and mapping is slots
    mixed = prefill_mask_builder([0, 1, 4], 4, num_decodes=1)
    run_group(mixed, active=False)
    assert ops.ordered_inputs is None and len(calls) == 1
    assert active_at_swap == [group_swap, False]


@pytest.mark.parametrize("mode", ["split", "projection"])
@pytest.mark.parametrize("case", ["supported", "measured", "single", "too_many", "hidden_width"])
def test_qkv_refill_waits_and_writes_hot_once_before_attention(monkeypatch, mode, case):
    from contextlib import nullcontext

    from vllm_ascend.hisparse import cpu_prefetch

    rows = {"single": 1, "too_many": 17}.get(case, 4)
    hidden = torch.empty((rows, 4096 if case == "hidden_width" else 6144), dtype=torch.bfloat16)
    qkv = torch.zeros((rows, 2624), dtype=hidden.dtype)
    hot = torch.empty((6, 128, 576), dtype=hidden.dtype)[1::4]
    ids = torch.zeros((rows, 2048), dtype=torch.int32)
    counts = torch.zeros(rows, dtype=torch.int32)
    counts[0] = 1
    packet = torch.empty(64 + 576 * 2, dtype=torch.uint8)
    events = Mock()
    current = NS(wait_event=lambda _: events.join())
    npu = NS(Event=Mock(), current_stream=lambda: current, stream=lambda _: nullcontext())
    monkeypatch.setattr(torch, "npu", npu, raising=False)
    storage = NS(staging=[packet], native_control=object(), publishing=False, stream=Mock())
    pf = cpu_prefetch.CpuPrefetch(storage)
    pf.active = True
    pf.single_row = rows == 1
    pf.jobs[rows] = [events]
    pf.pending = ids, ids, counts
    pf.layers[0] = (None, object(), hot)
    if case == "measured":
        pf.totals = [object()]

    impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
    impl.index_group_index, impl.index_group = 1, Mock()
    impl.pcp_enabled = impl.enable_sparse_sfa_c8 = False
    impl.q_lora_rank, impl.kv_lora_rank, impl.qk_rope_head_dim = 2048, 512, 64
    impl._qkv_refill = mode
    impl._workspace = impl._kv_workspace = Mock()
    proj = impl.fused_qkv_a_proj = Mock(return_value=(qkv,))
    proj._hisparse_qkv_weight, proj._hisparse_qkv_scale = object(), object()
    proj.quant_method.quant_method._quantize_input.return_value = hidden, torch.empty(rows, 96, 2, dtype=torch.uint8)
    ops = NS(prefetch=pf, follower=0, attention_capacity=0)
    impl.hisparse_cache = NS(runtime=NS(cache_ops=ops), source_block_table=ids, swap_in=Mock(return_value=ids))
    metadata = NS(
        num_prefills=0, num_decode_tokens=rows, req_id_per_token=counts, query_start_loc=counts, block_size=128
    )

    def write(path, payload, target, destination, lengths):
        assert target is hot and destination is ids and lengths is counts
        assert payload.data_ptr() == packet.data_ptr() + (0 if path == "separate" else 64)
        events.write(path)
        return qkv.split([2048, 576], dim=-1)

    def separate(staging, host, target, source, destination, lengths, *, totals):
        assert totals is (pf.totals[0] if case == "measured" else None)
        write("separate", staging, target, destination, lengths)

    def forward(*args):
        q, kv = impl._project_qkv_a(hidden)
        assert q.shape == (rows, 2048) and kv.shape == (rows, 576)
        return impl._execute_sparse_flash_attention_process(q, None, None, ids, metadata, None, None)

    def attention(q, *args, **kwargs):
        events.read()
        return q

    impl._attention_physical = attention
    monkeypatch.setattr(cpu_prefetch, "scatter_required", separate)
    monkeypatch.setattr(sfa_hisparse, "split_and_scatter", lambda qkv, *args: write("split", *args[:-1]))
    monkeypatch.setattr(
        torch.ops._C_ascend, "hisparse_qkv_scatter", lambda *args: write("projection", *args[4:]), raising=False
    )
    with patch.object(sfa_hisparse.AscendSFAImpl, "forward", side_effect=forward):
        impl.forward("layer", hidden, None, metadata)
    path = mode if case == "supported" else "separate"
    join = [call.join()] if path == "separate" and rows > 1 else []
    assert events.mock_calls == [call.wait_payload(), call.write(path), *join, call.read()]
    assert impl._qkv_job is None and not impl._qkv_done


class TestOrderedPrefetchDispatch(TestCase):
    def test_packed_sfa_reuses_ordered_ids_and_falls_back_before_dispatch(self):
        from contextlib import nullcontext

        impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
        impl.index_group_index = 3
        impl._packed_sfa = True
        impl.pcp_enabled = impl.enable_sparse_sfa_c8 = False
        impl.topk, impl.kv_lora_rank, impl.qk_rope_head_dim, impl.num_kv_heads = 2048, 512, 64, 1
        impl.scale = 1.0
        ids = torch.full((2, 2048), -1, dtype=torch.int32)
        ids[0, :5] = torch.tensor([130, -1, 127, 130, 3])
        ordered = torch.full_like(ids, -1)
        ordered[0, :4] = torch.tensor([130, 127, 130, 3])
        indices = torch.arange(2048, dtype=torch.int32).view(1, 1, -1)
        selection = sfa_hisparse.PrefetchSelection(
            ids, ordered, torch.tensor([4, 0], dtype=torch.int32), torch.where(ordered[:, None] >= 0, indices, -1)
        )
        cache = torch.empty((3, 128, 576), dtype=torch.bfloat16)[1:]
        query = torch.ones((2, 64, 512), dtype=torch.bfloat16)
        surface = (
            torch.empty((2, 2048, 1, 512), dtype=query.dtype),
            torch.empty((2, 2048, 1, 64), dtype=query.dtype),
            torch.arange(32, dtype=torch.int32).view(2, 16),
            indices,
            torch.arange(1, 3, dtype=torch.int32),
        )
        impl._workspace = lambda dtype: surface
        impl.index_group = NS(physical_kv_cache=lambda i: cache)
        storage = NS(native_control=object(), stream=Mock())
        pf = NS(active=True, storage=storage, staged=[True] * 3, attention_rows=None)
        impl.hisparse_cache = NS(runtime=NS(cache_ops=NS(prefetch=pf, follower=2)))
        metadata = NS(num_prefills=0, num_decode_tokens=2, num_actual_tokens=2)
        npu = NS(current_stream=Mock(), stream=lambda _: nullcontext())

        def consume(current_ids, current_cache):
            pf.attention_rows = selection
            impl._prefetch_attention(metadata, query.dtype)
            return impl._attention_physical(query, query[..., :64], current_cache, current_ids, prefetch=pf)

        owned_result = query.clone()
        with (
            patch.object(torch, "npu", npu, create=True),
            patch.object(hisparse_ops, "pack_attention_rows") as pack,
            patch.object(
                torch.ops._C_ascend, "npu_sparse_flash_attention", return_value=(owned_result, None), create=True
            ) as sfa,
        ):
            output = consume(ids, cache)
            pack.assert_not_called()
            storage.stream.wait_stream.assert_not_called()
            npu.current_stream.assert_not_called()
            self.assertIsNone(pf.attention_rows)
            self.assertIsNone(impl._pending_pack)
            kwargs = sfa.call_args.kwargs
            self.assertEqual(kwargs["layout_kv"], "PA_BSND_PACKED")
            self.assertIs(kwargs["key"], kwargs["value"])
            self.assertIs(kwargs["key"], kwargs["key_rope"])
            self.assertEqual(kwargs["key"].shape, (2, 128, 1, 576))
            self.assertEqual(kwargs["key"].data_ptr(), cache.data_ptr())
            self.assertEqual(kwargs["sparse_indices"].data_ptr(), ordered.data_ptr())
            self.assertEqual(kwargs["sparse_indices"][0, 0, :5].tolist(), [130, 127, 130, 3, -1])
            self.assertEqual(kwargs["actual_seq_lengths_kv"].tolist(), [4, 1])
            self.assertEqual(kwargs["actual_seq_lengths_query"].tolist(), [1, 2])
            self.assertIs(output, owned_result)
            self.assertTrue(torch.all(query == 1))
            self.assertTrue(torch.equal(output[0], query[0]))
            self.assertEqual(output[1].count_nonzero().item(), 0)
            for other_ids, other_cache in ((ids.clone(), cache), (ids, cache.clone())):
                pack.reset_mock()
                consume(other_ids, other_cache)
                pack.assert_called_once()
                self.assertEqual(sfa.call_args.kwargs["layout_kv"], "PA_BSND")
                self.assertEqual(sfa.call_args.kwargs["sparse_indices"][0, 0, :5].tolist(), [0, 1, 2, 3, -1])
            # An unsupported HMA stride must retain the original asynchronous pack.
            cache = torch.empty((4, 128, 576), dtype=torch.bfloat16)[::2]
            pack.reset_mock()
            consume(ids, cache)
            pack.assert_called_once()
            storage.stream.wait_stream.assert_called_once()
            self.assertEqual(sfa.call_args.kwargs["layout_kv"], "PA_BSND")
            # Capture/launch errors are fatal. A retry could reuse in-flight buffers.
            cache = cache.contiguous()
            pack.reset_mock()
            sfa.side_effect = RuntimeError("unsupported layout")
            with self.assertRaisesRegex(RuntimeError, "unsupported layout"):
                consume(ids, cache)
            pack.assert_not_called()
            self.assertIsNone(impl._pending_pack)
            self.assertIsNone(pf.attention_rows)

    def _fused_refill_group(self, layouts):
        impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
        impl.index_group_index = 1
        impl._fused_refill = impl._packed_sfa = True
        impl.pcp_enabled = impl.enable_sparse_sfa_c8 = False
        impl.topk, impl.kv_lora_rank, impl.qk_rope_head_dim, impl.num_kv_heads = 2048, 512, 64, 1
        impl.scale = 1.0
        query = torch.ones((2, 64, 512), dtype=torch.bfloat16)
        ids = torch.full((2, 2048), -1, dtype=torch.int32)
        ids[0, :4] = torch.tensor([3, -1, 128, 3])
        ordered = torch.full_like(ids, -1)
        ordered[0, :3] = torch.tensor([3, 128, 3])
        lengths = torch.tensor([3, 0], dtype=torch.int32)
        destination = torch.full_like(ids, -1)
        destination[0, 0] = 3
        counts = torch.tensor([1, 0], dtype=torch.int32)
        selection = sfa_hisparse.PrefetchSelection(ids, ordered, lengths, ids[:, None])
        caches = [torch.empty((pages + 1, 128, 576), dtype=query.dtype)[1:] for pages, _ in layouts]
        pf = NS(
            active=True,
            storage=NS(native_control=object(), stream=Mock()),
            staged=[False] * len(layouts),
            attention_rows=selection,
            pending=(ids, destination, counts),
            layers=[(None, None, cache[::step]) for cache, (_, step) in zip(caches, layouts)],
            totals=None,
            stage=Mock(),
            wait=Mock(),
            fused_payload=Mock(),
        )
        metadata = NS(num_prefills=0, num_decode_tokens=2, num_actual_tokens=2)
        impl.hisparse_cache = NS(runtime=NS(cache_ops=NS(prefetch=pf, follower=0)))
        impl.index_group = NS(physical_kv_cache=lambda i: caches[i - 1])
        workspace = (
            torch.empty((2, 2048, 1, 512), dtype=query.dtype),
            torch.empty((2, 2048, 1, 64), dtype=query.dtype),
            torch.arange(32, dtype=torch.int32).view(2, 16),
            torch.arange(2048, dtype=torch.int32).view(1, 1, -1),
            torch.arange(1, 3, dtype=torch.int32),
        )
        impl._workspace = lambda dtype: workspace

        def run(layer, current):
            impl.index_group_index = layer + 1
            impl.hisparse_cache.runtime.cache_ops.follower = layer
            impl._stage_refill(pf, layer, metadata)
            self.assertTrue(impl._defer_refill)
            impl._prefetch_attention(metadata, query.dtype)
            with patch.object(torch, "npu", create=True) as npu:
                joining = impl._route_stream is not None
                output = impl._attention_physical(query, query[..., :64], caches[layer], current, prefetch=pf)
                if joining:
                    npu.current_stream.return_value.wait_stream.assert_called_once_with(pf.storage.stream)
                else:
                    npu.current_stream.return_value.wait_stream.assert_not_called()
                self.assertIsNone(impl._route_stream)
                return output

        return impl, pf, metadata, query, run

    def test_fused_refill_requires_the_bound_hot_view_and_a_matching_selection(self):
        impl, pf, metadata, query, run = self._fused_refill_group([(5, 4)] * 3)
        hot = pf.layers[0][2]
        selection = pf.attention_rows
        ids = selection.indices
        _, destination, counts = pf.pending
        routes = torch.where(selection.ordered == 3, -2, selection.ordered)
        table = torch.empty((2, 4096), dtype=torch.int32)

        with (
            patch.object(hisparse_ops, "pack_attention_rows") as pack,
            patch.object(sfa_hisparse, "prepare_refill_routes", return_value=(routes, table)) as prepare,
            patch.object(torch.ops._C_ascend, "hisparse_scatter_sfa", return_value=query.clone(), create=True) as fused,
            patch.object(torch.ops._C_ascend, "npu_sparse_flash_attention", return_value=query, create=True) as sfa,
        ):
            result = run(0, ids)
            self.assertTrue(torch.equal(result[0], query[0]))
            self.assertEqual(result[1].count_nonzero().item(), 0)
            pf.stage.assert_not_called()
            pf.wait.assert_not_called()
            pf.fused_payload.assert_called_once_with(0)
            prepare.assert_called_once_with(
                selection.ordered, selection.lengths, destination, counts, 640, 512, stream=pf.storage.stream
            )
            self.assertEqual(fused.call_args.args[1].data_ptr(), hot.data_ptr())
            self.assertEqual(fused.call_args.args[-1], 512)
            self.assertIs(fused.call_args.args[2], pf.fused_payload.return_value)
            self.assertEqual(fused.call_args.args[3].shape, (2, 1, 2048))
            self.assertEqual(fused.call_args.args[3].data_ptr(), routes.data_ptr())
            self.assertIs(fused.call_args.args[4], table)
            self.assertIs(fused.call_args.args[5], counts)
            self.assertEqual(fused.call_args.args[7].tolist(), [3, 1])
            pack.assert_not_called()
            sfa.assert_not_called()

            # A late mismatch must consume the packet before the synchronous pack.
            order = []
            pf.wait.side_effect = lambda _: order.append("wait")
            pack.side_effect = lambda *args: order.append("pack")
            run(0, ids.clone())
            self.assertEqual(order, ["wait", "pack"])
            prepare.assert_called_once()
            pf.fused_payload.assert_called_once_with(0)
            fused.assert_called_once()
            sfa.assert_called_once()
            fused.side_effect = RuntimeError("dispatch failed")
            with self.assertRaisesRegex(RuntimeError, "dispatch failed"):
                run(0, ids)
            sfa.assert_called_once()
            pf.wait.assert_called_once_with(0)

        pf.layers = [(None, None, hot.clone())]
        impl._stage_refill(pf, 0, metadata)
        pf.stage.assert_called_once_with(0)
        self.assertFalse(impl._defer_refill)

    def test_route_launch_failure_leaves_no_deferred_refill(self):
        impl, pf, metadata, _, _ = self._fused_refill_group([(5, 4)] * 3)
        selection = pf.attention_rows
        impl.index_group_index = 1
        with (
            patch.object(sfa_hisparse, "prepare_refill_routes", side_effect=RuntimeError("launch failed")),
            self.assertRaisesRegex(RuntimeError, "launch failed"),
        ):
            impl._stage_refill(pf, 0, metadata)
        self.assertFalse(impl._defer_refill)
        self.assertIsNone(impl._route_stream)
        self.assertIs(pf.attention_rows, selection)
        pf.stage.assert_not_called()
        pf.wait.assert_not_called()
        pf.fused_payload.assert_not_called()

    def test_fused_refill_reuses_routes_only_for_matching_capacity_and_stride(self):
        for last_layout in ((5, 4), (6, 4), (5, 2), (9, 4)):
            with self.subTest(last_layout=last_layout):
                _, pf, _, query, run = self._fused_refill_group([(5, 4), (5, 4), last_layout])
                selection = pf.attention_rows
                self.assertIsNone(selection.refill_routes)
                plans = [
                    (torch.empty_like(selection.ordered), torch.empty((2, 4096), dtype=torch.int32)) for _ in range(2)
                ]
                payloads = [object() for _ in range(3)]
                pf.fused_payload.side_effect = payloads
                rebuild = last_layout not in ((5, 4), (6, 4))
                with (
                    patch.object(sfa_hisparse, "prepare_refill_routes", side_effect=plans) as prepare,
                    patch.object(
                        torch.ops._C_ascend, "hisparse_scatter_sfa", return_value=query.clone(), create=True
                    ) as fused,
                ):
                    for layer in range(3):
                        run(layer, selection.indices)
                        routes, table = plans[int(layer == 2 and rebuild)]
                        args = fused.call_args.args
                        self.assertIs(args[2], payloads[layer])
                        self.assertEqual(args[3].data_ptr(), routes.data_ptr())
                        self.assertIs(args[4], table)
                        if layer < 2:
                            capacity, stride, cached_routes, cached_table = pf.attention_rows.refill_routes
                            self.assertEqual((capacity, stride), (640, 512))
                            self.assertIs(cached_routes, routes)
                            self.assertIs(cached_table, table)
                    self.assertIsNone(pf.attention_rows)
                    self.assertEqual(pf.fused_payload.call_args_list, [call(0), call(1), call(2)])
                    self.assertEqual(prepare.call_count, 2 if rebuild else 1)
                    pages, step = last_layout
                    span = ((pages - 1) // step * step + 1) * 128
                    self.assertEqual(prepare.call_args.args[-2:], (span, step * 128))
                    self.assertEqual(fused.call_count, 3)
                    pf.stage.assert_not_called()
                    pf.wait.assert_not_called()

    def test_only_matching_followers_reuse_leader_selection(self):
        from contextlib import nullcontext

        impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
        impl.pcp_enabled = impl.enable_sparse_sfa_c8 = False
        impl.topk, impl.kv_lora_rank, impl.qk_rope_head_dim, impl.scale = 2048, 512, 64, 1.0
        ids = torch.full((2, 2048), -1, dtype=torch.int32)
        cache = torch.empty((1, 128, 576), dtype=torch.bfloat16)
        query = torch.ones((2, 1, 512), dtype=torch.bfloat16)
        surface = (
            torch.empty((2, 2048, 1, 512), dtype=query.dtype),
            torch.empty((2, 2048, 1, 64), dtype=query.dtype),
            torch.arange(32).view(2, 16),
            torch.arange(2048, dtype=torch.int32).view(1, 1, -1),
            torch.arange(1, 3),
        )
        impl._workspace = lambda dtype: surface
        impl.index_group = NS(physical_kv_cache=lambda i: cache)
        storage = NS(native_control=object(), stream=Mock())
        pf = NS(active=True, storage=storage, staged=[True] * 3, attention_rows=None)
        ops = NS(prefetch=pf, follower=None)
        impl.hisparse_cache = NS(runtime=NS(cache_ops=ops))
        metadata = NS(num_prefills=0, num_decode_tokens=2, num_actual_tokens=2)
        npu = NS(current_stream=Mock(), stream=lambda _: nullcontext())
        with (
            patch.object(torch, "npu", npu, create=True),
            patch.object(hisparse_ops, "pack_attention_rows") as pack,
            patch.object(torch.ops._C_ascend, "npu_sparse_flash_attention", return_value=query, create=True) as sfa,
        ):
            for step in (1, 2):
                ids[0, :4] = torch.tensor([step, -1, step, 8])
                impl._ordered_qli, impl.index_group_index = True, 0
                ops.follower = None
                impl._attention_physical(query, query[..., :64], cache, ids, prefetch=pf)
                selected = sfa.call_args.kwargs["sparse_indices"]
                bounded = sfa.call_args.kwargs["actual_seq_lengths_kv"]
                self.assertIs(bounded, pf.attention_rows.bounded)
                self.assertEqual(bounded.tolist(), [3, 1])
                self.assertEqual(pf.attention_rows.empty.tolist(), [False, True])
                self.assertEqual(pack.call_args.args[1][0, :4].tolist(), [step, step, 8, -1])
                self.assertEqual(selected[0, 0, :4].tolist(), [0, 1, 2, -1])
                for i in range(3):
                    impl._ordered_qli, impl.index_group_index = False, i + 1
                    ops.follower = i
                    pack.reset_mock()
                    impl._prefetch_attention(metadata, query.dtype)
                    current = ids if i != 1 else torch.full_like(ids, -1)
                    result = impl._attention_physical(query, query[..., :64], cache, current, prefetch=pf)
                    self.assertEqual(pack.call_count, 2 if i == 1 else 1)
                    self.assertEqual(sfa.call_args.kwargs["sparse_indices"] is selected, i != 1)
                    self.assertEqual(sfa.call_args.kwargs["actual_seq_lengths_kv"] is bounded, i != 1)
                    self.assertEqual(result[0].sum().item(), 0 if i == 1 else 512)
                    self.assertEqual(result[1].sum().item(), 0)
                self.assertIsNone(pf.attention_rows)

    def test_attention_pack_joins_before_reuse_or_fallback(self):
        from contextlib import nullcontext

        impl = AscendHiSparseImpl.__new__(AscendHiSparseImpl)
        impl.index_group_index = 1
        impl.pcp_enabled = impl.enable_sparse_sfa_c8 = False
        impl.topk, impl.kv_lora_rank, impl.qk_rope_head_dim = 2048, 512, 64
        ids = torch.arange(4096, dtype=torch.int32).view(2, 2048)
        ordered = ids.clone()
        cache, latent, rope = [torch.empty((2, 4), dtype=torch.bfloat16) for _ in range(3)]
        impl.index_group = NS(physical_kv_cache=lambda i: cache)
        impl._workspace = lambda dtype: (latent, rope)
        events = Mock()
        storage = NS(native_control=object(), stream=events.side)
        pf = NS(active=True, storage=storage, staged=[True] * 3, attention_rows=NS(indices=ids, ordered=ordered))
        impl.hisparse_cache = NS(runtime=NS(cache_ops=NS(prefetch=pf, follower=0)))
        metadata = NS(num_prefills=0, num_decode_tokens=2, num_actual_tokens=2)
        npu = NS(current_stream=lambda: events.main, stream=lambda _: nullcontext())
        with (
            patch.object(torch, "npu", npu, create=True),
            patch.object(hisparse_ops, "pack_attention_rows", side_effect=lambda *args: events.pack()),
        ):
            for changed in (None, ids.clone(), ids.as_strided(ids.shape, (1, 2)), ids[:1]):
                events.reset_mock()
                impl._prefetch_attention(metadata, torch.bfloat16)
                pending = impl._join_attention_pack()
                self.assertEqual(
                    events.mock_calls,
                    [call.side.wait_stream(events.main), call.pack(), call.main.wait_stream(events.side)],
                )
                self.assertIsNone(impl._join_attention_pack())
                current = ids if changed is None else changed
                self.assertEqual(pending.matches(current, cache, latent, rope), changed is None)
                self.assertFalse(pending.matches(ids, cache.clone(), latent, rope))
                self.assertFalse(pending.matches(ids, cache, latent, rope.clone()))
            events.reset_mock()
            for owner, field, value in (
                (metadata, "num_prefills", 1),
                (metadata, "num_actual_tokens", 0),
                (metadata, "num_decode_tokens", 1),
                (storage, "native_control", None),
                (pf, "active", False),
                (pf, "attention_rows", None),
                (pf, "staged", [False] * 3),
                (impl, "pcp_enabled", True),
            ):
                with patch.object(owner, field, value):
                    impl._prefetch_attention(metadata, torch.bfloat16)
            impl._prefetch_attention(metadata, torch.float16)
            self.assertEqual(events.mock_calls, [])

    def test_attention_pack_limits_tiling_to_supported_decode_shapes(self):
        for rows, topk, dtype, a5, tiled in (
            (32, 2048, torch.bfloat16, True, True),
            (33, 2048, torch.bfloat16, True, False),
            (4, 1024, torch.bfloat16, True, False),
            (4, 2048, torch.float16, True, False),
            (4, 2048, torch.bfloat16, False, False),
        ):
            with (
                self.subTest(rows=rows, topk=topk, dtype=dtype, a5=a5),
                patch.object(hisparse_ops, "_check_packed_cache"),
                patch.object(hisparse_ops, "is_950", return_value=a5),
                patch.object(hisparse_ops, "pack_attention_rows_kernel") as generic,
                patch.object(hisparse_ops, "pack_attention_rows_tiled_kernel") as fast,
            ):
                cache = torch.empty((2, 2, 128, 576), device="meta", dtype=dtype)[:, 1]
                ids = torch.empty((rows, topk + 7), device="meta", dtype=torch.int32)[:, :topk]
                latent = torch.empty((rows, topk, 512), device="meta", dtype=dtype)
                rope = torch.empty((rows, topk, 64), device="meta", dtype=dtype)
                hisparse_ops.pack_attention_rows(cache, ids, latent, rope, 512)
                selected, unused = (fast, generic) if tiled else (generic, fast)
                unused.__getitem__.assert_not_called()
                selected.__getitem__.assert_called_once_with((rows * topk // 32,) if tiled else (rows, topk))
                options = selected.__getitem__.return_value.call_args.kwargs
                self.assertEqual(options["INDEX_STRIDE"], topk + 7)
                self.assertEqual(options["CACHE_STRIDE"], (1 if tiled else 2) * 128 * 576)
                if tiled:
                    self.assertEqual(options["LANES"], 2)
                    self.assertEqual(selected.__getitem__.return_value.call_args.args[0].dtype, torch.int32)

    def test_attention_pack_keeps_bf16_on_odd_views(self):
        with (
            patch.object(hisparse_ops, "_check_packed_cache"),
            patch.object(hisparse_ops, "is_950", return_value=True),
            patch.object(hisparse_ops, "pack_attention_rows_tiled_kernel") as fast,
        ):
            ids = torch.empty((2, 2048), device="meta", dtype=torch.int32)
            for odd in range(4):
                with self.subTest(odd=odd):
                    tensors = [
                        torch.empty(size + 1, device="meta", dtype=torch.bfloat16)[int(i == odd) :][:size]
                        for i, size in enumerate((2 * 128 * 576, 2 * 2048 * 512, 2 * 2048 * 64))
                    ]
                    cache, latent, rope = tensors
                    stride = 128 * 576 + int(odd == 3)
                    cache = cache.as_strided((2, 128, 576), (stride, 576, 1))
                    hisparse_ops.pack_attention_rows(cache, ids, latent, rope, 512)
                    launch = fast.__getitem__.return_value.call_args
                    self.assertEqual(launch.kwargs["LANES"], 1)
                    self.assertEqual(launch.kwargs["CACHE_STRIDE"], stride)
                    self.assertEqual(launch.args[0].dtype, torch.bfloat16)

    def test_job_registration_retries_without_caching_an_unregistered_shape(self):
        from vllm_ascend.hisparse.cpu_prefetch import CpuPrefetch

        for mapped in (True, False):
            with self.subTest(mapped=mapped):
                worker = Mock()
                register = worker.add_required
                register.side_effect = [RuntimeError("registration failed"), 17]
                storage = NS(
                    native_control=object() if mapped else None,
                    source=torch.empty(2, 8, dtype=torch.int32),
                    counts=torch.empty(2, dtype=torch.int32),
                    packed=torch.empty(3 * 128 if mapped else 128, dtype=torch.uint8),
                    staging=[object()] * 3,
                    worker=worker,
                )
                binding = CpuPrefetch.__new__(CpuPrefetch)
                binding.storage, binding.jobs, binding.ticket_ids = storage, {}, {}
                binding.layers = [(None, torch.empty(8, dtype=torch.uint8), None)] * 3
                factory = Mock(side_effect=lambda *args: object())
                with patch.object(torch, "classes", NS(_C_ascend=NS(HiSparseCpuPrefetch=factory))):
                    with self.assertRaisesRegex(RuntimeError, "registration failed"):
                        binding._jobs_for(2)
                    self.assertEqual((binding.jobs, binding.ticket_ids), ({}, {}))
                    binding._jobs_for(2)
                    binding._jobs_for(2)
                    self.assertEqual(binding.ticket_ids, {2: 17})
                    self.assertEqual(tuple(binding.jobs[2]), register.call_args.args)
                    self.assertEqual((factory.call_count, register.call_count), (6, 2))
                    buffers = [call.args[3] for call in factory.call_args_list[-3:]]
                    self.assertEqual([buf.numel() for buf in buffers], [128] * 3)
                    offsets = [buf.data_ptr() - storage.packed.data_ptr() for buf in buffers]
                    self.assertEqual(offsets, [0, 128, 256] if mapped else [0, 0, 0])

    def test_profile_defers_transport_until_the_source_mapping_is_known(self):
        from vllm_ascend.hisparse import backend
        from vllm_ascend.hisparse.cpu_prefetch import PrefetchStorage

        for accessible in (False, True):
            with self.subTest(cpu_accessible=accessible):
                resources = {}

                def persistent(key, factory, resources=resources):
                    if key not in resources:
                        resources[key] = factory()
                    return resources[key]

                group = NS(_ascend_cpu_prefetch=True, followers=[object()] * 3)
                group.shared_topk = NS(device_topk_rows=torch.empty(2, 8))
                leader = NS(index_group=group, device="cpu", max_swap_rows=2, row_width=656, kv_dtype=torch.uint8)
                group.leader = leader
                context = {"attn": NS(hisparse_cache=NS(runtime=leader))}
                manager = NS(get_persistent_resource=persistent)
                with (
                    patch("vllm.v1.worker.workspace.current_workspace_manager", return_value=manager),
                    patch.object(backend, "_allocate_resolver_workspace", return_value=object()),
                    patch.object(PrefetchStorage, "__init__", return_value=None) as transport,
                ):
                    backend.prepare_hisparse_workspaces(context, defer_prefetch=True)
                    key = ("ascend_hisparse_cpu_prefetch", "cpu", 2, 8, 656)
                    owner = resources[key]
                    buffer = ref(owner.budget.packets)
                    backend.prepare_hisparse_workspaces(context, defer_prefetch=True)
                    self.assertIs(buffer(), owner.budget.packets)
                    self.assertEqual(buffer().numel(), 3 * (64 + 2 * 8 * 656))
                    self.assertEqual(owner.budget.source.shape, (2, 8))
                    transport.assert_not_called()
                    leader.registered_host_pool = NS(_hisparse_registration=NS(cpu_accessible=accessible))
                    backend.prepare_hisparse_workspaces(context, defer_prefetch=True)
                    again = PrefetchStorage.for_group(leader, cpu_accessible=accessible)
                    self.assertIsNone(owner.budget)
                    if accessible:
                        self.assertIs(again, owner.storage)
                        transport.assert_called_once()
                        self.assertIs(transport.call_args.kwargs["budget"].packets, buffer())
                    else:
                        self.assertIsNone(again)
                        self.assertIsNone(buffer())
                        transport.assert_not_called()

    def test_prefetch_packet_stride_aligns_every_follower_without_extra_rows(self):
        from vllm_ascend.hisparse.cpu_prefetch import _packet_size

        for width in (656, 1024, 1152):
            for rows in (1, 3, 16384, 16385):
                packet = _packet_size(rows, 1, width)
                self.assertEqual(packet % 64, 0)
                self.assertEqual((packet - 64) // width, rows)

    def test_deferred_device_buffers_back_both_owner_transports(self):
        from vllm_ascend.hisparse import cpu_prefetch

        rows, topk, width = 2, 8, 656
        packet_bytes = 64 + rows * topk * width
        budget = cpu_prefetch._DeviceBuffers(
            torch.empty(3 * packet_bytes, dtype=torch.uint8),
            torch.empty((rows, topk), dtype=torch.int32),
            torch.empty(rows, dtype=torch.int32),
            torch.full((3,), -1, dtype=torch.int64),
        )
        real_empty, real_zeros = torch.empty, torch.zeros

        def cpu_empty(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return real_empty(*args, **kwargs)

        def cpu_zeros(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return real_zeros(*args, **kwargs)

        native = NS(tensor=torch.empty(128 + rows * topk * 4, dtype=torch.uint8), device_ptr=4096, attach_worker=Mock())
        with (
            patch.object(torch, "npu", NS(Stream=Mock()), create=True),
            patch.object(torch, "classes", NS(_C_ascend=NS(HiSparsePrefetchWorker=Mock()))),
            patch.object(torch, "empty", side_effect=cpu_empty),
            patch.object(torch, "zeros", side_effect=cpu_zeros),
            patch.object(
                cpu_prefetch, "NativePrefetchControl", side_effect=[native, cpu_prefetch.NativeHostMappingUnavailable()]
            ),
        ):
            for mapped in (True, False):
                storage = cpu_prefetch.PrefetchStorage("cpu", rows, topk, width, budget=budget)
                self.assertIs(storage.control, budget.control)
                self.assertEqual(storage.control.tolist(), [0, 0, 0])
                offsets = [packet.data_ptr() - budget.packets.data_ptr() for packet in storage.staging]
                self.assertEqual(offsets, [0, packet_bytes, 2 * packet_bytes])
                self.assertTrue(all(packet.numel() == packet_bytes for packet in storage.staging))
                self.assertEqual(storage.packed.numel(), (3 if mapped else 1) * packet_bytes)
                if mapped:
                    self.assertIsNone(storage.saved_source)
                else:
                    self.assertIs(storage.saved_source, budget.source)
                    self.assertIs(storage.saved_counts, budget.counts)

    def test_ordered_mapped_plan_signals_once_from_the_leader_copy(self):
        from vllm_ascend.hisparse.cpu_prefetch import CpuPrefetch

        storage = NS(
            native_control=object(),
            mapped_dvas=(64, 128, 256),
            staging=[object()] * 3,
            control=object(),
            publishing=False,
        )
        prefetch = CpuPrefetch.__new__(CpuPrefetch)
        prefetch.active = True
        prefetch.storage = storage
        prefetch.staged = [True] * 3
        prefetch.jobs = {2: [Mock() for _ in range(3)]}
        prefetch.ticket_ids = {2: 17}
        prefetch._jobs_for = Mock()
        prefetch.start = Mock()
        source, dest, counts = torch.empty(2, 8), torch.empty(2, 8), torch.empty(2)
        args = {"swap_host_physical_rows": source, "swap_device_physical_rows": dest, "swap_counts": counts}

        def resolve(*unused, **kwargs):
            if storage.native_control is not None:
                self.assertIs(prefetch.pending[0], source)
                self.assertIs(prefetch.pending[1], dest)
                self.assertIs(prefetch.pending[2], counts)
                self.assertEqual(prefetch.staged, [False] * 3)
                self.assertEqual(kwargs["prefetch_plan"], (storage.staging, storage.control, 17, 128, 256))
            else:
                self.assertNotIn("prefetch_plan", kwargs)

        workspace = NS(ordered=NS(resolve=Mock(side_effect=resolve)))
        ops = hisparse_ops.HiSparseNPUOps(object(), workspace)
        ops.prefetch = prefetch
        ops.ordered_inputs = (object(), object(), object())
        sparse_copy = Mock()
        with patch.dict(sys.modules, {"vllm_ascend.ops.triton.hisparse_sparse_copy": NS(sparse_copy=sparse_copy)}):
            ops._resolve(workspace, args)
            # Core makes fresh slice objects over the same three compact buffers.
            views = source[:], dest[:], counts[:]
            host, hot = object(), object()
            ops.hisparse_gather_compact(host, hot, *views)
            sparse_copy.assert_called_once_with(ops.host_mapping, host, hot, *views, signal=(storage.control, 64))
            prefetch.start.assert_not_called()
            prefetch._jobs_for.assert_called_once_with(2)
            prefetch.jobs[2][-1].wait_payload.assert_called_once_with()

            # A later standalone refill and a snapshot-mode plan retain their own publication.
            ops.hisparse_gather_compact(host, hot, *views)
            storage.native_control = None
            ops._resolve(workspace, args)
            ops.hisparse_gather_compact(host, hot, *views)
            self.assertEqual(prefetch.start.call_args_list, [call(*views), call(*views)])
            self.assertEqual([c.kwargs for c in sparse_copy.call_args_list[1:]], [{}, {}])
            self.assertEqual(workspace.ordered.resolve.call_count, 2)

            storage.native_control = object()
            ops._resolve(workspace, args)
            with self.assertRaisesRegex(RuntimeError, "descriptors differ"):
                ops.hisparse_gather_compact(host, hot, source.clone(), dest, counts)
            with self.assertRaisesRegex(RuntimeError, "unpublished"):
                prefetch.wait_payload(0)
            with self.assertRaisesRegex(RuntimeError, "never published"):
                ops._resolve(workspace, args)
            self.assertEqual(prefetch.jobs[2][-1].wait_payload.call_count, 2)

    def test_native_control_worker_is_closed_before_unregister_on_retry_or_finalization(self):
        events = Mock()
        acl = Mock()
        acl.aclrtHostMemMapCapabilities.side_effect = lambda device, mode, out: setattr(out._obj, "value", 1) or 0
        acl.aclrtHostRegister.side_effect = lambda addr, size, mode, out: setattr(out._obj, "value", addr + 4096) or 0
        acl.aclrtHostUnregister = events.unregister
        events.unregister.return_value = 0
        npu = NS(current_device=lambda: 0, synchronize=events.sync)
        real_empty = torch.empty

        def cpu_empty(*args, **kwargs):
            kwargs.pop("pin_memory", None)
            return real_empty(*args, **kwargs)

        with (
            patch.object(torch, "npu", npu, create=True),
            patch.object(torch, "empty", side_effect=cpu_empty),
            patch.object(host_pool.ctypes, "CDLL", return_value=acl),
        ):
            for automatic in (False, True):
                with self.subTest(automatic=automatic):
                    events.reset_mock()
                    control = host_pool.NativePrefetchControl(4104)
                    addr = control.tensor.data_ptr()
                    dev = control.tensor._hisparse_registration.device
                    self.assertEqual(addr % mmap.PAGESIZE, 0)
                    self.assertEqual((control.tensor.numel(), control.tensor.dtype), (4104, torch.uint8))
                    self.assertEqual(control.device_ptr, addr + 4096)
                    registered_bytes = math.ceil(4104 / mmap.PAGESIZE) * mmap.PAGESIZE
                    self.assertEqual(acl.aclrtHostRegister.call_args.args[:2], (addr, registered_bytes))
                    control.attach_worker(NS(close=events.join))
                    with self.assertRaisesRegex(RuntimeError, "without a worker"):
                        control.attach_worker(NS())
                    if automatic:
                        del control
                        gc.collect()
                    else:
                        events.join.side_effect = [RuntimeError("pending worker"), None]
                        with self.assertRaisesRegex(RuntimeError, "pending worker"):
                            control.close()
                        self.assertEqual(events.mock_calls, [call.sync(dev), call.join()])
                        events.reset_mock()
                        control.close()
                        control.close()
                        events.join.side_effect = None
                    self.assertEqual(events.mock_calls, [call.sync(dev), call.join(), call.unregister(addr)])

    def test_native_control_optional_failure_only_for_missing_capability(self):
        tensor = torch.empty(64, dtype=torch.uint8)
        acl = Mock()
        acl.aclrtHostMemMapCapabilities.return_value = 0
        with (
            patch.object(torch, "npu", NS(current_device=lambda: 0), create=True),
            patch.object(host_pool.ctypes, "CDLL", return_value=acl),
        ):
            with self.assertRaises(host_pool.NativeHostMappingUnavailable):
                host_pool.MappedHostTensor(tensor)
            acl.aclrtHostMemMapCapabilities.return_value = 17
            with self.assertRaisesRegex(RuntimeError, "query failed: 17") as failure:
                host_pool.MappedHostTensor(tensor)
            self.assertNotIsInstance(failure.exception, host_pool.NativeHostMappingUnavailable)
            acl.aclrtHostRegister.assert_not_called()
            acl.aclrtHostMemMapCapabilities.side_effect = lambda device, mode, out: setattr(out._obj, "value", 1) or 0
            acl.aclrtHostRegister.return_value = 31
            with self.assertRaisesRegex(RuntimeError, "aclrtHostRegister for HiSparse failed: 31") as failure:
                host_pool.MappedHostTensor(tensor)
            self.assertNotIsInstance(failure.exception, host_pool.NativeHostMappingUnavailable)

    def test_mappings_retain_shared_jobs_through_failed_drain_and_release(self):
        events = Mock()
        with patch.object(torch, "npu", NS(current_device=lambda: 0, synchronize=events.sync), create=True):
            first, second = [
                host_pool.MappedHostTensor(torch.empty(64, dtype=torch.uint8), memfabric_device_ptr=4096)
                for _ in range(2)
            ]
            device = first.device
            first._memfabric_cleanup = NS(close=events.free_first)
            second._memfabric_cleanup = NS(close=events.free_second)
            storage = NS(worker=NS(drain=events.drain))
            shared, sibling = Mock(storage=storage), Mock(storage=storage)
            shared_ref, sibling_ref, first_ref = ref(shared), ref(sibling), ref(first)
            first.add_prefetch_binding(shared)
            first.add_prefetch_binding(sibling)
            second.add_prefetch_binding(shared)
            del shared, sibling, first
            gc.collect()
            first = first_ref()
            self.assertIsNotNone(first)
            events.drain.side_effect = [RuntimeError("worker busy"), None, None]
            with self.assertRaisesRegex(RuntimeError, "worker busy"):
                first.close()
            self.assertEqual(events.mock_calls, [call.sync(device), call.drain()])
            self.assertFalse(first.closed)
            self.assertIsNotNone(sibling_ref())
            first.close()
            first.close()
            self.assertIsNone(sibling_ref())
            self.assertIsNotNone(shared_ref())
            with self.assertRaisesRegex(RuntimeError, "live"):
                first.add_prefetch_binding(shared_ref())
            second.close()
            self.assertIsNone(shared_ref())
            self.assertEqual(
                events.mock_calls,
                [
                    call.sync(device),
                    call.drain(),
                    call.sync(device),
                    call.drain(),
                    call.free_first(),
                    call.sync(device),
                    call.drain(),
                    call.free_second(),
                ],
            )

    def test_cpu_prefetch_binding_respects_host_mapping_ownership(self):
        backend = AscendHiSparseBackend()
        workspace = NS(ordered=object())
        storage = object()
        lookup = Mock(side_effect=lambda runtime, *, cpu_accessible: storage if cpu_accessible else None)
        factory = Mock()
        module = NS(CpuPrefetch=factory, PrefetchStorage=NS(for_group=lookup))
        with patch.dict(sys.modules, {"vllm_ascend.hisparse.cpu_prefetch": module}):
            for accessible in (True, False):
                with self.subTest(cpu_accessible=accessible):
                    factory.reset_mock()
                    lookup.reset_mock()
                    mapping = NS(cpu_accessible=accessible)
                    pool = NS(_hisparse_registration=mapping)
                    group = NS(_ascend_cpu_prefetch=True)
                    layers = [
                        NS(index_group=group, registered_host_pool=pool, kv_dtype=torch.bfloat16) for _ in range(4)
                    ]
                    group.leader, *group.followers = layers
                    group.leader._ascend_profiled_cache_ops = workspace, None
                    for layer in layers:
                        if accessible:
                            layer.host_cache = object()
                            layer.hot = NS(cache=object())
                        layer.cache_ops = backend.create_cache_ops(layer)
                        self.assertIs(layer.cache_ops.host_mapping, mapping)
                    lookup.assert_called_once_with(group.leader, cpu_accessible=accessible)
                    if accessible:
                        factory.assert_called_once_with(storage, measure=False)
                        self.assertEqual(
                            factory.return_value.bind.call_args_list,
                            [call(i, mapping, layer.host_cache, layer.hot.cache) for i, layer in enumerate(layers[1:])],
                        )
                        self.assertTrue(all(layer.cache_ops.prefetch is factory.return_value for layer in layers))
                    else:
                        factory.assert_not_called()
                        self.assertTrue(all(layer.cache_ops.prefetch is None for layer in layers))

    def test_gather_starts_before_leader_copy_and_skips_active_followers(self):
        events = Mock()
        sparse = NS(sparse_copy=events.sparse_copy)
        prefetch = NS(active=True, start=events.start, wait=events.wait)
        workspace = NS(ordered=object())
        layers = [hisparse_ops.HiSparseNPUOps(object(), workspace) for _ in range(4)]
        for i, follower in enumerate(layers[1:]):
            follower.follower = i
        descriptors = (object(), object(), object())
        inputs = [(object(), object(), *descriptors) for _ in layers]
        copies = [call.sparse_copy(layer.host_mapping, *args) for layer, args in zip(layers, inputs)]
        with patch.dict(sys.modules, {"vllm_ascend.ops.triton.hisparse_sparse_copy": sparse}):
            for mode in ("decode", "mixed", "disabled"):
                with self.subTest(mode=mode):
                    events.reset_mock()
                    prefetch.active = mode == "decode"
                    for layer, args in zip(layers, inputs):
                        layer.prefetch = None if mode == "disabled" else prefetch
                        layer.hisparse_gather_compact(*args)
                    expected = [call.start(*descriptors), copies[0]]
                    self.assertEqual(events.mock_calls, expected if mode == "decode" else copies)


@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_c8_packing_preserves_opaque_rope_scale_and_nan_payloads(dtype):
    rows = 3
    raw = [torch.arange(rows * width).to(torch.uint8).reshape(rows, width) for width in (512, 128, 16)]
    components = [values.view(dtype) for values in raw]
    packed = pack_c8_components(*components)
    assert packed.dtype == torch.uint8 and packed.shape == (rows, 656)
    torch.testing.assert_close(packed, torch.cat(raw, dim=-1), rtol=0, atol=0)


@pytest.mark.parametrize("stride_rows", [128, 136])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_c8_storage_mapping_preserves_shared_slab_offsets(stride_rows, dtype):
    pages, block, width, offset = 3, 128, 656, 1312
    backing = torch.full((offset + pages * stride_rows * width,), 17, dtype=torch.uint8)
    cache = backing.view(dtype).as_strided(
        (pages, block, width), (stride_rows * width, width, 1), storage_offset=offset
    )
    view, actual_block, actual_stride, capacity = c8_storage_view(cache)
    assert (actual_block, actual_stride, capacity) == (block, stride_rows, pages * block)
    assert view.data_ptr() == cache.data_ptr()
    assert view.untyped_storage().data_ptr() == backing.data_ptr()
    indices = torch.tensor([[0, 127, 128, 255, 256, 383, -1, 384]], dtype=torch.int32)
    mapped = map_c8_physical_indices(indices, actual_block, actual_stride, capacity)
    expected = torch.tensor(
        [[0, 127, stride_rows, stride_rows + 127, 2 * stride_rows, 2 * stride_rows + 127, -1, -1]],
        dtype=torch.int32,
    )
    torch.testing.assert_close(mapped, expected, rtol=0, atol=0)
    view[2 * stride_rows, 0, 1:2].view(torch.uint8).fill_(123)
    assert backing[offset + 2 * stride_rows * width + 1] == 123


@pytest.mark.parametrize("pages,stride_rows,max_rows", [(2, 128, 9), (3, 136, 37)])
@pytest.mark.parametrize("dtype", [torch.int8, torch.float8_e4m3fn])
def test_c8_decode_lengths_follow_binding_geometry_and_survive_rebind(
    monkeypatch, pages, stride_rows, max_rows, prepare_workspaces, dtype
):
    monkeypatch.setattr(
        hisparse_ops, "_load_resolver", lambda: NS(hisparse_resolver_validate_scratch=lambda hot, union: None)
    )
    backend = AscendHiSparseBackend()
    group = NS(copy_stream=NS(device=torch.device("cpu")))
    runtime = NS(
        index_group=group,
        max_swap_rows=max_rows,
        region_stride=128,
        max_union_rows=64,
        device=torch.device("cpu"),
        kv_dtype=dtype,
        registered_host_pool=NS(_hisparse_registration=object()),
    )
    group.shared_topk = NS(device_topk_rows=torch.empty((max_rows, runtime.max_union_rows), dtype=torch.int32))
    group.leader = runtime

    def bind(num_pages):
        backing = torch.empty(num_pages * stride_rows * 656, dtype=dtype)
        cache = backing.as_strided((num_pages, 128, 656), (stride_rows * 656, 656, 1))
        runtime.hot = NS(cache=cache, attention_cache=cache, block_size=128)
        if prepare_workspaces is not None:
            prepare_workspaces([runtime])
            pending = runtime._ascend_profiled_cache_ops
            prepare_workspaces([runtime])
            assert runtime._ascend_profiled_cache_ops is pending
        ops = backend.create_cache_ops(runtime)
        if prepare_workspaces is not None:
            assert ops.workspace is pending[0]
        assert not hasattr(runtime, "_ascend_profiled_cache_ops")
        return ops

    first = bind(pages)
    query, key = first.attention_lengths
    for tensor in (first.workspace.first_refs, first.workspace.errors, query, key):
        assert not torch.is_inference(tensor)
    first.workspace.errors.fill_(17)
    for rows in (1, max_rows, 3, 1):
        torch.testing.assert_close(query[rows : rows + 1], torch.tensor([rows], dtype=torch.int32))
    expected = (pages - 1) * stride_rows + 128
    torch.testing.assert_close(key, torch.tensor([expected], dtype=torch.int32))
    second = bind(pages + 1)
    if prepare_workspaces is not None:
        assert second.workspace is first.workspace
    torch.testing.assert_close(second.attention_lengths[1], torch.tensor([expected + stride_rows], dtype=torch.int32))
    torch.testing.assert_close(key, torch.tensor([expected], dtype=torch.int32))
    assert key.data_ptr() != second.attention_lengths[1].data_ptr()


def test_c8_compaction_preserves_duplicate_order_and_empty_rows():
    indices = torch.tensor([[7, -1, 2, 7, -1, 0], [-1, -1, -1, -1, -1, -1]], dtype=torch.int32)
    expected = torch.tensor([[7, 2, 7, 0, -1, -1], [-1, -1, -1, -1, -1, -1]], dtype=torch.int32)
    torch.testing.assert_close(compact_c8_indices(indices), expected, rtol=0, atol=0)


def test_bf16_hisparse_indexer_passes_through_page_scatter_indices(monkeypatch):
    cache = torch.empty((2, 4, 128), dtype=torch.bfloat16)
    keys = torch.zeros((2, 128), dtype=torch.bfloat16)
    slots = torch.tensor([2, 4], dtype=torch.int32)
    scatter_indices = torch.tensor([[0, 2], [1, 0]], dtype=torch.int32)
    writer = AscendHiSparseIndexerBackend.__new__(AscendHiSparseIndexerBackend)
    torch.nn.Module.__init__(writer)
    writer.k_cache = NS(kv_cache=(cache,))
    writer.enable_sparse_li_c8 = False
    writer.enable_sparse_li_c4 = False
    calls = []

    def write_cache_tensor(cache_arg, updates, slots_arg, indices_arg):
        calls.append(indices_arg)
        assert cache_arg is cache
        assert slots_arg is slots
        torch.testing.assert_close(updates, keys)

    monkeypatch.setattr(writer, "_write_cache_tensor", write_cache_tensor)
    writer.write_cache(keys, None, slots, scatter_indices)
    assert len(calls) == 1 and calls[0] is scatter_indices


@pytest.mark.parametrize("padding", [0, 256])
@pytest.mark.parametrize("dtype,scale_dtype", [(torch.int8, torch.float16), (torch.float8_e4m3fn, torch.float32)])
def test_c8_indexer_views_and_writes_preserve_neighboring_slab_bytes(
    monkeypatch, indexer_spec, padding, dtype, scale_dtype
):
    scale_size = scale_dtype.itemsize
    scale_bits = torch.int16 if scale_size == 2 else torch.int32
    spec = replace(
        indexer_spec,
        block_size=128,
        head_size=128,
        dtype=dtype,
        scale_dim=1,
        scale_dtype=scale_dtype,
        cache_sparse_li_c8=True,
    )
    pages, offset = 3, 256
    key_bytes = 128 * 128
    stride = spec.page_size_bytes + padding
    raw = torch.full((offset + pages * stride + 256,), 165, dtype=torch.uint8)
    tensor_config = KVCacheTensor(
        size=raw.numel(), layers=["indexer"], layer_stride=spec.page_size_bytes, block_stride=stride, offset=offset
    )
    (cache,) = create_kv_cache_views(raw.view(torch.int8), spec, pages, KVCacheLayout.BLHNC, tensor_config)
    assert cache.shape == (pages, 1, 128, 128 + scale_size)
    layer = NS()
    caches = {"indexer": cache}
    _bind_indexer_views(caches, {"indexer": spec}, {"indexer": layer})
    key, scale = caches["indexer"]
    assert key.untyped_storage().data_ptr() == scale.untyped_storage().data_ptr() == raw.data_ptr()
    assert layer.hisparse_block_stride == 1
    slots = torch.tensor([127, 0, 128, 383, -1, 256], dtype=torch.int32)
    values_raw = torch.arange(6 * 128).to(torch.uint8).reshape(6, 128)
    values = values_raw.view(dtype)
    scales = torch.arange(6, dtype=torch.float32).reshape(6, 1) + 0.5

    def store(quant, scales, slots, cache, scale_cache, *, block_size, key_block_stride, scale_block_stride):
        # Emulate only the device-store boundary; production views and addresses
        # are checked against the independent byte oracle below.
        assert block_size == 128 and key_block_stride == stride and scale_block_stride == stride // scale_size
        assert cache.dtype == torch.int8 and scale_cache.dtype == scale_bits
        for i, slot in enumerate(slots.tolist()):
            if 0 <= slot < pages * block_size:
                page, row = divmod(slot, block_size)
                cache[page, row, 0].copy_(quant[i])
                scale_cache[page, row, 0, 0] = scales[i]

    monkeypatch.setattr(sfa_indexer_store, "store_indexer_key_scale", store)
    writer = AscendHiSparseIndexerBackend.__new__(AscendHiSparseIndexerBackend)
    torch.nn.Module.__init__(writer)
    writer.k_cache = NS(kv_cache=caches["indexer"])
    writer.enable_sparse_li_c8 = True
    writer.enable_sparse_li_c4 = False
    expected = raw.clone()
    scale_bytes = scales.to(scale_dtype).view(torch.uint8).reshape(6, scale_size)
    for i, slot in enumerate(slots.tolist()):
        if slot < 0:
            continue
        page, row = divmod(slot, 128)
        start = offset + page * stride + row * 128
        expected[start : start + 128] = values_raw[i]
        start = offset + page * stride + key_bytes + row * scale_size
        expected[start : start + scale_size] = scale_bytes[i]
    scatter_indices = torch.stack((slots // spec.block_size, slots % spec.block_size), dim=-1)
    writer.write_cache(values, scales, slots, scatter_indices)
    torch.testing.assert_close(raw, expected, rtol=0, atol=0)
