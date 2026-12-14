# HiSparse on Ascend

This document introduces HiSparse on Ascend, which keeps a Host mirror of sparse MLA KV rows and refills only the missing rows selected by attention to reduce the NPU cache capacity needed for long contexts, and describes how to configure, verify, and tune it for sparse RoPE MLA/SFA models served by Model Runner V2 on A2/A3 and 950PR&950DT Products.

## Feature Introduction

HiSparse keeps a Host mirror of sparse MLA KV rows and refills only the missing
rows selected by attention. This reduces the NPU cache capacity needed for long
contexts. The experimental Ascend backend supports A2/A3 through the arch22
resolver and 950PR&950DT Products through the SIMT resolver. 950PR&950DT Products require a SIMT-capable CANN 9.2
toolchain; build the custom operators for the target architecture.

### Working Principle

HiSparse keeps recent KV rows in the NPU Resident cache and uses the NPU Hot
cache for rows refilled from Host memory. The resolver checks the selected rows
against both NPU caches. Resident and Hot
hits can be read directly. For misses, HiSparse refills only the missing rows
from the Host KV mirror into Hot before attention runs. With speculative decoding,
the resolver considers the selected rows for all query tokens of a request
together before evicting Hot rows.

### Usage Scenarios

Use HiSparse with Model Runner V2 for sparse RoPE MLA/SFA models serving long
contexts. A2/A3 support INT8 C8 KV: Main KV stores INT8 values, BF16 RoPE and
FP32 scales; Indexer KV stores INT8 values with FP16 scales. 950PR&950DT Products retain BF16 KV
and native C8 (E4M3FN values with FP32 scales), with independent Main and
Indexer KV dtype selection. The A2/A3 extension does not add a BF16 HiSparse
serving path or change the existing non-HiSparse BF16 path.

On a single A3 or Ascend 950PR&950DT node with colocated Prefill and Decode, you can
[combine HiSparse with AscendStore](#combining-hisparse-with-ascendstore)
to offload historical KV to local DDR and reuse full KV blocks from MemCache
across requests.

### Constraints and Limitations

| Category | Constraint |
| --- | --- |
| Hardware and software | A2/A3 with the arch22 custom operators, or 950PR&950DT Products with a SIMT-capable CANN 9.2 toolchain. |
| Cache formats | A2/A3: INT8 C8. 950PR&950DT Products: BF16 or native E4M3FN C8. C4 and TurboQuant are outside the current support scope. |
| Parallelism and transport | Single-instance serving supports PCP request sharding. For layerwise P/D transfer, use eager Prefill, equal TP sizes and PP=PCP=DCP=1 on both endpoints. DCP is unsupported. |
| Host storage | Use eager Host mirroring. With PCP > 1, each worker has a private Host pool. |
| Concurrent Host Pool Initialization | Initializing multiple HiSparse Host pools concurrently on the same host via MemFabric contends for contiguous host physical pages; `offload.initialize()` may fail even when total free host memory appears sufficient. |
| TopK | The existing SFA requirement of divisibility by 128 applies. |
| Feature mutual exclusion | HiSparse and `additional_config.sparse_kv_offload_config.enabled` cannot be enabled together. |

If HiSparse Host pool initialization fails, check the MemFabric logs for `Try HalMemCreate failed ret:6`. See [FAQ 26](../../faqs.md#faq-host-pinned-memory-207001) for checks and recovery commands, including how to check the number of free 2 MB blocks and when to drop caches or compact memory.

## Feature Usage

### Usage Example

Set `MODEL_PATH` to a compatible sparse MLA model and start the server with
Model Runner V2. The following example uses BF16 KV on 950PR&950DT Products:

```bash
VLLM_USE_V2_MODEL_RUNNER=1 vllm serve "$MODEL_PATH" \
  --block-size 128 \
--kv-cache-dtype bfloat16 \
--attention-config '{"indexer_kv_dtype":"bf16","hisparse_config":{"eager_host_mirror":true}}' \
--kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":4}}'
```

For native C8 on 950PR&950DT Products, replace the two dtype options with:

```bash
--kv-cache-dtype fp8 \
--attention-config '{"indexer_kv_dtype":"fp8","hisparse_config":{"eager_host_mirror":true}}'
```

With `indexer_kv_dtype="fp8"`, HiSparse checks the checkpoint for per-layer
`indexer.quant_type="FP8_DYNAMIC"` entries. If present, only those layers
use FP8 indexer keys and FP32 scales. The other indexers retain the model
dtype, even when their query projection uses MXFP8 weights. This applies
to both native and ordered decode. Checkpoints without these entries keep
their existing dtype selection.

### Ordered decode

On Ascend 950, set `--additional-config '{"hisparse_ordered_plan":true}'`
alongside the FP8 indexer, `HiSparseConnector` and its `memfabric` transfer
backend. Use 128-token pages, top-k 2048, PCP, DCP and PP size one, and a model
length of at most 1,048,576. Set `hisparse_config.device_buffer_size` to
4096 for one or two verification rows per request, 8192 for three or four,
or 16384 for five to eight. This feature defaults to off.

The FP8 group leader selects positions in order and creates a single
SparseKvPlan for the group. Each layer reads its own compact list of missed
rows through the registered Host mapping. The resolver restores the native
cutoff-tie order before SFA. Prefill, mixed batches, draft layers and BF16
indexers retain their standard selection and residency paths.

Build the plugin's V2 indexer and metadata operator together with the
matching PyTorch extension. Activate the `sparsekvplan` vendor and install
its Python package as described in the
[reproduction guide](../../../../benchmarks/hisparse/README.md).
To compare the FP8 ordered indexer with native A5 QLI V2, run
`python benchmarks/hisparse/benchmark_ordered_qli.py --device 0 --heads 32`.
Use the checkpoint's `index_n_heads` value for `--heads`. The benchmark
checks every row against a CPU reference, including cutoff ties, causal
visibility and padding. It reports NPU graph replay times in microseconds
and exits with an error if any tested shape has higher median latency.
Pass `--eager` to measure the direct calls.

### CPU prefetch

On Ascend 950DT, CPU prefetch can overlap the transfer of missing KV rows
for the next three layers with computation in the current layer. Follow the
[ordered decode](#ordered-decode) setup and rebuild the vLLM Ascend C++
extension to include the native prefetch worker. No separate prefetch library is
required. Enable both options in the same argument.

```bash
--additional-config '{"hisparse_ordered_plan":true,"hisparse_cpu_prefetch":true}'
```

`hisparse_cpu_prefetch` defaults to `false`. Enabling it without
`hisparse_ordered_plan` raises a configuration error. Prefetch applies only
to decode-only batches in ordered groups with one indexer and exactly three
followers. Other groups and batches keep their existing refill path.

The indexer publishes one ticket when its ordered plan is ready and refills
its own Hot rows using MTE. For each follower in order, the CPU gathers
the missing rows, queues a Host-to-device transfer and publishes a completion
word on the transfer stream. The next gather can run during the previous
transfer. Even an empty payload publishes completion.

Each follower waits for its own completion word before reading the HBM
packet. Multi-row decode enqueues the wait and scatter on a side stream
alongside QKV projection. Single-query decode waits on the main stream.
A late transfer delays the consumer. The follower never fetches missing
rows from the Host mirror while waiting. Publishing invalid descriptors or
failing to transfer a required payload terminates the worker process to
avoid serving stale KV. A rank whose imported Host pool lacks a CPU mapping
continues to use the original MTE path without starting a CPU worker.

Equal-sized groups share three HBM packets. Each packet needs 64 header
bytes plus the maximum number of decode query rows times top-k times KV
row bytes, rounded up to a multiple of 64. At 16 query rows, top-k 2048
and 1152 bytes per row, the three packets use 108 MiB plus 192 bytes.
The runtime reserves this space during profiling. With native Host control
mapping the CPU also uses three pinned packets. The descriptor snapshot
path uses one pinned packet and copies the layers sequentially.

#### Fused refill and sparse attention

Rebuild both the extension and the Ascend 950DT custom operators before
enabling the experimental fused path. Use the same build on all ranks.

```bash
--additional-config '{"hisparse_ordered_plan":true,"hisparse_cpu_prefetch":true,"hisparse_packed_sfa":true,"hisparse_fused_refill":true}'
```

`hisparse_packed_sfa` lets SFA read packed BF16 KV directly.
`hisparse_fused_refill` lets the same kernel scatter a completed packet
into the layer's Hot pages before reading them. A device-wide barrier
separates the writes and attention reads. This saves a kernel launch and
moves the scatter from the QKV side stream into the attention critical
path. Benchmark both settings with your workload.

Fusion applies to mapped, uninstrumented decode followers with a shared
selection, 2 to 32 query rows, top-k 2048 and a contiguous physical cache
of 128-row pages with 512 latent and 64 RoPE elements per row. If the cache
view, plan or query shape is incompatible, the follower uses separate
scatter and attention with the same mandatory payload wait. A failed
fused dispatch is fatal because it may already have modified the cache.

#### Fused refill and QKV A

`hisparse_qkv_refill` defaults to `"off"`, which overlaps the separate
Hot refill with the QKV projection. To test projection fusion, rebuild
the Ascend 950DT extension and use the following settings.

```bash
--additional-config '{"hisparse_ordered_plan":true,"hisparse_cpu_prefetch":true,"hisparse_packed_sfa":true,"hisparse_qkv_refill":"projection"}'
```

- `"projection"` keeps dynamic MXFP8 quantization and then waits for the
  follower's HBM packet. A single kernel projects QKV A on the Cube cores,
  writes separate Q and KV outputs, and refills historical Hot slots on
  the vector cores. The kernel uses an extra row-major copy of the MXFP8
  weights and scales, about 15.86 MiB per eligible follower.
- `"split"` keeps the native projection, waits for the same packet, then
  splits the result and refills Hot in a single vector kernel.

Both modes target GLM-5.2 BF16 decode with TP1, 2 to 16 query rows,
a hidden dimension of 6144, a Q rank of 2048 and top-k 2048. They require
mapped CPU prefetch and 128-row Hot pages with 576 elements per row.
Projection fusion requires bias-free MXFP8 with groups of 32. Ineligible
followers, including instrumented copies, retain the separate strict
refill. LoRA and MTP draft layers do not use QKV fusion. The current
token's KV write and SFA remain separate. Use only one of QKV fusion
and `hisparse_fused_refill` in a given run.

### INT8 KV cache

For A2/A3 INT8 C8, use a compatible INT8 KV model and replace the two dtype
options with:

```bash
--kv-cache-dtype int8 \
--attention-config '{"indexer_kv_dtype":"int8","hisparse_config":{"eager_host_mirror":true}}'
```

These options select KV-cache quantization independently of model-weight
quantization; keep the weight-quantization options required by the model.

On A3 with HDK 25.5.1, select MemFabric in the HiSparse connector to provide
AIV Host-memory mapping. The SDK must include the A3 AccOffload extension.
If the extension is missing, source the CANN environment and build it with
`mfcli kernel install --soc-version A3`.

```bash
--kv-transfer-config '{"kv_connector":"HiSparseConnector","kv_role":"kv_both","kv_connector_extra_config":{"host_pool_gib":4,"transfer_backend":"memfabric"}}'
```

For a `MultiConnector` configuration, put `transfer_backend` in the
`HiSparseConnector` child's extra configuration. This setting selects
the private Host allocator. Omitting it uses native ACL Host-memory registration.

For SFA serving with separate Prefill and Decode instances, pair `HiSparseConnector` with `MooncakeConnectorV2` on Decode.
On both endpoints, set `transfer_backend` to `"memfabric"` in the Mooncake connector's
`kv_connector_extra_config`. By default, Decode pulls KV. Set `use_layerwise` to `true`
on both endpoints to push each layer from Prefill as it becomes ready, and use the
[D-first proxy](layerwise_and_sparse_kv_cache_offloading.md#4-start-the-pd-proxy).

### Combining HiSparse with AscendStore

AscendStore saves and restores Host Source and NPU Indexer pages. HiSparse
manages the Host Source, Resident, and Hot buffers.

Use the vLLM Core revision pinned by the matching vLLM Ascend build with
Ascend HiSparse support. Keep the attention options above and pass the following
JSON to `--kv-transfer-config`.

```json
{
  "kv_connector": "MultiConnector",
  "kv_role": "kv_both",
  "kv_connector_extra_config": {
    "connectors": [
      {
        "kv_connector": "HiSparseConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"host_pool_gib": 4}
      },
      {
        "kv_connector": "AscendStoreConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"backend": "memcache", "load_async": true}
      }
    ]
  }
}
```

See [KV Cache Pool](kv_cache_pool_ascend_store.md) for MemCache setup and
[AscendStore settings](#ascendstore-settings) for the required options.
See [Monitoring AscendStore prefix reuse](#monitoring-ascendstore-prefix-reuse)
for the metrics to check after startup.
The Mooncake storage backend for AscendStore is deferred pending a fix for
[PUT timeout data corruption](https://github.com/kvcache-ai/Mooncake/issues/4491).

#### Qualifying direct Mooncake Store transfers over MemFabric

The `mooncake_memfabric` backend registers the CPU address of HiSparse's
mapped Host Source and the device address of the NPU Indexer with the Store.
The Store reads and writes the tensors directly through its own TENT engine.
The private HiSparse mapping stays live through Store teardown. The pool
worker registers complete 2 MiB ranges only when they fit in the underlying
tensor storage. Transfers retain their original addresses and byte lengths.
The live HiSparse connector retains the PUT timeout admission check above.

Run the following check on a dedicated two-host pool with Ascend devices,
the MemFabric Offload and Trans APIs, and a Mooncake build with TENT and
MemFabric support. Use the same TENT settings on the remote holder and
test client. Set `MF_STORE_PROTOCOL` to the transport supported by both
endpoints (`device_rdma` or `device_urma`).

Use MemFabric Trans for the existing HiSparse allocations. If your Mooncake
build supports GVA, leave `transports.memfabric.gva.enabled` unset or false.
GVA publishes whole buffers allocated by its own context.

Mooncake reads the TENT configuration and selects the transport. The example
below routes both Host Source and Indexer transfers exclusively through MemFabric.

```bash
export MC_USE_TENT=1 MF_STORE_PROTOCOL=device_rdma MC_STORE_MEMCPY=0
unset MC_FORCE_TCP
export MC_TENT_CONF='{"transports":{"memfabric":{"enable":true}},"policy":[{"name":"default_memory","segment_type":"memory","transports":["memfabric"]}]}'
```

Start a dedicated master and metadata service as described in [KV Cache
Pool](kv_cache_pool_ascend_store.md). On the remote host, select the NPU
before starting the Store client and contribute a DDR segment. For example,
run the following holder with `METADATA_SERVER` and `MASTER_SERVER` set to
the endpoints from the client configuration:

```python
import os
from threading import Event

import torch
import torch_npu
from mooncake.store import MooncakeDistributedStore
from vllm.utils.network_utils import get_ip

torch.npu.set_device(0)
store = MooncakeDistributedStore()
rc = store.setup(get_ip(), os.environ["METADATA_SERVER"], 1 << 30, 0,
                 "ascend", "", os.environ["MASTER_SERVER"])
if rc != 0:
    raise RuntimeError(f"Remote holder setup failed: {rc}")
try:
    Event().wait()
finally:
    store.close()
```

On the test host, set `MOONCAKE_CONFIG_PATH` to a Mooncake JSON file with
the same master and metadata endpoints, `protocol="ascend"`,
`global_segment_size=0`, and `preferred_segment=false`. From the repository
root run:

```bash
python benchmarks/qualify_hisparse_memfabric.py --isolated-test-pool --device 0
```

The check uses one A5 C8 Host Source object and one scattered Indexer object.
It reads both into distinct offsets, compares every byte, and removes its
private keys on success. Check the transport logs on both hosts for the
MemFabric installation and selected data protocol. Discard the isolated
pool after an unconfirmed operation. This check exercises transfer
correctness. Serving throughput and token latency require a model run.

If the Hub revision resolver is unavailable, pin the checkpoint commit when sharing
a persistent pool. Use a versioned directory when replacing local weights.

#### Request-sharded decode with AscendStore

Use the AscendStore configuration above and set `--prefill-context-parallel-size`
greater than 1.
Run Prefill and Decode on the same node with DCP=1, PP=1, and KVPP disabled.
The `FULL` graph mode is unsupported.
Reuse existing external cache entries with PCP=1, and warm the cache after enabling PCP or changing TP or PCP size.

### Verifying the Feature

Send a request and check the server's metrics endpoint for the HiSparse miss
counter. The counter can stay at zero when selected rows are already on the NPU.

```bash
curl -fsS http://127.0.0.1:8000/metrics | grep '^vllm:hisparse_cache_misses_total'
```

#### Monitoring AscendStore prefix reuse

Check the server's `/metrics` endpoint for
`vllm:external_prefix_cache_hits_total` to track prefix hits in MemCache and
`vllm:ascend_store_load_get_keys_total` to track keys read by AscendStore.
A request served from the local prefix cache may leave both counters unchanged.

## Configuration Parameters

| Parameter | Description |
| --- | --- |
| `hisparse_config` | Enables Core HiSparse for the supported sparse Attention backend. |
| `eager_host_mirror` | Keep `true` for this foundation; Core maintains the Host KV mirror. |
| `host_pool_gib` | Host pool size in GiB. With PCP > 1, budget this amount per worker for the planned context lengths and concurrency. |
| `device_buffer_size` | Per-request Hot capacity in KV rows. It must hold the deduplicated union of rows selected during speculative verification and fit the resolver's on-chip UB budget. |
| `kv_cache_dtype` / `indexer_kv_dtype` | Select Main and Indexer KV formats independently from model-weight quantization. |
| `use_layerwise` (`MooncakeConnectorV2`) | Set in `kv_connector_extra_config` on both Prefill and Decode. With `false` (default), Decode pulls KV from Prefill. With `true`, Prefill pushes each layer's KV to Decode as it becomes ready. |

### AscendStore settings

For whole-block caching in a single Prefill/Decode instance, use the following settings.

| Parameter | Description |
| --- | --- |
| `kv_connector` / `kv_role` | In `--kv-transfer-config`, use `MultiConnector` with one `HiSparseConnector` and one `AscendStoreConnector`. Set `kv_role=kv_both` on the parent and both children. |
| `backend` / `load_async` | In the AscendStore child's `kv_connector_extra_config`, set `backend=memcache` and `load_async=true`. |
| `use_layerwise` / `discard_partial_chunks` | For whole-block caching, set `use_layerwise=false` and `discard_partial_chunks=true` on `AscendStoreConnector`. |
| `protocol` | Set to `host_tcp` in the MemCache local configuration. |
| `hisparse_config.eager_host_mirror` | Set to `true` in `--attention-config`, including for Prefill-only saves. |
| `prefill_context_parallel_size` | Use `1`, or a larger size with the request-sharded decode configuration above. |

To fall back to local computation after an external load fails, set
`kv_load_failure_policy=recompute` in `--kv-transfer-config`.
