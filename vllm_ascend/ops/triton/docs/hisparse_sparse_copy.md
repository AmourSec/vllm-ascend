# HiSparse ordered-plan sparse copy

## Description

- The **functions** refill compact misses in the packed HiSparse Hot cache.
  `sparse_copy` reads the layer's Host mirror through a MemFabric mapping.
  Production CPU-prefetched followers use `scatter_required` after a stream
  wait on their own HBM completion word. The launch passes a zero Host
  address and omits the status pointer. This specialization reads payloads
  exclusively from staging. A packet must hold all query rows times top-k.
  The following diagnostic interfaces retain their original behavior.
  `scatter_prefetched` reads a compact HBM payload after the CPU publishes it
  and uses the same mapped Host source as a fallback. `scatter_opportunistic`
  samples the CPU completion word independently on each vector core within
  the copy kernel. Each copy preserves every byte of a complete KV row.
- The **address formula** for Host row `s`, Hot row `d`, row width `W` bytes, page size
  `P` rows and physical page stride `S` bytes copies `W` bytes from
  `mapped_base + s * W` to `hot_base + (d // P) * S + (d % P) * W`.
- The **staged address** for column `c` of query `q` is
  `staging_base + 64 + (sum(live[:q]) + c) * W`, where
  `live[i] = min(K, max(0, counts[i]))`. Only columns below `live[q]`
  participate. All functions use the same HMA destination formula.
- Three followers can share one opportunistic packet. For packed ordinal
  `j = sum(live[:q]) + c`, follower `packet_layer` reads
  `staging_base + 64 + (3 * j + packet_layer) * W`. Each group of three
  complete payloads consumes one ordinal. A partial group at the end
  falls back to Host for every follower. All followers use the same
  completion word and reservation control.
- The **direct copy algorithm** assigns each team of vector cores up to eight query rows.
  Within each team, the programs distribute the concatenation of all live
  descriptor prefixes round-robin. Every program subtracts the current prefix
  length from its next column before advancing to the next query. This lets a
  union plan spill across rows and shares the work when most rows have only a
  few misses. Each program issues a contiguous mapped load and a Hot store per
  valid descriptor. It builds no intermediate HBM payload or address array.
- A mapped-prefetch leader passes `signal=(control, mailbox_dva)` to
  `sparse_copy` after its ordered plan publishes all mapped counts and
  source prefixes on the same stream. At the start of the refill, core
  zero of the first team checks the reservation. On success it writes
  `control[0]` as one aligned UINT64 mailbox message, including for a
  zero-miss plan. A busy reservation leaves the mailbox intact.
- The **prefetched copy algorithm** assigns the entire batch to one team.
  Core `i` starts at packed row `i` and advances by the number of cores for
  each descriptor, including skipped IDs. This running position spans all
  query rows, including boundaries at multiples of eight. Each program
  reads the device status once per launch. A single kernel handles success
  and fallback during graph replay without a CPU readback or prefix table.
- In **opportunistic mode**, each vector core samples byte 32 of the packet
  as an aligned INT64 completion word. An active reservation and value 1
  allow that core to use staging. Value 0 (pending), value 2 (failed), and
  an inactive reservation select Host. If the CPU finishes during the
  launch, different cores can use different sources. The reserved snapshot
  and the layer's Host mirror must describe identical KV bytes through the
  end of scatter. The next reservation may reuse the packet only after
  the preceding scatter has finished reading it.
- **Supported modes** include eager execution and ACL graph replay on Ascend 950
  with MemFabric host mapping. Other configurations retain the existing HiSparse gather.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `staging` | Input | A 64-byte header followed by tightly packed KV rows | UINT8 | Contiguous NPU vector, INT32-aligned for status and INT64-aligned for opportunistic refill |
| `control` | Input | Reservation control from `reserve_prefetch` for the current step | INT64 | Contiguous NPU `[3]` |
| `signal` | Input | Optional leader reservation control and registered device address of its CPU mailbox | Tensor and integer | NPU INT64 `[3]` and UINT64-aligned DVA |
| `totals` | Input/Output | Optional cumulative counters for staged refill, initialized to zero once | INT64 | Contiguous NPU `[vector_cores, 3]` owned by this layer |
| `packet_layer` | Attribute | Follower index in a shared three-layer packet. Omit it for single-layer staging | Python integer or `None` | 0, 1 or 2 |
| `host_mapping` / `mapping` | Input | Live MemFabric mapping on the current NPU | `MappedHostTensor` | Device virtual address with view offset |
| `host_cache` | Input | Source KV mirror for one layer | Packed payload | Contiguous CPU `[host_rows, width]` |
| `hot_cache` | Input/Output | Writes only the selected rows | Packed payload | NPU `[pages, P, width]`, dense rows and optional gaps between pages |
| `miss_host_rows` / `source` | Input | Physical Host row IDs after page translation | INT32 | Contiguous NPU `[Q, K]` |
| `miss_hot_rows` / `destination` | Input | Physical Hot row IDs before adding page gaps | INT32 | Contiguous NPU `[Q, K]` |
| `miss_counts` / `counts` | Input | Length of each live descriptor prefix | INT32 | Contiguous NPU `[Q]` |

## Constraints

- Host and Hot row widths in bytes must match. Supported rows contain 512 or
  576 BF16 elements, or 656 bytes of packed C8 data. The operator treats all
  three layouts as opaque bytes. Both row capacities and `Q * K` must fit INT32.
- A plan must provide unique live Hot destinations. Miss counts are clamped to
  `[0, K]`. Entries outside the live prefixes remain unread. Negative IDs and
  out-of-range Hot IDs skip the write. A nonnegative Host ID above capacity
  writes zeros, matching the existing compact refill contract.
- For `scatter_prefetched` the first four staging bytes hold an INT32 status.
  An optional INT32 scalar `status` overrides the header. Zero means the complete
  payload for this plan is ready. Any other value, including pending, failed
  or oversized transfers, selects mapped Host for the entire launch. The CPU
  must publish a nonzero status for an incomplete transfer, including when
  reusing a buffer from an earlier successful replay. The producer and launch
  must be ordered so the status and payload stay stable throughout scatter.
  The kernel also bounds each staged read by the number of complete rows
  that fit after the header. Rows beyond that capacity always use Host.
- Passing `totals` to `scatter_opportunistic` enables per-core accounting
  in the same launch. After the stream completes, `totals.sum(dim=0)`
  gives the number of calls, rows read from staging, and rows read from
  Host. Core zero records the call even for a plan with no live misses.
  Invalid destinations, skipped negative IDs, and out-of-range sources
  filled with zeros contribute no transferred rows. Serialize launches
  sharing a layer's counters. Omitting `totals` compiles out the counters.
- The HiSparse runtime owns the mapping, buffers and stream dependencies. It
  must finish the corresponding Host writes before issuing the copy, wait for
  the copy before attention, and destroy graphs before releasing the mapping.
- The launch specializes on the packed byte width and copy mode. Direct
  mode omits the status load and packed row counter. With CPU prefetch
  disabled, warmup compiles the three direct widths. Enabling
  `hisparse_cpu_prefetch` additionally warms the signaling leader and the
  fast and measured variants of required scatter. Capacities,
  counts, addresses and page geometry can vary without recompiling the
  kernel when their scalar types stay the same.

## Origin and Differences

The [A5 offload example](https://github.com/liser0019/vllmascend_sep_fif/blob/fix/simtv3-cann92-build/vllm_ascend/distributed/kv_transfer/sparse_kv_offload/sparse_kv_offload_manager.py)
shows how to obtain a device address with MemFabric `get_dva`. This implementation
uses the existing HiSparse arena and mapping lifetime. The copy kernel consumes
HiSparse physical descriptors and honors the packed Hot layout, including
layer offsets and HMA page strides.

## Test Cases

Run the CPU contract tests and the Ascend 950 operator test in their respective
environments. The device test compares the entire two-layer slab byte for byte
against CPU indexing. It covers changes to the plan during graph replay,
out-of-range row IDs, empty plans, uneven counts and a partial final tile.
The staging test changes the 17 live prefixes and the status across replays.
Every staged byte differs from its Host counterpart so the test detects
either a wrong source or a misplaced row.

```bash
python -m pytest -q tests/ut/model_executor/warmup/test_hisparse_sparse_copy.py
python -m pytest -q tests/ut/distributed/kv_transfer/test_hisparse_foundation_cpu.py -k 'memfabric or mapped_addresses'
python -m pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hisparse_sparse_copy.py
python benchmarks/hisparse/benchmark_sparse_copy.py --device 0 --rows 1 8 32
```

## Example

```python
from vllm_ascend.ops.triton.hisparse_sparse_copy import scatter_prefetched, sparse_copy

args = (runtime.cache_ops.host_mapping, runtime.host_cache, runtime.hot.cache, src, dst, counts)
if staging is None:
    sparse_copy(*args)
else:
    scatter_prefetched(staging, *args)
```
