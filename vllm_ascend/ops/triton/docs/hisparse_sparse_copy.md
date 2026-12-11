# HiSparse ordered-plan sparse copy

## Description

- The **function** refills compact misses in the packed HiSparse Hot cache directly
  from a MemFabric mapping of the layer's Host mirror. Each copy preserves every
  byte of a complete KV row.
- The **address formula** for Host row `s`, Hot row `d`, row width `W` bytes, page size
  `P` rows and physical page stride `S` bytes copies `W` bytes from
  `mapped_base + s * W` to `hot_base + (d // P) * S + (d % P) * W`.
- The **algorithm** assigns each team of vector cores up to eight query rows.
  Within each team, the programs distribute the concatenation of all live
  descriptor prefixes round-robin. Every program subtracts the current prefix
  length from its next column before advancing to the next query. This lets a
  union plan spill across rows and shares the work when most rows have only a
  few misses. Each program issues a contiguous mapped load and a Hot store per
  valid descriptor. It builds no intermediate HBM payload or address array.
- **Supported modes** include eager execution and ACL graph replay on Ascend 950
  with MemFabric host mapping. Other configurations retain the existing HiSparse gather.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `host_mapping` | Input | Live MemFabric mapping on the current NPU | `MappedHostTensor` | Device virtual address with view offset |
| `host_cache` | Input | Source KV mirror for one layer | Packed payload | Contiguous CPU `[host_rows, width]` |
| `hot_cache` | Input/Output | Writes only the selected rows | Packed payload | NPU `[pages, P, width]`, dense rows and optional gaps between pages |
| `miss_host_rows` | Input | Physical Host row IDs after page translation | INT32 | Contiguous NPU `[Q, K]` |
| `miss_hot_rows` | Input | Physical Hot row IDs before adding page gaps | INT32 | Contiguous NPU `[Q, K]` |
| `miss_counts` | Input | Length of each live descriptor prefix | INT32 | Contiguous NPU `[Q]` |

## Constraints

- Host and Hot row widths in bytes must match. Supported rows contain 512 or
  576 BF16 elements, or 656 bytes of packed C8 data. The operator treats all
  three layouts as opaque bytes. Both row capacities and `Q * K` must fit INT32.
- A plan must provide unique live Hot destinations. Miss counts are clamped to
  `[0, K]`. Entries outside the live prefixes remain unread. Negative IDs and
  out-of-range Hot IDs skip the write. A nonnegative Host ID above capacity
  writes zeros, matching the existing compact refill contract.
- The HiSparse runtime owns the mapping, buffers and stream dependencies. It
  must finish the corresponding Host writes before issuing the copy, wait for
  the copy before attention, and destroy graphs before releasing the mapping.
- The launch specializes on the packed byte width and its power-of-two tile.
  The warmup registry and the runtime share the same launcher. Capacities,
  counts, addresses and page geometry can vary without recompiling the kernel
  when their scalar types stay the same.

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

```bash
python -m pytest -q tests/ut/model_executor/warmup/test_hisparse_sparse_copy.py
python -m pytest -q tests/ut/distributed/kv_transfer/test_hisparse_foundation_cpu.py -k 'memfabric or mapped_addresses'
python -m pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hisparse_sparse_copy.py
python benchmarks/hisparse/benchmark_sparse_copy.py --device 0 --rows 1 8 32
```

## Example

```python
from vllm_ascend.ops.triton.hisparse_sparse_copy import sparse_copy

sparse_copy(runtime.cache_ops.host_mapping, runtime.host_cache, runtime.hot.cache, src, dst, counts)
```
