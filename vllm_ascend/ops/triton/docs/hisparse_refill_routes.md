# HiSparse refill routes

## Description

`prepare_refill_routes` matches the ordered physical SFA selections of a
decode group to rows in its compact CPU refill packets. A group can build
the routes once and share them across followers with the same plan and
page layout. The first follower runs both Triton kernels on its refill
stream alongside QKV. The consumer stream waits for that work before
using the routes. An isolated caller can omit the stream and run both
kernels on the current stream. Eager and ACL graph execution use the same
device-side checks on Ascend 950.

1. The index kernel computes `live[i] = min(2048, max(0, counts[i]))`.
   Column `j < live[i]` has packet ordinal `d = sum(live[:i]) + j`. For
   logical Hot slot `s`, it records `reverse[s] = d` and sets the physical
   destination to `(s // 128) * stride_rows + s % 128`. It initializes
   every owner to `INT32_MAX`.
2. The route kernel maps each valid physical selection back to its logical
   Hot slot, skipping HMA page gaps. The temporary reverse map is uninitialized.
   A candidate must satisfy `0 <= d < sum(live)` and have the same physical
   destination in the current table. These checks reject stale entries on
   graph replay. For each match the kernel emits `-2 - d` and atomically
   minimizes the owner over all matching positions `i * 2048 + j`.

The builder reads no KV data and requires no host synchronization. Before
consuming the routes, each follower must wait for its own CPU transfer.
Every matching selection reads staging. Only the owner writes that row to
Hot. The fused SFA operator must also copy any valid destination whose
owner remains `INT32_MAX`, even when no query selected it.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `ordered` | Input | Physical row IDs in SFA order | INT32 | Contiguous NPU `[M, 2048]` |
| `lengths` | Input | Valid selection prefix per query | INT32 | Contiguous NPU `[M]` |
| `destinations` | Input | Logical Hot slots in CPU packet order | INT32 | Contiguous NPU `[M, 2048]` |
| `counts` | Input | Live packet descriptors per query | INT32 | Contiguous NPU `[M]` |
| `capacity` | Attribute | Span through the last Hot page in rows, including internal gaps | Python integer | Scalar |
| `stride_rows` | Attribute | Distance between consecutive Hot pages in rows | Python integer | Scalar |
| `stream` | Attribute | Optional NPU stream for asynchronous preparation | Stream or None | Keyword only |
| `routes` | Output | Physical row, encoded packet ordinal or padding | INT32 | Contiguous NPU `[M, 2048]` |
| `table` | Output | Physical destinations followed by owners | INT32 | Contiguous NPU `[M, 4096]` |

## Constraints

- All tensors share one NPU. The number of queries satisfies `1 <= M <= 32`.
  Both scalar attributes must be positive multiples of 128 that fit INT32.
- Live valid destinations must be unique across the group. Invalid slots
  consume their packet ordinal and have destination `-1`. The unused
  destination suffix is also `-1`. Read the table as `table.view(2, -1)`
  with two contiguous halves of `M * 2048` entries each.
- Selections outside the valid prefix or outside `[0, capacity)` become
  `-1`. A row with length one and first selection `-1` remains empty.
  Unmatched valid selections retain their physical IDs, including Resident
  rows in page gaps. Multiple queries may select the same Hot row.
- `register_refill_routes_warmup` enables one 512-column specialization per
  kernel when `hisparse_fused_refill` is true. Row count, page stride,
  capacity and pointer alignment do not require separate warmup variants.

## Origin and Differences

The builder joins the [ordered HiSparse plan](hisparse_plan.md) with the
compact packet order used by [sparse copy](hisparse_sparse_copy.md). It
preserves query order and leaves all cache writes to the fused SFA operator.

## Test Cases

The checker compares both integer outputs with the CPU implementation
`reference_routes` and compares the entire Hot allocation and attention
output byte for byte against separate scatter and SFA. It exercises empty,
uneven, shared, unselected and full plans. Omit `--check-only` to time
route preparation and attention separately and together.

```bash
python benchmarks/hisparse/benchmark_scatter_sfa.py --rows 4 8 16 --heads 64 128 --stride-rows 512 --misses 0 1 71 2048 --check-only
```

## Example

```python
from vllm_ascend.ops.triton.hisparse_refill_routes import prepare_refill_routes

routes, table = prepare_refill_routes(ordered, lengths, destinations, counts, capacity, stride_rows)
physical_destinations, owners = table.view(2, -1).unbind()
```
