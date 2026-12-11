# HiSparse ordered Top-K planning

## Description

- The [OrderedPlan.resolve](../../../hisparse/ordered_plan.py) **function** runs two
  Triton adapters around the Ascend 950 SparseKvPlan operator. One index-group
  leader resolves all selected tokens for the request's decode or verification
  rows together. The group shares the resulting attention indices and refill
  descriptors. Each layer copies its own KV payload with
  [sparse_copy](hisparse_sparse_copy.md).
- The **address formula** uses the logical token ID. For a nonnegative QLI index
  `x`, this ID is
  `t = x & 0x3fffffff`. Bit 30 marks a selected score equal to the Top-K
  cutoff. An unset bit designates a score above the cutoff. Negative indices
  are invalid. With page size `P = 128`, a page table maps a token or slot
  `t` to row `p = table[row, t // P] * P + t % P`. SFA reads that row at
  `(p // P) * attention_stride + p % P`, including gaps between HMA pages.
- The **algorithm** expects increasing logical token IDs after removing the
  tag. `_prepare` first resolves the current verification span from the
  actual KV write slots. It routes older Resident tokens directly to device
  rows, stably packs the remaining valid Host tokens for SparseKvPlan, and
  saves each column's route. It validates retained logical tokens against
  the current Host page table and Core's physical tags, then imports the
  state's LRU permutation. SparseKvPlan protects the union of the request's
  selected Host tokens and assigns slots to misses. `_publish` translates
  slots through the Hot table, exports the updated state, and builds the
  per-row miss prefixes and SFA indices.
- **Supported modes** include eager execution and ACL graph replay for
  eligible FP8 indexer groups on Ascend 950. Target verification supports
  uneven query lengths. Mixed prefill batches and draft-model indexers keep
  the native resolver.

## Parameters

The public call takes `starts`, the HiSparse resolver arguments in `args`,
`attention_stride`, an optional pair `current_kv=(seq_lens, slot_mapping)`
and the optional keyword argument `prefetch_plan`.
Ordered target decode always supplies this pair. Standalone calls without
it use the Resident page table for all tokens. All tensors below reside on the same NPU except
the CPU Host cache. Let `R` be the request count, `S` the number of state
slots, `Q` the number of input rows including graph padding, `K = 2048`,
`W` the maximum rows per request and `C` the Hot capacity per state.

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `starts` | Input | Cumulative query offsets starting at zero | INT32 | Contiguous `[R + 1]` |
| `seq_lens` | Input | Live sequence lengths including this verification span | INT32 | Contiguous `[R]` |
| `slot_mapping` | Input | Resident row IDs used by the KV writer | INT32 or INT64 | Contiguous, at least `Q` elements |
| `global_indices` | Input | Causally valid ordered QLI indices with optional tie tags and trailing `-1` | INT32 | `[Q, K]`, dense columns |
| `num_valid_rows` | Input | Device limit excluding padded rows | INT32 | One element |
| `request_ids` | Input | Request for each input row | INT32 | `[Q]` |
| `request_state_indices` | Input | Request to persistent state, with `-1` for inactive requests | INT32 | At least `R` elements |
| `source_block_table`, `hot_block_table` | Input | Host token and Hot slot pages indexed by request | INT32 | Two dimensions, dense columns |
| `resident_block_table` | Input | Resident token pages indexed by persistent state | INT32 | Two dimensions, dense columns |
| `host_cache`, `hot_cache` | Input | Cache geometry only | Packed KV | CPU `[rows, width]` and NPU `[pages, P, width]` |
| `source_block_size`, `resident_block_size` | Attribute | Tokens per page | Integer | Both 128 |
| `attention_stride` | Attribute | Physical page stride in token rows, defaults to `args["attention_block_stride"]` | Integer | At least 128 |
| `device_global_indices`, `lru_slots` | Input/Output | Physical Host tags and LRU slot permutation by state | INT32, INT16 | Contiguous `[S, C]` |
| `hot_indices` | Output | Physical rows in original QLI column order, retaining holes | INT32 | Contiguous `[Q, K]` |
| `attention_indices` | Output | Stride-adjusted SFA rows in native score-group order | INT32 | `[Q, K]`, dense columns |
| `swap_host_physical_rows`, `swap_device_physical_rows` | Output | Compact Host and Hot row pairs before HMA stride conversion | INT32 | Contiguous `[Q, K]` |
| `swap_counts` | Output | Number of live pairs in each row | INT32 | Contiguous `[Q]` |
| `stats` | Input/Output | Accumulates Host references served without refill and unique misses | INT64 | Contiguous `[2]` |

## Constraints

- For a request with valid flattened query rows `[a, b)`, the first new
  position is `p = seq_lens[r] - (b - a)`. Query lane `j` can use
  `slot_mapping[a + t - p]` for `p <= t <= p + j`. Future positions and
  invalid write slots produce holes. No token at or after `p` enters the
  plan, even if its Host page exists. Slot IDs can jump at page boundaries.
  Use the device row bound to exclude padding and recompute `p` on every
  replay after speculative rollback. Core mirrors the same Resident rows
  to each layer's Host cache according to its existing D2H policy.

- Set `C` to 4096 for `W` of 1 or 2, 8192 for 3 or 4, and 16384 for
  5 through 8. Logical IDs must be below `2**20`. Each active request
  owns a distinct state and at most `W` consecutive query rows. Pass
  `valid_counts=None`. Host and Resident page zero denote absence.
  Hot page zero is valid.
- Keep the tagged QLI input alive through publication. Only the adapter
  consumes bit 30. The plan receives raw logical IDs so tags can change
  across steps without affecting cache identity. For SFA, valid above-cutoff
  entries precede valid ties. Each group retains its input order, and every
  hole moves to the end as `-1`. Untagged rows retain their valid input
  order. A negative plan status masks the affected request and prevents
  publishing its state.
- Allocate the workspace once per group before capture. Run preparation,
  planning and publication on the group's copy stream after QLI completes.
  Keep bindings and buffers alive through graph destruction. The runtime
  orders each layer's refill before its attention read.

## Origin and Differences

When a page table holds fewer than 2048 tokens in total per request,
`short_ordered_indices` emits the full causal prefix directly. It reads
the cumulative query ends and live key lengths on device, including
zero-width requests, and writes `-1` after each prefix. Exactly 2048
tokens can have a cutoff tie and still use the full QLI kernel.

These Ascend adapters connect the [ordered QLI selector](../../../hisparse/ordered_qli.py)
and the external SparseKvPlan ABI to vLLM's paged HiSparse caches. The plan
uses `R * W` fixed rows. Live device boundaries determine which rows carry
queries and which contain only padding.

`_publish` uses a one-dimensional grid of `Q + 1 + R * (C // 1024)` programs.
The first `Q` publish query rows. One program reduces the reference and
miss counts into the two 64-bit counters. Each remaining program publishes one
1024-slot state tile. With eight queries per request and 16384 slots this
requires 24 programs per request plus the one counter reduction. A rectangular launch covering all 17
tasks for each query would schedule 136. The row program uses a single
inclusive scan with weights 65536 for above-cutoff entries, 1 for ties and
0 for holes. The high and low 16 bits give the two prefix counts because
each row has at most 2048 selections.

The kernels specialize on `W`, `C`, `K`, page size and the presence and
dtype of Resident write slots. A single-row request broadcasts one slot,
while verification gathers from the live slot mapping. Row counts and
state counts use `do_not_specialize`. Publication also suppresses alignment
specialization on output views sliced for speculative steps.

## Test Cases

Install the SparseKvPlan vendor library and its `cann_ops_transformer_sparsekvplan`
wheel on Ascend 950. The single-card test compares all integer outputs with
an independent CPU reference exactly. It covers tagged and untagged inputs,
variable widths, shuffled pages, request reordering, cold and warm steps,
invalidation, missing pages, HMA strides and ACL graph replay. The current
KV cases also cover stale Resident pages, a partially accepted crossing
of a page boundary, overwritten lanes and valid-looking padded slots.

```bash
python -m pytest -sv tests/e2e/nightly/single_node/ops/singlecard_ops/triton/test_hisparse_ordered_plan.py
```

## Example

For a row containing `[2 | (1 << 30), 4, 6 | (1 << 30), 8, -1, ...]`,
the planner sees `[2, 4, 6, 8]` when all four tokens require Host lookup.
The SFA indices refer to tokens `[4, 8, 2, 6]`. If token 6 is unavailable,
the SFA sequence becomes `[4, 8, 2, -1, ...]`.

```python
from vllm_ascend.hisparse.ordered_plan import OrderedPlan

plan = OrderedPlan(requests=3, capacity=8192, max_union_rows=4 * 2048, device=device)
plan.resolve(starts, args, attention_stride=256, current_kv=(seq_lens, slot_mapping))
```

## CPU prefetch reservation and selection

An ordered leader can pass
`prefetch_plan=(packets, control, ticket_id, count_dva, source_dva)` to
`resolve`. The three packet arguments and control belong to the same worker as the
two mapped descriptor addresses. In `_prepare`, request zero, tile zero
attempts the reservation before SparseKvPlan runs. After SparseKvPlan,
each `_publish` query program also writes its existing miss count and
live physical Host IDs to the registered addresses if the reservation
succeeded. Padded query rows write count zero. IDs beyond each row's live
prefix and descriptors of a busy reservation retain their previous values.

Next, on the same stream, call the leader's
[`sparse_copy(..., signal=(control, mailbox_dva))`](hisparse_sparse_copy.md).
One core stores the complete 64-bit message after all descriptor programs
have finished, including when every miss count is zero. A busy reservation
preserves the existing mailbox. These operations use the existing
preparation, publication and leader-refill launches. With
`prefetch_plan=None` the adapters compile out reservation and mapped stores.

`reserve_prefetch` takes contiguous INT32 source rows `[Q, K]` and counts
`[Q]`, persistent NPU snapshots with the same row layout, three UINT8
staging packets, an INT64 control tensor `[3]` and a positive 32-bit
ticket. Each packet starts with a 64-byte header. Its aligned UINT64
completion word is at byte 32. A zero word means pending, 1 means the CPU
successfully published the payload and 2 means the transfer failed.
Initialize control and the headers to zero before the first use.

On the current stream, one program checks whether this is the first
reservation or the worker has finished its third packet. On success it
clears all three ready flags, advances the epoch, and writes
`(epoch << 32) | ticket` to `control[0]`. It sets `control[1]` to 1
when it acquires the batch and 0 when the previous batch is still busy.
The latter case preserves its message, packet headers and snapshots.
A successful snapshot reservation also stores its ticket in `control[2]`.
A second kernel copies the new counts and each row's live source prefix
only for a successful reservation. The caller copies `control[2:3]` to
the snapshot worker's mailbox after these descriptor writes.

`reserve_prefetch_mapped(source, counts, packets, control, mailbox_dva,
count_dva, source_dva, ticket_id)` publishes directly through three
registered device virtual addresses when the caller already has a plan.
The CPU owner retains an aligned
UINT64 mailbox, INT32 counts `[Q]`, and contiguous INT32 IDs `[Q, K]`.
An AIV uses the mapped device addresses, while the CPU observer reads its
original Host storage. For up to four rows, one program reserves staging
and stores each count and live prefix. Larger batches reserve first and
then run one descriptor program per row. A separate single-program launch
on the same stream publishes the complete 64-bit epoch and ticket after
the descriptor kernel. A busy reservation leaves all three mapped
destinations intact. Mapped publication preserves the snapshot worker's
ticket in `control[2]`.

The optional keyword arguments `compile_mode` and `cache_modifier`
select the same descriptor and ticket store modes exercised by the
visibility probe. Their defaults use the backend compiler and cache
policy. The runtime must establish AIV write support and CPU visibility
for the registered allocation and selected modes before binding the
worker, and retain the allocation through graph and worker retirement.

`select_prefetch_packet(packet, control, choice, totals, counts)` runs
one program on the consuming stream before each follower's scatter. The
worker publishes the completion word after its data transfer. The selector
observes that word once and writes INT32 `choice=0` only for an active
reservation with completion value 1. Otherwise it writes `choice=1` for MTE. Every scatter
program uses that same choice even if the worker finishes during scatter.
`totals[0]` counts selection calls. `totals[1]` and `totals[2]` count
rows served by staging and MTE respectively. All counters are INT64.
The counts reduction excludes padded elements past the current tensor extent.
Serialize access to shared
control, choices and counters across consuming layers and successive steps.

In the interleaved layout the three packet arguments alias one allocation. One completion word then guards all three followers.
