# HiSparse QKV A split and Hot refill

## Description

`split_and_scatter` materializes the two GLM-5.2 QKV A output slices and
refills historical Hot rows in one vector kernel. The input projection has
already run. The caller waits on the follower's HBM completion word before
launching the kernel. Every payload read comes from that completed packet.

The first `min(M, max(1, cores // 16))` vector cores split the projection by
row, writing `q_c = qkv[:, :2048]` and `kv_no_split = qkv[:, 2048:]` into
separate contiguous outputs. The remaining cores take turns copying rows
from the concatenation of all live prefixes. The packet row for query `i`
and column `j` is `sum(live[:i]) + j`, where
`live[i] = min(2048, max(0, counts[i]))` and `0 <= j < live[i]`. For a
destination slot `d`, the offset from the Hot view's base in BF16 elements
is `(d // 128) * hot.stride(0) + (d % 128) * 576`.

The split path supports eager execution and ACL graph replay on Ascend 950.

## Parameters

| Parameter | Input/Output/Attribute | Description | Data type | Data format |
| --- | --- | --- | --- | --- |
| `qkv` | Input | Dense QKV A projection | BF16 | Contiguous NPU `[M, 2624]` |
| `payload` | Input | Compact follower packet after its 64-byte header | BF16 | Contiguous NPU `[capacity, 1, 1, 576]` |
| `hot` | Input/Output | Selected historical rows are updated in place | BF16 | NPU `[pages, 128, 576]`, dense within each page |
| `destination` | Input | Logical Hot slots before adding page gaps | INT32 | Contiguous NPU `[M, 2048]` |
| `counts` | Input | Number of live descriptors per query | INT32 | Contiguous NPU `[M]` |
| `q_rank` | Attribute | Query width | Python integer | 2048 |
| `q_c` | Output | Query projection | BF16 | Contiguous NPU `[M, 2048]` |
| `kv_no_split` | Output | Current KV projection | BF16 | Contiguous NPU `[M, 576]` |

## Constraints

- All tensors share an NPU with at least two vector cores. Hot storage must
  be disjoint from the inputs. Its pages can have gaps for other HMA layers.
- `M` must be positive. The projection size and Hot row count must fit INT32.
  Each staging buffer must hold at least `M * 2048` complete rows.
- Live destination slots must be unique. Negative and out-of-range slots
  consume one packet row and skip the write. Entries outside live prefixes
  remain unread. Empty plans still produce both projection outputs.
- The runtime keeps the plan and packet stable until the kernel completes,
  and orders subsequent consumers of Hot and the outputs after that launch.
  Set `hisparse_qkv_refill` to `split` to enable warmup for this specialization.

## Origin and Differences

The ordinal and page calculations follow
[`scatter_required`](hisparse_sparse_copy.md). The split variant reserves
part of the vector cores for the projection slices and consumes the BF16
payload view directly. It has no Host pointer or fallback path.

## Test Cases

The Ascend 950 checker varies plans, packet contents and projection inputs
at fixed addresses. It compares Q, KV and the entire physical Hot allocation
byte for byte, including guard pages and HMA gaps. It covers empty, uneven
and full plans in eager execution and graph replay.

```bash
python benchmarks/hisparse/check_qkv_refill.py --mode split --rows 4 8 16 --stride-rows 512
python benchmarks/hisparse/check_qkv_refill.py --mode split --rows 4 8 16 --stride-rows 128
```

## Example

```python
from vllm_ascend.ops.triton.hisparse_qkv_split import split_and_scatter

# The stream has already waited for the CPU transfer of this follower.
payload = staging[64:].view(torch.bfloat16).view(-1, 1, 1, 576)
q_c, kv_no_split = split_and_scatter(qkv, payload, hot, destination, counts, 2048)
```
