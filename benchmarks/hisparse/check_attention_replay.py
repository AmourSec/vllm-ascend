# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Single-NPU, model-free regression for HiSparse attention packing.

Run from the plugin checkout with PYTHONPATH set and CANN custom ops enabled.
Compare direct MTE + main-stream packing against production CPU prefetch
and attention. --expect-main checks a build without side-stream packing.
Use --flat --packed --unmeasured --fused to verify scatter + SFA on the
same Hot cache, including graph replay with changing compact descriptors.
"""

import argparse
import gc
import inspect
import json
import math
from contextlib import ExitStack
from importlib import import_module
from types import SimpleNamespace as NS
from unittest.mock import patch

PAGE, PAGES, TOPK = 128, 8, 2048
LATENT, ROPE, HEADS = 512, 64, 8
WIDTH = LATENT + ROPE
LAYERS = 4


def require_equal(torch, actual, expected, where):
    actual, expected = actual.cpu().contiguous(), expected.cpu().contiguous()
    if not torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)):
        raise AssertionError(f"{where}: byte mismatch {actual.shape} vs {expected.shape}")


def make_impl(cls, layer, caches, slots, workspace, scratch, gamma, pf):
    impl = cls.__new__(cls)
    impl.enable_sparse_sfa_c8 = impl.enable_sparse_sfa_turboquant = impl.pcp_enabled = False
    impl.use_rope = True
    impl._ordered_qli = layer == 0
    impl.topk, impl.kv_lora_rank, impl.qk_rope_head_dim, impl.num_kv_heads = TOPK, LATENT, ROPE, 1
    impl.scale = 1 / math.sqrt(WIDTH)
    impl._kv_staging_capacity = PAGE
    impl._workspace = lambda dtype: workspace
    impl._kv_workspace = lambda dtype: scratch
    impl.kv_a_layernorm = NS(weight=gamma, variance_epsilon=1e-5)
    impl.index_group_index = layer
    ops = NS(prefetch=pf, follower=layer - 1 if layer else None)
    impl.hisparse_cache = NS(
        runtime=NS(cache_ops=ops),
        write_target=lambda count, slot_count: (caches[layer], slots[:count], count),
    )
    return impl


def run_case(torch, rows, arena, args):
    """Replay both paths with changing miss lists, indices, current writes and query lengths."""
    from vllm_ascend.attention.sfa_hisparse import _ATTENTION_CHUNK_ROWS, AscendHiSparseImpl
    from vllm_ascend.hisparse import cache_ops
    from vllm_ascend.hisparse.cpu_prefetch import CpuPrefetch, PrefetchStorage
    from vllm_ascend.hisparse.host_pool import MappedHostTensor
    from vllm_ascend.ops.triton.hisparse_sparse_copy import sparse_copy

    npu = torch.npu
    device = torch.device("npu", npu.current_device())
    bf16 = dict(device=device, dtype=torch.bfloat16)
    i32 = dict(device=device, dtype=torch.int32)
    chunk = _ATTENTION_CHUNK_ROWS
    tail = (rows - 1) % chunk + 1
    workspace = (
        torch.empty((chunk, TOPK, 1, LATENT), **bf16),
        torch.empty((chunk, TOPK, 1, ROPE), **bf16),
        torch.arange(chunk * TOPK // PAGE, **i32).view(chunk, -1),
        torch.arange(TOPK, **i32).view(1, 1, TOPK),
        torch.arange(1, chunk + 1, **i32),
    )
    scratch = (
        torch.empty((1, PAGE, 1, LATENT), **bf16),
        torch.empty((1, PAGE, 1, ROPE), **bf16),
        torch.arange(PAGE, dtype=torch.int64, device=device),
    )
    gamma = torch.ones(LATENT, **bf16)
    cos = torch.ones(rows, 1, 1, ROPE, **bf16)
    sin = torch.zeros_like(cos)
    query = torch.randn(rows, HEADS, LATENT, **bf16)
    qrope = torch.randn(rows, HEADS, ROPE, **bf16)
    values = torch.empty((LAYERS, rows, WIDTH), **bf16)
    slots = torch.empty(rows, dtype=torch.int64, device=device)
    # Non-contiguous row stride, unchanged address across layers and replays.
    physical = torch.empty((rows, TOPK + 7), **i32)[:, :TOPK]
    source = torch.zeros((rows, TOPK), **i32)
    dest = torch.zeros_like(source)
    counts = torch.ones(rows, **i32)
    metadata = NS(
        hisparse_for_capture=True,
        num_actual_tokens=rows,
        num_decode_tokens=rows,
        num_prefills=0,
        query_start_loc=torch.tensor([0, rows], **i32),
    )
    takes_pf = "prefetch" in inspect.signature(AscendHiSparseImpl._attention_physical).parameters
    rng = torch.Generator().manual_seed(2309 + rows)
    hosts = list(arena.unbind())
    side_expected = not args.expect_main and 1 < rows <= chunk
    direct = args.packed and args.flat and side_expected
    with ExitStack() as stack:
        mapping = MappedHostTensor(arena, memfabric_device_ptr=arena._hisparse_registration.address_of(arena))
        stack.callback(mapping.close)
        storage = PrefetchStorage(device, rows, TOPK, WIDTH * 2)
        if storage.native_control is None:
            storage.worker.close()
            raise RuntimeError("Native mapped Host control is required")
        stack.callback(storage.native_control.close)
        pf = CpuPrefetch(storage, measure=not args.unmeasured)
        pf.active = True
        trace = []
        original = cache_ops.pack_attention_rows

        def observe(*pos, **kw):
            trace.append("side" if npu.current_stream() == storage.stream else "main")
            return original(*pos, **kw)

        stack.enter_context(patch.object(cache_ops, "pack_attention_rows", observe))
        fused_hot = []
        if args.fused:
            scatter_sfa = torch.ops._C_ascend.hisparse_scatter_sfa

            def observe_fused(query, hot, *pos, **kw):
                fused_hot.append(hot.data_ptr())
                return scatter_sfa(query, hot, *pos, **kw)

            stack.enter_context(patch.object(torch.ops._C_ascend, "hisparse_scatter_sfa", observe_fused))
            if direct:
                # A separate scatter would mask a missing write in the fused kernel.
                error = AssertionError("Unexpected standalone follower scatter during fused attention")
                stack.enter_context(patch.object(pf, "_scatter", side_effect=error))

        def build(binding):
            backing = torch.empty((PAGES, LAYERS, PAGE, WIDTH), **bf16)
            caches = [backing[:, i] for i in range(LAYERS)]
            views = [backing.view(-1, PAGE, WIDTH)[i:] for i in range(LAYERS)] if args.flat else caches
            impls = [
                make_impl(AscendHiSparseImpl, i, caches, slots, workspace, scratch, gamma, binding)
                for i in range(LAYERS)
            ]
            for impl in impls:
                impl.index_group = NS(physical_kv_cache=lambda index: views[index])
                impl._packed_sfa = args.packed and binding is not None
                impl._fused_refill = args.fused and binding is not None
                impl._defer_refill = False
            if binding is not None:
                for i in range(1, LAYERS):
                    binding.bind(i - 1, mapping, hosts[i], caches[i])
            expected_hot = [v.data_ptr() for v in views[1:]] if binding is not None and args.fused and direct else []

            def forward():
                trace.clear()
                fused_hot.clear()
                backing.fill_(-3)
                if binding is not None:
                    binding.start(source, dest, counts)
                results = []
                for i, impl in enumerate(impls):
                    if binding is None or i == 0:
                        sparse_copy(mapping, hosts[i], caches[i], source, dest, counts)
                    else:
                        impl._stage_refill(binding, i - 1, metadata)
                    rope, latent = impl._exec_kv_local(values[i], cos, sin, (), slots, metadata)
                    if binding is not None and i and not impl._defer_refill:
                        binding.wait(i - 1)
                    kwargs = {"prefetch": binding} if takes_pf else {}
                    output = impl._attention_physical(query, qrope, views[i], physical, **kwargs)
                    # Snapshot before the next layer reuses the workspace.
                    results.append(
                        (
                            output,
                            latent.clone(),
                            rope.clone(),
                            workspace[0][:tail].clone(),
                            workspace[1][:tail].clone(),
                        )
                    )
                expected = ["main"] * (LAYERS * math.ceil(rows / chunk))
                if binding is not None and side_expected:
                    expected = ["main"] if direct else ["main", "side", "side", "side"]
                if trace != expected:
                    raise AssertionError(f"Unexpected pack streams at {rows=}: {trace} vs {expected}")
                if fused_hot != expected_hot:
                    raise AssertionError(f"Unexpected fused Hot targets at {rows=}: {fused_hot} vs {expected_hot}")
                return results

            return forward, backing

        main, reference = build(None)
        candidate, actual = build(pf)
        addresses = [x.data_ptr() for x in (physical, values, slots, source, dest, counts)]

        def update(step):
            # Current writes and refills are disjoint. Both appear in the
            # physical indices alongside duplicates and negative padding.
            current = torch.arange(rows) + (127 if step % 2 == 0 else 255)
            # Exercise a full page boundary, zero-length prefixes and an
            # entirely empty transfer without changing the graph shape.
            sizes = torch.ones(rows, dtype=torch.int32)
            if step % 4 == 1:
                sizes = torch.arange(rows, dtype=torch.int32) % 3
                sizes[0] = 3
            elif step % 4 == 2:
                sizes[0] = PAGE + 1
            elif step % 4 == 3:
                sizes.zero_()
            counts.copy_(sizes)
            base = 511 if step % 2 == 0 else 767
            # Start at the last row of a page, then scatter into nonadjacent
            # slots. The stride is coprime with both available suffix sizes.
            refill = base + torch.arange(sizes.sum().item()) * 17 % (PAGES * PAGE - base)
            src = (torch.arange(refill.numel()) * 13 + 73 * step) % (PAGES * PAGE)
            ids = torch.randint(PAGES * PAGE, (rows, TOPK), generator=rng, dtype=torch.int32)
            ids[:, 3::7] = -1
            ids[:, 0] = ids[:, 2] = current
            ids[:, 1] = -7
            ids[:, 4] = -1
            nonempty = sizes > 0
            ids[nonempty, 4] = refill[(sizes.cumsum(0) - sizes)[nonempty]].int()
            ids[0, 5:] = -1
            if refill.numel():
                ids[0, 5] = refill[-1]
            ids[0, 7:11] = torch.tensor([127, 128, 255, 256])
            # Change lengths and empty rows without changing graph addresses.
            if rows >= 2 and step % 2:
                ids[1].fill_(-1)
            if rows >= 4:
                ids[2, 127 + 2 * (step % 2) :] = -1
            if rows > 2:
                ids[-1].fill_(-1)
            values.copy_(torch.randn(values.shape, generator=rng, dtype=torch.bfloat16))
            physical.copy_(torch.where(ids < 0, ids, ids // PAGE * PAGE * LAYERS + ids % PAGE) if args.flat else ids)
            slots.copy_(current)
            live = torch.arange(TOPK) < sizes[:, None]
            for target, columns in ((source, src), (dest, refill)):
                descriptors = torch.full((rows, TOPK), -1, dtype=torch.int32)
                descriptors[live] = columns.int()
                target.copy_(descriptors)
            if [x.data_ptr() for x in (physical, values, slots, source, dest, counts)] != addresses:
                raise AssertionError("Graph inputs were reallocated")
            return ids, current, refill, src

        def verify(label, data, baseline, observed):
            npu.synchronize()
            storage.worker.drain()
            ids, current, refill, src = data
            require_equal(torch, actual, reference, f"{label} interleaved cache")
            # Independent stable compaction oracle for every packed byte in
            # the final chunk. All chunks are checked through SFA outputs.
            ids = ids[-tail:]
            order = (ids < 0).int().argsort(dim=1, stable=True)
            packed = ids.gather(1, order)
            for i, (base, test) in enumerate(zip(baseline, observed, strict=True)):
                prefix = f"{label} L{i + 1}"
                if direct and i:
                    # Direct followers must leave the leader's scratch unchanged.
                    base = (*base[:3], *baseline[0][3:])
                for key, a, b in zip(("SFA", "latent", "rope", "pack-L", "pack-R"), test, base, strict=True):
                    require_equal(torch, a, b, f"{prefix} {key}")
                output, latent, rope, selected_l, selected_r = test
                if not torch.isfinite(output.cpu()).all() or (rows > 2 and output[-1].cpu().count_nonzero()):
                    raise AssertionError(f"{prefix}: invalid attention output")
                cache = torch.full((PAGES * PAGE, WIDTH), -3, dtype=torch.bfloat16)
                cache[current] = torch.cat((latent.cpu(), rope.cpu()), dim=-1)
                cache[refill] = hosts[i][src]
                require_equal(torch, actual[:, i], cache.view(PAGES, PAGE, WIDTH), f"{prefix} current and refill")
                if direct and i:
                    continue
                wanted = cache[packed.clamp_min(0).long()]
                wanted[packed < 0] = 0
                require_equal(torch, selected_l.squeeze(2), wanted[..., :LATENT], f"{prefix} packed latent")
                require_equal(torch, selected_r.squeeze(2), wanted[..., LATENT:], f"{prefix} packed RoPE")

        for step in range(2):
            data = update(step)
            verify(f"eager {step}", data, main(), candidate())
        graph = npu.NPUGraph()
        stack.callback(graph.reset)
        stack.callback(storage.worker.drain)
        stack.callback(npu.synchronize)
        with npu.graph(graph):
            baseline = main()
            observed = candidate()
        npu.synchronize()
        storage.worker.drain()
        before = [] if args.unmeasured else pf.consumption()
        worker_before = pf.stats()
        total_misses = 0
        for step in range(args.replays):
            data = update(step + 2)
            total_misses += data[2].numel()
            graph.replay()
            verify(f"replay {step}", data, baseline, observed)

        def check_counters(name, previous, current):
            delta = [[b - a for a, b in zip(old, new, strict=True)] for old, new in zip(previous, current, strict=True)]
            if delta != [[args.replays, total_misses, 0]] * (LAYERS - 1):
                raise AssertionError(f"Unexpected {name} counters for {total_misses} misses: {delta}")
            return delta

        worker_delta = check_counters("CPU transfer", worker_before, pf.stats())
        delta = [] if args.unmeasured else check_counters("refill", before, pf.consumption())
        result = dict(
            rows=rows,
            replays=args.replays,
            pack=trace,
            fused_calls_per_graph=len(fused_hot),
            worker_counts=worker_delta,
            follower_counts=delta,
            passed=True,
        )
        print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--flat", action="store_true", help="Read each layer from a different offset in one HMA slab")
    parser.add_argument("--packed", action="store_true", help="Exercise PA_BSND_PACKED on supported cache views")
    parser.add_argument("--rows", nargs="+", type=int, default=[1, 4, 16, 32, 33])
    parser.add_argument("--replays", type=int, default=4)
    parser.add_argument("--expect-main", action="store_true", help="Require main-stream packing even for eligible rows")
    parser.add_argument("--unmeasured", action="store_true", help="Exercise production code without row counters")
    parser.add_argument("--fused", action="store_true", help="Require scatter + SFA fusion on eligible followers")
    args = parser.parse_args()
    if not 1 <= min(args.rows) <= max(args.rows) <= 64 or args.replays < 2:
        parser.error("Use 1 to 64 rows and at least two replays")
    if args.fused and (not (args.flat and args.packed and args.unmeasured) or args.expect_main):
        parser.error("--fused requires --flat --packed --unmeasured and excludes --expect-main")
    import torch
    import torch_npu  # noqa: F401

    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env()
    torch.set_num_threads(1)
    index = torch.npu.current_device()
    free, total = torch.npu.mem_get_info(index)
    if free < 16 << 30:
        raise RuntimeError("Require 16 GiB free on the allocated NPU")
    torch.npu.set_per_process_memory_fraction((8 << 30) / total, index)
    import_module("vllm_ascend.vllm_ascend_C")
    from vllm_ascend.attention.sfa_hisparse import _ATTENTION_CHUNK_ROWS
    from vllm_ascend.hisparse.host_pool import allocate_mapped_host

    if args.fused and not any(1 < rows <= _ATTENTION_CHUNK_ROWS for rows in args.rows):
        parser.error(f"--fused needs at least one eligible shape in [2, {_ATTENTION_CHUNK_ROWS}]")
    torch.manual_seed(144)
    with torch.inference_mode():
        arena = allocate_mapped_host((LAYERS, PAGES * PAGE, WIDTH), torch.bfloat16, memfabric=True)
        try:
            arena.normal_(generator=torch.Generator().manual_seed(294))
            for rows in args.rows:
                run_case(torch, rows, arena, args)
                gc.collect()
                torch.npu.empty_cache()
        finally:
            torch.npu.synchronize()
            arena._hisparse_registration.close()


if __name__ == "__main__":
    main()
