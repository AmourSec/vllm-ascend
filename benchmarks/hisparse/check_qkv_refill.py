# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Check HiSparse QKV refill on Ascend 950 with synthetic, already-published packets.

Each graph replay updates the inputs at fixed addresses. Compare Q and KV
with a dense split and check every byte of Hot, including guards and HMA gaps.
The projection reference uses the native MXFP8 quantized matmul.
"""

import argparse
import gc
import json
from importlib import import_module

PAGE, K, W, RANK, HIDDEN = 128, 2048, 576, 2048, 6144
GIB = 1 << 30


def report(**record):
    print(json.dumps(record, allow_nan=False), flush=True)


def check_memory(npu):
    free, total = npu.mem_get_info(npu.current_device())
    if free < 8 * GIB:
        raise RuntimeError(f"Need 8 GiB free before this small synthetic check, got {free} bytes")
    return free, total


def make_projection(torch, torch_npu, rows, device, rng, packet):
    def quantize(n):
        data = torch.randn((n, HIDDEN), generator=rng, dtype=torch.bfloat16).to(device)
        value, scale = torch_npu.npu_dynamic_mx_quant(data, dst_type=torch.float8_e4m3fn)
        return value.contiguous(), scale.contiguous().view(torch.uint8).view(n, HIDDEN // 64, 2)

    x, xs = quantize(rows)
    w, ws = quantize(RANK + W)
    wt = w.T.contiguous()
    wst = ws.transpose(0, 1).contiguous()

    def update():
        new_x, new_xs = quantize(rows)
        x.view(torch.uint8).copy_(new_x.view(torch.uint8))
        xs.copy_(new_xs)
        return torch_npu.npu_quant_matmul(
            x,
            wt,
            wst,
            scale_dtype=torch_npu.float8_e8m0fnu,
            pertoken_scale=xs,
            pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
            output_dtype=torch.bfloat16,
            group_sizes=[1, 1, 32],
        ).cpu()

    def forward(inputs=packet):
        return torch.ops._C_ascend.hisparse_qkv_scatter(x, w, xs, ws, *inputs)

    return update, forward


def make_split(torch, rows, device, rng, packet):
    from vllm_ascend.ops.triton.hisparse_qkv_split import split_and_scatter

    qkv = torch.empty((rows, RANK + W), device=device, dtype=torch.bfloat16)

    def update():
        reference = torch.randn(qkv.shape, generator=rng, dtype=torch.bfloat16)
        qkv.copy_(reference)
        return reference

    def forward(inputs=packet):
        return split_and_scatter(qkv, *inputs, RANK)

    return update, forward


def run_case(torch, torch_npu, rows, args):
    npu = torch.npu
    device = torch.device("npu", npu.current_device())
    rng = torch.Generator().manual_seed(96211 + rows)
    pages = rows * K // PAGE
    step = args.stride_rows // PAGE
    span = (pages - 1) * step + 1
    case = dict(mode=args.mode, rows=rows, stride_rows=args.stride_rows)
    report(**case, start=True)
    bank = torch.empty((span + 2, PAGE, W), dtype=torch.bfloat16, device=device)
    hot = bank[1:-1:step]
    # Keep a nonzero storage offset like follower packets in the staging slab.
    staging = torch.empty(64 + rows * K * W, dtype=torch.bfloat16, device=device)
    payload = staging[64:].view(-1, 1, 1, W)
    destination = torch.empty((rows, K), dtype=torch.int32, device=device)
    counts = torch.empty(rows, dtype=torch.int32, device=device)
    packet = payload, hot, destination, counts
    if args.mode == "split":
        update, forward = make_split(torch, rows, device, rng, packet)
    else:
        update, forward = make_projection(torch, torch_npu, rows, device, rng, packet)

    def reset(misses, iteration):
        reference = update()
        mixed = [0, 1, 129, K, 3, K - 1, 71, 0]
        sizes = [mixed[i % len(mixed)] for i in range(rows)] if misses is None else [misses] * rows
        cnt = torch.tensor(sizes, dtype=torch.int32)
        # Inactive entries are valid slots too, so an overlong prefix is observable.
        dst = torch.randperm(rows * K, dtype=torch.int32, generator=rng).view(rows, K)
        live = dst[torch.arange(K) < cnt[:, None]].long()
        src = torch.randn((rows * K, W), dtype=torch.bfloat16, generator=rng)
        payload.copy_(src.view_as(payload))
        counts.copy_(cnt)
        destination.copy_(dst)
        sentinel = -13 - iteration
        bank.fill_(sentinel)
        expected = torch.full(bank.shape, sentinel, dtype=torch.bfloat16)
        expected[1 + (live // PAGE) * step, live % PAGE] = src[: live.numel()]
        return reference[:, :RANK], reference[:, RANK:], expected

    def verify(label, result, expected):
        npu.synchronize()
        q, kv = result
        for name, tensor, ref in zip(("Q", "KV", "Hot"), (q, kv, bank), expected):
            if tensor.shape != ref.shape or tensor.dtype != ref.dtype or not tensor.is_contiguous():
                raise AssertionError(f"{case} {label} {name} incorrect shape, dtype or layout")
            actual = tensor.cpu()
            ref = ref.contiguous()
            if not torch.equal(actual.view(torch.uint8), ref.view(torch.uint8)):
                bad = (actual.view(torch.int16) != ref.view(torch.int16)).reshape(-1, ref.size(-1)).any(dim=1)
                raise AssertionError(
                    f"{case} {label} {name} differs in {int(bad.sum())} rows, first row {int(bad.nonzero()[0])}"
                )

    # Exercise host-side guards with an empty plan. Even a bad implementation
    # that accepts one of these calls must not dereference a short packet.
    counts.zero_()
    invalid = (
        (payload[:-1], hot, destination, counts),
        (payload, hot[:, :, :-1], destination, counts),
        (payload, payload.view(-1, PAGE, W), destination, counts),
        (payload, hot, destination, counts.long()),
        (payload, hot, destination.T.contiguous().T, counts),
    )
    for i, inputs in enumerate(invalid):
        try:
            forward(inputs)
        except (RuntimeError, ValueError):
            continue
        raise AssertionError(f"{case} accepted malformed packet {i}")

    for i, misses in enumerate((0, None)):
        expected = reset(misses, i)
        verify(f"eager-{misses}", forward(), expected)
    graph = npu.NPUGraph()
    try:
        with npu.graph(graph):
            output = forward()
        npu.synchronize()
        plans = (K, 0, 1, None, 71, K, None)
        for i, misses in enumerate(plans, start=2):
            expected = reset(misses, i)
            graph.replay()
            verify(f"replay-{i}-{misses}", output, expected)
        report(**case, rejected=len(invalid), eager=2, replay=len(plans), q_kv_hot_byte_equal=True)
    finally:
        npu.synchronize()
        graph.reset()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("split", "projection"), required=True)
    parser.add_argument("--rows", nargs="+", type=int, choices=range(2, 17), default=[4, 8, 16])
    parser.add_argument("--stride-rows", type=int, choices=(128, 256, 512), default=512)
    args = parser.parse_args()

    import torch
    import torch_npu

    from vllm_ascend.device.device_config import is_950
    from vllm_ascend.utils import bootstrap_custom_op_env

    bootstrap_custom_op_env()
    torch.set_num_threads(4)
    free, total = check_memory(torch.npu)
    if not is_950():
        raise RuntimeError("Only Ascend 950 supports this layout")
    torch.npu.set_per_process_memory_fraction(3 * GIB / total, torch.npu.current_device())
    if args.mode == "projection":
        import_module("vllm_ascend.vllm_ascend_C")
    report(args=vars(args), free_before=free, total=total)
    with torch.inference_mode():
        for rows in args.rows:
            check_memory(torch.npu)
            run_case(torch, torch_npu, rows, args)
            gc.collect()
            torch.npu.empty_cache()
    report(passed=True, peak_reserved=torch.npu.max_memory_reserved())


if __name__ == "__main__":
    main()
