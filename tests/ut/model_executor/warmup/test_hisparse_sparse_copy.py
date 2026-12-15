# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU checks for the ordered HiSparse refill warmup and descriptor ABI."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from tests.ut.model_executor.warmup.helpers import make_mock_vllm_config, make_registry
from vllm_ascend.ops.triton import hisparse_refill_routes as routes
from vllm_ascend.ops.triton import hisparse_sparse_copy as refill
from vllm_ascend.ops.triton.hisparse_qkv_split import HiSparseQkvSplitKernel, register_qkv_split_warmup


class TestHiSparseSparseCopy(unittest.TestCase):
    def test_fused_refill_warms_both_route_kernels_without_launching(self):
        config = make_mock_vllm_config()
        launchers = [
            (routes.HiSparseRefillIndexKernel(), ("destinations", "counts", "reverse", "table")),
            (routes.HiSparseRefillRouteKernel(), ("ordered", "lengths", "counts", "reverse", "table", "routes")),
        ]
        config.additional_config = {"hisparse_cpu_prefetch": True, "hisparse_packed_sfa": True}
        for launcher, _ in launchers:
            self.assertEqual(launcher.get_warmup_keys(config), [])

        config.additional_config["hisparse_fused_refill"] = True
        registry = make_registry(config)
        with registry.activate():
            routes.register_refill_routes_warmup(config)
        self.assertEqual(len(registry), 2)
        for launcher, pointers in launchers:
            with self.subTest(kernel=type(launcher).__name__), patch.object(launcher, "kernel") as kernel:
                (key,) = launcher.get_warmup_keys(config)
                launcher.compile(key)
                kernel.__getitem__.assert_not_called()
                kernel.warmup.assert_called_once()
                args = kernel.warmup.call_args.kwargs
                self.assertEqual((args["PAGE"], args["TOPK"], args["MAX_ROWS"]), (128, 2048, 32))
                self.assertEqual(args["TILE"], key.tile)
                for name in pointers:
                    self.assertEqual(args[name].dtype, torch.int32)

    def test_qkv_split_warmup_only_for_split_followers(self):
        config = make_mock_vllm_config()
        launcher = HiSparseQkvSplitKernel()
        for mode in ("off", "projection"):
            config.additional_config = {"hisparse_qkv_refill": mode}
            self.assertEqual(launcher.get_warmup_keys(config), [])
        config.additional_config = {"hisparse_qkv_refill": "split"}
        registry = make_registry(config)
        with registry.activate():
            register_qkv_split_warmup(config)
        self.assertEqual(len(registry), 1)
        (key,) = launcher.get_warmup_keys(config)
        with patch.object(launcher, "kernel") as kernel:
            launcher.compile(key)
            kernel.__getitem__.assert_not_called()
            args = kernel.warmup.call_args.kwargs
            self.assertEqual((args["Q_RANK"], args["KV_WIDTH"], args["TOPK"]), (2048, 576, 2048))
            self.assertEqual(args["payload_ptr"].dtype, torch.bfloat16)
            self.assertEqual(args["counts_ptr"].dtype, torch.int32)

    def test_warmup_covers_each_packed_row_and_never_launches(self):
        config = make_mock_vllm_config()
        registry = make_registry(config)
        with registry.activate():
            refill.register_sparse_copy_warmup(config)
        self.assertEqual(len(registry), 1)
        launcher = refill.HiSparseCopyKernel()
        kernel = MagicMock()
        with patch.object(launcher, "kernel", kernel):
            for key in launcher.get_warmup_keys(config):
                launcher.compile(key)
        kernel.__getitem__.assert_not_called()
        calls = [call.kwargs for call in kernel.warmup.call_args_list]
        self.assertCountEqual(
            [(args["ROW_BYTES"], args["BLOCK"]) for args in calls], [(656, 1024), (1024, 1024), (1152, 2048)]
        )
        for args in calls:
            self.assertGreater(args["host_address"], 2**32)
            self.assertEqual(args["hot_ptr"].dtype, torch.uint8)
            self.assertEqual(args["counts_ptr"].dtype, torch.int32)
            self.assertIsNone(args["staging_ptr"])
            self.assertIsNone(args["control_ptr"])
            self.assertIsNone(args["totals_ptr"])
            self.assertEqual(args["mailbox_dva"], 0)
            self.assertIsNone(args["packet_layer"])

    def test_prefetch_warmup_covers_required_refill_with_optional_counters(self):
        config = make_mock_vllm_config()
        config.additional_config = {"hisparse_cpu_prefetch": True}
        launcher = refill.HiSparseCopyKernel()
        kernel = MagicMock()
        with patch.object(launcher, "kernel", kernel):
            for key in launcher.get_warmup_keys(config):
                launcher.compile(key)
        kernel.__getitem__.assert_not_called()
        calls = [call.kwargs for call in kernel.warmup.call_args_list]
        modes = [
            (None, None, None, False),
            (None, torch.int64, None, False),
            (None, None, None, False),
            (None, None, torch.int64, False),
        ]
        pointers = ("status_ptr", "control_ptr", "totals_ptr")
        self.assertCountEqual(
            [
                (
                    args["ROW_BYTES"],
                    *(getattr(args[k], "dtype", None) for k in pointers),
                    args["packet_layer"] is not None,
                )
                for args in calls
            ],
            [(width, *mode) for width in (656, 1024, 1152) for mode in modes],
        )
        for args in calls:
            leader = args["staging_ptr"] is None and args["control_ptr"] is not None
            if leader:
                self.assertGreater(args["mailbox_dva"], 2**32)
                self.assertEqual(args["mailbox_dva"] % 8, 0)
            else:
                self.assertEqual(args["mailbox_dva"], 0)
            if args["staging_ptr"] is not None:
                self.assertEqual(args["host_address"], 0)
                self.assertEqual(args["staging_ptr"].dtype, torch.uint8)
                self.assertEqual(args["HEADER_BYTES"], 64)
                self.assertGreater(args["staging_rows"], 0)

    @patch.object(refill, "_cache_layout", return_value=(656, 128, 256, 2 * 128 * 656))
    def test_staging_header_validation_and_partial_capacity(self, _layout):
        host = torch.empty((256, 656), dtype=torch.int8)
        hot = torch.empty((2, 2, 128, 656), dtype=torch.int8)[:, 1]
        ids = torch.empty((17, 2048), dtype=torch.int32)
        counts = torch.empty(17, dtype=torch.int32)
        mapping = SimpleNamespace(is_memfabric=True, device=hot.device, address_of=lambda _: 1 << 40)
        with self.assertRaisesRegex(ValueError, "fit the entire plan"):
            refill.scatter_required(torch.empty(64, dtype=torch.uint8), host, hot, ids, ids, counts)
        for staging in (
            torch.empty(64, dtype=torch.int8),
            torch.empty((1, 64), dtype=torch.uint8),
            torch.empty(128, dtype=torch.uint8)[::2],
            torch.empty(63, dtype=torch.uint8),
            torch.empty(65, dtype=torch.uint8)[1:],
        ):
            with self.subTest(buffer=staging.shape), self.assertRaisesRegex(ValueError, "staging"):
                refill.scatter_prefetched(staging, mapping, host, hot, ids, ids, counts)
        with (
            patch.object(refill, "init_device_properties_triton"),
            patch.object(refill, "get_vectorcore_num", return_value=64),
            patch.object(refill, "_SPARSE_COPY") as launch,
        ):
            staging = torch.empty(64 + 2 * 656 + 1, dtype=torch.uint8)
            refill.scatter_prefetched(staging, mapping, host, hot, ids, ids, counts)
            self.assertIs(launch.call_args.args[-2], staging)
            self.assertEqual(launch.call_args.args[-1], 2)

    @patch.object(refill, "_cache_layout", return_value=(656, 128, 256, 2 * 128 * 656))
    def test_grouped_capacity_requires_three_complete_payloads(self, _layout):
        host = torch.empty((256, 656), dtype=torch.int8)
        hot = torch.empty((2, 2, 128, 656), dtype=torch.int8)[:, 1]
        ids = torch.empty((9, 2048), dtype=torch.int32)
        counts = torch.empty(9, dtype=torch.int32)
        control = torch.zeros(3, dtype=torch.int64)
        mapping = SimpleNamespace(is_memfabric=True, device=hot.device, address_of=lambda _: 1 << 40)
        packet = torch.empty(64 + 8 * 656, dtype=torch.uint8)
        with (
            patch.object(refill, "init_device_properties_triton"),
            patch.object(refill, "get_vectorcore_num", return_value=64),
            patch.object(refill, "_SPARSE_COPY") as launch,
        ):
            for layer in (0, 1, 2, None):
                refill.scatter_opportunistic(packet, control, mapping, host, hot, ids, ids, counts, packet_layer=layer)
                self.assertEqual(launch.call_args.args[-3], layer)
                self.assertEqual(launch.call_args.args[-1], 8 if layer is None else 2)
            for layer in (-1, 3, 1.0, False):
                with self.subTest(layer=layer), self.assertRaisesRegex(ValueError, "packet layer"):
                    refill.scatter_opportunistic(
                        packet, control, mapping, host, hot, ids, ids, counts, packet_layer=layer
                    )

    @patch.object(refill, "_cache_layout", return_value=(1152, 128, 256, 2 * 128 * 1152))
    def test_reject_bad_plans_before_launch(self, _layout):
        host = torch.empty((256, 576), dtype=torch.bfloat16)
        hot = torch.empty((2, 2, 128, 576), dtype=torch.bfloat16)[:, 1]
        ids = torch.empty((2, 2048), dtype=torch.int32)
        mapping = SimpleNamespace(is_memfabric=True, device=hot.device)
        for counts in (torch.empty(1, dtype=torch.int32), torch.empty(2, dtype=torch.int64)):
            with self.subTest(dtype=counts.dtype), self.assertRaisesRegex(ValueError, "miss_counts"):
                refill.sparse_copy(mapping, host, hot, ids, ids, counts)
        mapping.is_memfabric = False
        with self.assertRaisesRegex(ValueError, "MemFabric"):
            refill.sparse_copy(mapping, host, hot, ids, ids, torch.empty(2, dtype=torch.int32))
