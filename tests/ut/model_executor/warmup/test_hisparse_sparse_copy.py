# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""CPU checks for the ordered HiSparse refill warmup and descriptor ABI."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from tests.ut.model_executor.warmup.helpers import make_mock_vllm_config, make_registry
from vllm_ascend.ops.triton import hisparse_sparse_copy as refill


class TestHiSparseSparseCopy(unittest.TestCase):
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
