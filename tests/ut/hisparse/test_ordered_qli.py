# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import torch

from vllm_ascend.attention.indexer import QLIMetadata, QLIMetadataConfig
from vllm_ascend.attention.sfa_hisparse import AscendHiSparseImpl
from vllm_ascend.device.device_op import A5DeviceAdaptor
from vllm_ascend.hisparse.ordered_qli import ordered_qli, supports_ordered_qli


class TestOrderedQLI(TestCase):
    def setUp(self):
        self.indexer = SimpleNamespace(
            enable_sparse_li_c8=True,
            c8_k_cache_dtype=torch.float8_e4m3fn,
            c8_k_scale_cache_dtype=torch.float32,
            n_head=32,
            head_dim=128,
            topk_tokens=2048,
        )

    def test_only_fp8_decode_uses_the_ordered_selector(self):
        metadata = SimpleNamespace()
        for change, decodes, prefills, ordered in (
            ({}, 4, 0, True),
            ({}, 1, 1, False),
            ({}, 0, 1, False),
            ({"enable_sparse_li_c8": False}, 4, 0, False),
            ({"c8_k_cache_dtype": torch.int8}, 4, 0, False),
            ({"topk_tokens": 1024}, 4, 0, False),
        ):
            with self.subTest(change=change, decodes=decodes, prefills=prefills):
                indexer = SimpleNamespace(**(vars(self.indexer) | change))
                impl = SimpleNamespace(_ordered_qli=supports_ordered_qli(SimpleNamespace(impl=indexer)))
                attention = SimpleNamespace(num_decode_tokens=decodes, num_prefills=prefills)
                AscendHiSparseImpl._prepare_indexer_metadata(impl, metadata, attention)
                self.assertIs(metadata.topk_selector, ordered_qli if ordered else None)

    def test_strided_slab_and_query_boundaries_reach_the_kernel(self):
        # Adjacent K/scale planes share a page. Neither can be flattened.
        slab = torch.empty((18, 128 * (128 + 4)), dtype=torch.uint8)
        key = slab[:, : 128 * 128].view(torch.float8_e4m3fn).view(18, 128, 1, 128)
        scale = slab[:, 128 * 128 :].view(torch.float32).view(18, 128, 1, 1)
        self.indexer.k_cache = SimpleNamespace(kv_cache=(key, scale))
        query = torch.empty((4 * 32, 128), dtype=key.dtype)
        query_scale = torch.rand(4 * 32)
        weights = torch.randn(4, 160, dtype=torch.bfloat16)[:, 128:]
        starts = torch.tensor([0, 1, 4], dtype=torch.int32)
        lengths = torch.tensor([19, 2051], dtype=torch.int32)
        config = QLIMetadataConfig(32, 128, 1)
        metadata = SimpleNamespace(
            actual_seq_lengths_query=starts[1:],
            actual_seq_lengths_key=lengths,
            block_table=torch.tensor([[17] + [-1] * 16, list(range(16, -1, -1))], dtype=torch.int32),
            # Native CANN metadata has a different layout from the local V2 kernel.
            qli_inputs=QLIMetadata(config, starts, lengths, torch.empty(2048, dtype=torch.int32)),
        )
        expected = torch.arange(2048, dtype=torch.int32).repeat(4, 1, 1)
        expected[0, 0, 19:] = -1
        expected[1:, 0, 10] |= 1 << 30  # The resolver owns the native cutoff order.
        plan = torch.empty(1024, dtype=torch.int32)

        with (
            patch.object(A5DeviceAdaptor, "get_indexer_metadata_op") as native_metadata,
            patch.object(torch.ops._C_ascend, "npu_quant_lightning_indexer_v2_metadata", create=True) as producer,
            patch.object(torch.ops._C_ascend, "npu_quant_lightning_indexer_v3", create=True) as kernel,
        ):
            producer.return_value = plan
            kernel.return_value = (expected, torch.empty(0), torch.empty(0), torch.empty(0))
            self.assertIs(ordered_qli(query, weights, self.indexer, metadata, query_scale), expected)
            producer.assert_called_once()
            kernel.assert_called_once()
            args, kwargs = kernel.call_args
            q, k, w, q_scale, k_scale, topk, quant_mode = args
            self.assertEqual(q.shape, (4, 32, 128))
            self.assertEqual(q.data_ptr(), query.data_ptr())
            torch.testing.assert_close(q_scale, query_scale.view(4, 32))
            self.assertEqual(w.shape, (4, 160))
            self.assertTrue(w.is_contiguous())
            self.assertEqual(w[:, 128:].data_ptr(), weights.data_ptr())
            torch.testing.assert_close(w[:, 128:], weights)
            self.assertIs(k, key)
            self.assertEqual(k_scale.shape, (18, 128, 1))
            self.assertEqual(k_scale.data_ptr(), scale.data_ptr())
            self.assertEqual(k_scale.stride(0), scale.stride(0))
            self.assertEqual((topk, quant_mode), (2048, 1))
            self.assertEqual((kwargs["layout_q"], kwargs["layout_k"]), ("TND", "PA_BBND"))
            self.assertEqual((kwargs["mask_mode"], kwargs["cmp_ratio"]), (3, 1))
            self.assertEqual((kwargs["candidate_mode"], kwargs["return_value"]), (4, 0))
            self.assertIs(kwargs["block_table"], metadata.block_table)
            self.assertIs(kwargs["metadata"], plan)
            torch.testing.assert_close(kwargs["cu_seqlens_q"], starts)
            self.assertIs(kwargs["seqused_k"], lengths)
            for name in ("cu_seqlens_q", "seqused_k"):
                self.assertIs(kwargs[name], producer.call_args.kwargs[name])

            # A full graph must reuse the builder's buffers, including their addresses.
            prepared = QLIMetadata(config, starts.clone(), lengths.clone(), plan.clone())
            metadata.ordered_qli_inputs = prepared
            producer.reset_mock()
            kernel.reset_mock()
            self.assertIs(ordered_qli(query, weights, self.indexer, metadata, query_scale), expected)
            with self.assertRaisesRegex(ValueError, "FP32 scales"):
                ordered_qli(query, weights, self.indexer, metadata, query_scale.half())
            native_metadata.assert_not_called()
            producer.assert_not_called()
            kernel.assert_called_once()
            self.assertIs(kernel.call_args.kwargs["cu_seqlens_q"], prepared.query_start_loc)
            self.assertIs(kernel.call_args.kwargs["seqused_k"], prepared.seq_lens)
            self.assertIs(kernel.call_args.kwargs["metadata"], prepared.metadata)
