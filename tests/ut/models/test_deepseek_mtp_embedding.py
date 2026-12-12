# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM Ascend project
"""Check draft embedding selection through weight loading and Eagle sharing."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn
from vllm.model_executor.models import deepseek_mtp
from vllm.v1.worker.gpu.spec_decode.eagle import utils as eagle_utils

from vllm_ascend.models.deepseek_mtp import AscendDeepSeekMTP


def _make_draft():
    draft = AscendDeepSeekMTP.__new__(AscendDeepSeekMTP)
    nn.Module.__init__(draft)
    draft.config = SimpleNamespace(num_hidden_layers=11, num_nextn_predict_layers=1, n_routed_experts=0)
    draft.quant_config = None
    draft.fused_shared_expert_layers = set()
    draft.model = nn.Module()
    draft.model.mtp_start_layer_idx = 11
    draft.model.num_mtp_layers = 1
    draft.model.embed_tokens = nn.Embedding(8, 4)
    layer = nn.Module()
    layer.enorm = nn.LayerNorm(4, bias=False)
    draft.model.layers = nn.ModuleDict({"11": layer})
    return draft


class TestDeepSeekMTPEmbedding(unittest.TestCase):
    def test_dedicated_embedding_precedes_target_in_either_shard_order(self):
        shared = "model.embed_tokens.weight", torch.ones(8, 4)
        own = "model.layers.11.embed_tokens.weight", torch.full((8, 4), 2.0)
        norm = "model.layers.11.enorm.weight", torch.ones(4)
        target = SimpleNamespace(embed_tokens=nn.Embedding.from_pretrained(shared[1]))
        # vLLM main and v0.34.0 use different gates for pipeline parallelism.
        if hasattr(eagle_utils, "in_single_pp_stage"):
            pp_context = patch.object(eagle_utils, "in_single_pp_stage", return_value=False)
        else:
            pp_context = patch.object(eagle_utils, "get_pp_group", return_value=SimpleNamespace(world_size=1))

        with pp_context, patch.object(deepseek_mtp, "fused_moe_make_expert_params_mapping", return_value=[]):
            for weights, expected in (
                ([own, shared], own),
                ([shared, own], own),
                ([own], own),
                ([shared], shared),
                ([], None),
            ):
                with self.subTest(keys=[name for name, _ in weights]):
                    draft = _make_draft()
                    loaded = draft.load_weights(iter([*weights, norm]))
                    self.assertEqual(shared[0] in loaded, expected is not None)
                    if expected is not None:
                        torch.testing.assert_close(draft.model.embed_tokens.weight, expected[1])
                    eagle_utils.maybe_share_target_embed(draft, draft.model, target)
                    if expected is own:
                        torch.testing.assert_close(draft.model.embed_tokens.weight, own[1])
                        self.assertIsNot(draft.model.embed_tokens, target.embed_tokens)
                    else:
                        self.assertIs(draft.model.embed_tokens, target.embed_tokens)
