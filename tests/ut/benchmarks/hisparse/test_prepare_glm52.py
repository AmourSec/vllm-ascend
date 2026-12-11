# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import runpy
import struct
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

_SCRIPT = runpy.run_path(str(Path(__file__).resolve().parents[4] / "benchmarks/hisparse/prepare_glm52.py"))
DESCRIPTION = _SCRIPT["DESCRIPTION"]
INDEX = _SCRIPT["INDEX"]
prepare = _SCRIPT["prepare"]


class TestPrepareGlm52(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "source"
        self.source.mkdir()
        self.dest = Path(tmp.name) / "reduced"
        config = {
            "num_hidden_layers": 14,
            "num_nextn_predict_layers": 1,
            "indexer_types": ["full"] * 2 + ["full", "shared", "shared", "shared"] * 3,
            "mlp_layer_types": ["dense"] * 3 + ["sparse"] * 11,
        }
        (self.source / "config.json").write_text(json.dumps(config))
        (self.source / "tokenizer.json").write_text("{}")
        quant = {"model.layers.6.indexer.quant_type": "FP8_DYNAMIC", "quant_type": "W4A4"}
        weights = {}
        for shard, indices in (("first.safetensors", range(10)), ("last.safetensors", range(10, 15))):
            header = {"__metadata__": {"format": "pt"}}
            raw = bytearray()
            for layer in indices:
                name = f"model.layers.{layer}.weight"
                weights[name] = shard
                quant[name] = "FLOAT" if layer == 14 else "W4A4"
                header[name] = {"dtype": "U8", "shape": [2], "data_offsets": [len(raw), len(raw) + 2]}
                raw.extend([layer, layer + 1])
            encoded = json.dumps(header).encode()
            encoded += b" " * (-len(encoded) % 8)
            (self.source / shard).write_bytes(struct.pack("<Q", len(encoded)) + encoded + raw)
        index = {"weight_map": weights, "metadata": {"total_size": 30}}
        (self.source / INDEX).write_text(json.dumps(index))
        (self.source / DESCRIPTION).write_text(json.dumps(quant))

    def test_prefix_and_original_mtp_share_a_partial_shard(self):
        original = (self.source / "last.safetensors").read_bytes()
        prepare(self.source, self.dest)
        config = json.loads((self.dest / "config.json").read_bytes())
        self.assertEqual(config["num_hidden_layers"], 11)
        self.assertEqual(config["num_nextn_predict_layers"], 1)
        self.assertEqual(config["indexer_types"][6:], ["full", "shared", "shared", "shared", "full"])
        self.assertEqual(len(config["mlp_layer_types"]), 11)
        self.assertTrue((self.dest / "tokenizer.json").is_file())
        self.assertTrue((self.dest / "first.safetensors").samefile(self.source / "first.safetensors"))
        raw = (self.dest / "last.safetensors").read_bytes()
        offset = 8 + struct.unpack("<Q", raw[:8])[0]
        header = json.loads(raw[8:offset])
        self.assertEqual(header["__metadata__"], {"format": "pt"})
        self.assertEqual(header["model.layers.11.weight"]["data_offsets"], [2, 4])
        self.assertEqual(raw[offset:], bytes([10, 11, 14, 15]))
        self.assertEqual((self.source / "last.safetensors").read_bytes(), original)
        index = json.loads((self.dest / INDEX).read_bytes())
        self.assertEqual(index["metadata"]["total_size"], 24)
        self.assertEqual(set(index["weight_map"]), {f"model.layers.{i}.weight" for i in range(12)})
        desc = json.loads((self.dest / DESCRIPTION).read_bytes())
        self.assertEqual(desc["model.layers.11.weight"], "FLOAT")
        self.assertNotIn("model.layers.14.weight", desc)
        self.assertEqual(desc["model.layers.6.indexer.quant_type"], "FP8_DYNAMIC")
        with self.assertRaises(FileExistsError):
            prepare(self.source, self.dest)

    def test_does_not_publish_truncated_mtp(self):
        shard = self.source / "last.safetensors"
        shard.write_bytes(shard.read_bytes()[:-1])
        with self.assertRaisesRegex(ValueError, "Invalid data offsets"):
            prepare(self.source, self.dest)
        self.assertFalse(self.dest.exists())

    def test_rejects_missing_mtp_instead_of_using_discarded_target(self):
        index = json.loads((self.source / INDEX).read_bytes())
        del index["weight_map"]["model.layers.14.weight"]
        (self.source / INDEX).write_text(json.dumps(index))
        with self.assertRaisesRegex(ValueError, "MTP head"):
            prepare(self.source, self.dest)
