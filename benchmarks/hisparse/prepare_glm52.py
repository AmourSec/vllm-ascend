# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prepare a reduced quantized GLM-5.2 checkpoint for HiSparse benchmarks.

Run `python3 benchmarks/hisparse/prepare_glm52.py SOURCE DESTINATION [--layers 11]`.
The default retains the first all-MoE IndexShare group (layers 6–9, zero-based),
the following indexer and the real MTP head. Keep SOURCE mounted while using
DESTINATION. Unmodified weight shards are symlinks to the original files.
"""

import argparse
import json
import shutil
import struct
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

INDEX = "quant_model_weights.safetensors.index.json"
DESCRIPTION = "quant_model_description.json"


def _selected_names(mapping, total, layers):
    """Apply the same prefix selection and MTP renumbering to weights and quantization keys."""
    for name in mapping:
        parts = name.split(".")
        if "layers" in parts:
            i = parts.index("layers") + 1
            if i < len(parts) and parts[i].isdigit():
                layer = int(parts[i])
                if layer == total:
                    parts[i] = str(layers)
                elif layer >= layers:
                    continue
        yield name, ".".join(parts)


def _write_shard(source: Path, dest: Path, names: dict[str, str]) -> int:
    """Copy selected raw safetensors regions without decoding or casting packed quantized values."""
    with source.open("rb") as src:
        (header_size,) = struct.unpack("<Q", src.read(8))
        header = json.loads(src.read(header_size))
        base = src.tell()
        data_size = source.stat().st_size - base
        metadata = header.pop("__metadata__", {})
        selected = {"__metadata__": metadata}
        size = 0
        regions = []
        for name in sorted(names, key=lambda k: header[k]["data_offsets"][0]):
            entry = header[name]
            start, end = entry["data_offsets"]
            if not 0 <= start <= end <= data_size:
                raise ValueError(f"Invalid data offsets for {name} in {source}")
            regions.append((base + start, end - start))
            selected[names[name]] = {**entry, "data_offsets": [size, size + end - start]}
            size += end - start
        if names.keys() == header.keys() and all(k == v for k, v in names.items()):
            dest.symlink_to(source)
            return size

        encoded = json.dumps(selected, separators=(",", ":")).encode()
        encoded += b" " * (-len(encoded) % 8)
        with dest.open("xb") as dst:
            dst.write(struct.pack("<Q", len(encoded)) + encoded)
            for offset, length in regions:
                src.seek(offset)
                while length:
                    chunk = src.read(min(length, 8 << 20))
                    if not chunk:
                        raise EOFError(source)
                    dst.write(chunk)
                    length -= len(chunk)
        return size


def prepare(source: Path, destination: Path, layers: int = 11) -> None:
    source = source.resolve(strict=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    if destination.resolve().is_relative_to(source):
        raise ValueError("Destination must be outside the source checkpoint")

    config = json.loads((source / "config.json").read_bytes())
    total = config["num_hidden_layers"]
    if not 10 <= layers < total or config.get("num_nextn_predict_layers") != 1:
        raise ValueError("Expected a shorter prefix of at least 10 layers and one original MTP head")
    group = ["full", "shared", "shared", "shared"]
    if config["indexer_types"][6:10] != group or config["mlp_layer_types"][6:10] != ["sparse"] * 4:
        raise ValueError("Expected a four-layer MoE IndexShare group at layers 6–9")
    config["num_hidden_layers"] = layers
    for key in ("indexer_types", "mlp_layer_types"):
        if len(config[key]) != total:
            raise ValueError(f"Inconsistent layer count in {key}")
        config[key] = config[key][:layers]

    index = json.loads((source / INDEX).read_bytes())
    weights = index["weight_map"]
    shards = defaultdict(dict)
    kept = {}
    for name, new_name in _selected_names(weights, total, layers):
        shard = weights[name]
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Expected a local safetensors shard, got {shard}")
        shards[shard][name] = new_name
        kept[new_name] = shard
    present = {int(name.split(".")[2]) for name in kept if name.startswith("model.layers.")}
    if present != set(range(layers + 1)):
        raise ValueError("Missing target layer or MTP head in the weight index")
    quant = json.loads((source / DESCRIPTION).read_bytes())
    description = {new_name: quant[name] for name, new_name in _selected_names(quant, total, layers)}

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "checkpoint"
        root.mkdir()
        total_size = sum(_write_shard(source / shard, root / shard, names) for shard, names in shards.items())
        index["weight_map"] = kept
        index.setdefault("metadata", {})["total_size"] = total_size
        for filename, data in (("config.json", config), (INDEX, index), (DESCRIPTION, description)):
            (root / filename).write_text(json.dumps(data, indent=2) + "\n")
        for name in ("optional", "rot.safetensors"):
            if (source / name).exists() and not (root / name).exists():
                (root / name).symlink_to(source / name)
        for file in source.iterdir():
            if file.name.endswith(".index.json") or file.name in ("config.json", DESCRIPTION):
                continue
            if file.suffix in (".json", ".jinja", ".model", ".py", ".yaml") and file.is_file():
                shutil.copyfile(file, root / file.name)
        root.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--layers", type=int, default=11)
    args = parser.parse_args()
    prepare(args.source, args.destination, args.layers)
    print(f"Prepared {args.layers} target layers and one MTP head in {args.destination}")
