"""Read and verify the original Hugging Face BF16 safetensors layout."""

import hashlib
import json
import math
import re
import struct
from pathlib import Path

INDEX = "model.safetensors.index.json"
MANIFEST = "export-manifest.json"
METADATA = (
    "config.json",
    "generation_config.json",
    "merges.txt",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
)
EXPERT = re.compile(r"(.+\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight")
BLOCK = 8 * 1024**2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load(path):
    return json.loads(path.read_bytes())


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as reader:
        for piece in iter(lambda: reader.read(BLOCK), b""):
            result.update(piece)
    return {"bytes": path.stat().st_size, "sha256": result.hexdigest()}


def read_layout(folder):
    index = load(folder / INDEX)
    mapping = index["weight_map"]
    filenames = set(mapping.values())
    require(
        mapping and all(re.fullmatch(r"[\w.-]+\.safetensors", f) for f in filenames), "Invalid shard name in HF index"
    )
    require(filenames == {p.name for p in folder.glob("*.safetensors")}, "Incomplete or extra shard files")
    entries, headers = {}, {}
    for name in sorted(filenames):
        path = folder / name
        with path.open("rb") as f:
            prefix = f.read(8)
            require(len(prefix) == 8, f"Missing safetensors header in {name}")
            length = struct.unpack("<Q", prefix)[0]
            require(0 < length <= min(100_000_000, path.stat().st_size - 8), f"Invalid header size in {name}")
            header = f.read(length)
        metadata = json.loads(header)
        metadata.pop("__metadata__", None)
        headers[name] = prefix + header
        off = 0
        for key, spec in sorted(metadata.items(), key=lambda pair: pair[1]["data_offsets"]):
            lo, hi = spec["data_offsets"]
            shape = spec["shape"]
            require(key not in entries and mapping.get(key) == name, f"Bad weight map for {key}")
            require(
                spec["dtype"] == "BF16"
                and all(type(d) is int and d > 0 for d in shape)
                and lo == off
                and hi - lo == 2 * math.prod(shape),
                f"Invalid BF16 range for {key}",
            )
            entries[key] = (name, shape, 8 + length + lo, hi - lo)
            off = hi
        require(8 + length + off == path.stat().st_size, f"Wrong physical size of {name}")
    require(set(entries) == set(mapping), "Missing tensor headers")
    require(sum(s[3] for s in entries.values()) == index["metadata"]["total_size"], "Index payload total mismatch")
    return entries, headers


def build_manifest(folder, entries, headers, receipts, step):
    """Read back payloads independently and compare every tensor against its emitting rank."""
    shards = {}
    require(receipts.keys() == entries.keys(), "Missing tensor digest")
    for name, header in headers.items():
        full = hashlib.sha256()
        ranges = sorted((offset, size, key) for key, (fn, _, offset, size) in entries.items() if fn == name)
        with (folder / name).open("rb") as reader:
            require(reader.read(len(header)) == header, f"Changed header in {name}")
            full.update(header)
            for offset, size, key in ranges:
                require(reader.tell() == offset, f"Offset mismatch for {key}")
                tensor = hashlib.sha256()
                remaining = size
                while remaining:
                    buf = reader.read(min(BLOCK, remaining))
                    require(buf, f"Truncated {key}")
                    full.update(buf)
                    tensor.update(buf)
                    remaining -= len(buf)
                require(tensor.hexdigest() == receipts[key], f"Readback differs from trained tensor: {key}")
            require(reader.read(1) == b"", f"Unexpected trailing bytes in {name}")
        shards[name] = {"bytes": (folder / name).stat().st_size, "sha256": full.hexdigest()}
    return {
        "optimizer_steps": step,
        "tensor_count": len(entries),
        "tensor_bytes": sum(v[3] for v in entries.values()),
        "layout": "HF original per-expert gate_proj/up_proj/down_proj",
        "shards": shards,
        "metadata_files": {k: digest(folder / k) for k in (*METADATA, INDEX)},
    }


def verify_checkpoint(folder):
    """Fresh read of all published files. Can be run on the host without PyTorch."""
    folder = Path(folder)
    manifest = load(folder / MANIFEST)
    entries, heads = read_layout(folder)
    require(
        manifest["optimizer_steps"] == 50
        and len(entries) == manifest["tensor_count"]
        and sum(v[3] for v in entries.values()) == manifest["tensor_bytes"],
        "Published inventory mismatch",
    )
    require(
        set(manifest["shards"]) == set(heads) and set(manifest["metadata_files"]) == {*METADATA, INDEX},
        "Published manifest files differ from HF inventory",
    )
    for section in ("shards", "metadata_files"):
        for name, expected in manifest[section].items():
            require(digest(folder / name) == expected, f"Published SHA256 or size differs: {name}")
    return {
        "pass": True,
        "optimizer_steps": 50,
        "tensor_count": len(entries),
        "tensor_bytes": manifest["tensor_bytes"],
        "shards": len(heads),
        "metadata_files": len(manifest["metadata_files"]),
        "export_manifest_sha256": digest(folder / MANIFEST)["sha256"],
    }
