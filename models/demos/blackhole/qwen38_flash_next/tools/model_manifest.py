# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Measure a checkpoint's manifest pins (``manifests.py`` ``CheckpointManifest``) from its files.

Reads only config.json, the safetensors index and each shard's header (plus the hub's per-file SHA-256 records when
the snapshot has them), so it runs in seconds on a 100+ GB checkpoint:

    python -m models.demos.blackhole.qwen38_flash_next.tools.model_manifest /path/to/checkpoint

``file_manifest_sha256`` is the SHA-256 of the sorted ``<sha256>  <file>`` lines of every weight shard (from the hub
download records ``.cache/huggingface/download/<file>.metadata``, else hashed); ``tensor_manifest_sha256`` the
SHA-256 of the sorted ``<name> <dtype> <shape> <shard> <begin> <end>`` lines of every tensor header entry. (The first
model's two manifest pins came from its release's own manifests and are kept as they were.)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path

_DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F16": 2, "BF16": 2, "I16": 2, "I32": 4, "F32": 4, "I64": 8, "F64": 8}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def _hub_sha256(root: Path, name: str) -> str | None:
    record = root / ".cache" / "huggingface" / "download" / f"{name}.metadata"
    if not record.is_file():
        return None
    lines = record.read_text().split("\n")
    etag = lines[1].strip().strip('"') if len(lines) > 1 else ""
    return etag if len(etag) == 64 and all(c in "0123456789abcdef" for c in etag) else None


def measure(root: Path, *, vision_prefix: str = "model.visual.", hash_missing: bool = True) -> dict:
    root = Path(root).resolve()
    config_raw = (root / "config.json").read_bytes()
    index_raw = (root / "model.safetensors.index.json").read_bytes()
    weight_map = json.loads(index_raw)["weight_map"]
    shards = sorted(set(weight_map.values()))
    tensor_bytes = file_bytes = int64_elements = 0
    vision_count = vision_bytes = 0
    vision_shards: set[str] = set()
    tensor_lines: list[str] = []
    file_lines: list[str] = []
    for shard in shards:
        path = root / shard
        with path.open("rb") as stream:
            (length,) = struct.unpack("<Q", stream.read(8))
            header = json.loads(stream.read(length))
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            begin, end = entry["data_offsets"]
            tensor_bytes += end - begin
            if entry["dtype"] == "I64":
                int64_elements += math.prod(entry["shape"])
            if name.startswith(vision_prefix):
                vision_count += 1
                vision_bytes += end - begin
                vision_shards.add(shard)
            tensor_lines.append(f"{name} {entry['dtype']} {list(entry['shape'])} {shard} {begin} {end}")
        file_bytes += path.stat().st_size
        sha = _hub_sha256(root, shard)
        if sha is None:
            if not hash_missing:
                raise ValueError(f"no hub SHA-256 record for {shard}")
            sha = _sha256_file(path)
        file_lines.append(f"{sha}  {shard}")
    return {
        "config_sha256": hashlib.sha256(config_raw).hexdigest(),
        "index_sha256": hashlib.sha256(index_raw).hexdigest(),
        "file_manifest_sha256": hashlib.sha256("\n".join(sorted(file_lines)).encode()).hexdigest(),
        "tensor_manifest_sha256": hashlib.sha256("\n".join(sorted(tensor_lines)).encode()).hexdigest(),
        "shards": len(shards),
        "tensors": len(weight_map),
        "tensor_bytes": tensor_bytes,
        "file_bytes": file_bytes,
        "int64_elements": int64_elements,
        "vision_tensor_count": vision_count,
        "vision_tensor_bytes": vision_bytes,
        "vision_shards": sorted(vision_shards),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--no-hash", action="store_true", help="fail instead of hashing shards without hub records")
    args = parser.parse_args()
    print(json.dumps(measure(args.checkpoint, hash_missing=not args.no_hash), indent=2))


if __name__ == "__main__":
    main()
