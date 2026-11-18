# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Pack real checkpoint layers into BF4 group-shard tensorbins for the CPU MoE tests and benchmarks.

Same code path as the port's cache conversion: ``ttnn/bf4.py`` ``_prepare_routed_layer_host_tensors`` (the
``ttnn.experimental.moe_compute_utils`` packers, ring 8), then ``ttnn.from_torch(bfloat4_b, TILE)`` per 128-expert
group, the 4 group shards joined with ``ttnn.from_host_shards(MeshShape(1, 4))`` and ``ttnn.dump_tensor``: the file
format of T4's topology-free group cache (``bf4_pack.write_group_tensorbin``). Each shard is byte-identical to one
device's tensor of today's EP4 cache.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so \\
    python -m models.demos.blackhole.qwen38_flash_next.cpu.fixtures --layers 0 47 \\
        --out /data/models/qwen38-cache/t5-fixtures

Layout: ``<out>/backbone/layer-NN/{w0_w1,w2}.tensorbin`` (4 shards each) + ``<out>/fixtures.json``. Host-only: refuses to
run without ``TT_METAL_SIMULATOR`` so that importing ttnn never opens the real cards.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(64 << 20):
            h.update(block)
    return h.hexdigest()


def pack_layer(checkpoint, placement, layer: int, out_root: Path) -> dict:
    import torch

    import ttnn
    from models.demos.blackhole.qwen38_flash_next.cpu.cache_format import group_shards_in_file
    from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38MoEWeights
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import _prepare_routed_layer_host_tensors

    weights = Qwen38MoEWeights(checkpoint, placement, layer_index=layer)
    t0 = time.time()
    torch_w01, torch_w2 = _prepare_routed_layer_host_tensors(weights, ring_size=8)
    record = {"layer": layer, "pack_seconds": round(time.time() - t0, 1), "files": {}}
    base = out_root / "backbone" / f"layer-{layer:02d}"
    base.mkdir(parents=True, exist_ok=True)
    for name, tensor in (("w0_w1", torch_w01), ("w2", torch_w2)):
        shards = [
            ttnn.from_torch(tensor.narrow(2, 128 * g, 128).contiguous(), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
            for g in range(4)
        ]
        host = ttnn.from_host_shards(shards, ttnn.MeshShape(1, 4))
        path = base / f"{name}.tensorbin"
        tmp = path.with_name(f".{name}.tmp.tensorbin")
        ttnn.dump_tensor(tmp, host)
        del host, shards
        group_shards_in_file(tmp, name)  # validate header, shape, dtype, shard sizes
        os.replace(tmp, path)
        record["files"][str(path.relative_to(out_root))] = _sha256(path)
    del torch_w01, torch_w2
    record["seconds"] = round(time.time() - t0, 1)
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--layers", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--checkpoint", type=Path, default=Path(os.environ.get("QWEN38_CHECKPOINT", "/data/models/Qwen3.8-Flash-Next"))
    )
    args = parser.parse_args()
    if not os.environ.get("TT_METAL_SIMULATOR"):
        raise SystemExit("set TT_METAL_SIMULATOR (host-only conversion; never open the real cards for this)")

    from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
    from models.demos.blackhole.qwen38_flash_next.config import Qwen38Placement

    checkpoint = Qwen38Checkpoint(args.checkpoint)
    placement = Qwen38Placement(checkpoint.config, mesh_shape=(1, 4), physical_ids=(0, 1, 2, 3))
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / "fixtures.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"layers": {}}
    manifest.update(
        {
            "checkpoint": str(args.checkpoint),
            "layout": "backbone/layer-NN/{w0_w1,w2}.tensorbin: 4 ring-8 group shards (experts 128g..) per file",
            "producer": "models/demos/blackhole/qwen38_flash_next/cpu/fixtures.py",
        }
    )
    for layer in args.layers:
        record = pack_layer(checkpoint, placement, layer, args.out)
        print(json.dumps(record), flush=True)
        manifest["layers"][str(layer)] = record
        manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
