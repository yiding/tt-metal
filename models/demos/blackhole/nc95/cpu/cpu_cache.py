# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 CPU expert cache (N37): the device cache's bfp4 expert tiles re-ordered unit-major for the CPU kernel.

    python -m models.demos.blackhole.nc95.cpu.cpu_cache --layers L5 L30 L57 [--out DIR]

Per layer two raw files, ``<layer>.w1.bin`` / ``<layer>.w2.bin``: 512 experts (global id order, both cards) of
1,769,472 bytes, each expert's tiles in the kernel's unit-major order (``reference.to_unit_major``; layout 1 of
``nc95_moe.cpp``): every kernel unit reads one contiguous range instead of one 2304-byte run per k tile 73.7 KB (w1) /
13.8 KB (w2) apart. The bytes are the device cache's (a pure permutation of whole 4-tile runs, checked on write), so the
CPU weights stay bitwise the device's. ``manifest.json`` names the source cache and the layers; files are published
atomically. Default directory: ``/data/models/nc95-cache/cpu/<device cache key>``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from models.demos.blackhole.nc95.cpu import reference as ref
from models.demos.blackhole.nc95.cpu.moe import CARD_EXPERTS, NUM_EXPERTS, expert_bytes, expert_shards, layer_files

FORMAT = "nc95-cpu-unit-major-v1"
ROOT = "/data/models/nc95-cache/cpu"
EXPERT_BYTES = expert_bytes(4)  # this copy is only made of bf4


def default_dir(device_cache: str) -> Path:
    return Path(ROOT) / Path(device_cache).name


def cpu_layer_files(cpu_dir, layer: str) -> tuple[Path, Path]:
    d = Path(cpu_dir)
    return d / f"{layer}.w1.bin", d / f"{layer}.w2.bin"


def write_layer(device_cache: str, cpu_dir: Path, layer: str, chunk: int = 32) -> None:
    for kind, src, dst in zip(("w1", "w2"), layer_files(device_cache, layer), cpu_layer_files(cpu_dir, layer)):
        if dst.exists() and dst.stat().st_size == NUM_EXPERTS * EXPERT_BYTES:
            continue
        offs = expert_shards(src, kind)
        mm = np.memmap(src, np.uint8, mode="r")
        tmp = dst.with_suffix(".tmp")
        with open(tmp, "wb") as f:
            for c, o in enumerate(offs):
                for e0 in range(0, CARD_EXPERTS, chunk):
                    a = torch.from_numpy(np.array(mm[o + e0 * EXPERT_BYTES : o + (e0 + chunk) * EXPERT_BYTES]))
                    a = a.view(chunk, EXPERT_BYTES)
                    u = ref.to_unit_major(a, kind)
                    # a permutation of whole 2304-byte runs: same multiset of runs (cheap check: sums per expert)
                    assert torch.equal(u.sum(1, dtype=torch.int64), a.sum(1, dtype=torch.int64))
                    f.write(u.numpy().tobytes())
        os.replace(tmp, dst)


def build(device_cache: str, layers: list[str], out: str | None = None) -> Path:
    cpu_dir = Path(out) if out else default_dir(device_cache)
    cpu_dir.mkdir(parents=True, exist_ok=True)
    for layer in layers:
        write_layer(device_cache, cpu_dir, layer)
        print(f"{layer}: done", flush=True)
    man_path = cpu_dir / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"format": FORMAT, "source": device_cache, "layers": []}
    assert man["format"] == FORMAT and man["source"] == device_cache, man
    man["layers"] = sorted(set(man["layers"]) | set(layers))
    tmp = cpu_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(man, indent=1))
    os.replace(tmp, man_path)
    return cpu_dir


def main():
    from models.demos.blackhole.nc95 import config as C

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layers", nargs="+", required=True)
    p.add_argument("--device-cache", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    print(build(a.device_cache or C.cache_dir(2), a.layers, a.out))


if __name__ == "__main__":
    main()
