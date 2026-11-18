# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Build and check the topology-free BF4 expert-group cache (``ttnn/bf4.py`` ``Qwen38BF4GroupCache``) on the host.

No mesh is opened: ttnn's host BF4 conversion only needs a MetalContext, which the simulator provides, so run with
``TT_METAL_SIMULATOR=/data/config/libttsim_bh.so`` (the tool refuses to run without it unless ``--allow-hardware``).

    convert --root R [--layers 0,1 | --all] [--workers N]   convert layers (backbone indices; ``mtp`` for the MTP layer)
    verify  --root R [--layers ...] [--experts all|N,...] [--full-hash] [--decode N]
            re-pack experts one at a time (E=1, the EP4 cache's admission packing) and compare bytes; ``--decode``
            also decodes N experts from the bytes and compares them with ``bfp4_round`` of the checkpoint
    info    --root R                                         the cache directory, identity key and converted layers
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

DEFAULT_ROOT = "/data/models/qwen38-cache/caches"
DEFAULT_RING_SIZE = 8  # the DRAM bank count of these p150s


def _parse_layers(text: str | None, all_layers: bool) -> list[tuple[str, int]]:
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import MOE_LAYER_KEYS

    if all_layers:
        return list(MOE_LAYER_KEYS)
    keys = []
    for item in (text or "").split(","):
        item = item.strip()
        if not item:
            continue
        if item == "mtp":
            keys.append(("mtp", 0))
        elif "-" in item:
            start, end = (int(value) for value in item.split("-"))
            keys.extend(("backbone", index) for index in range(start, end + 1))
        else:
            keys.append(("backbone", int(item)))
    return keys


def _open(root: str, ring_size: int, checkpoint_root: str):
    from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import BF4GroupCacheIdentity, Qwen38BF4GroupCache

    checkpoint = Qwen38Checkpoint(checkpoint_root)
    cache = Qwen38BF4GroupCache(root, BF4GroupCacheIdentity.for_ring(ring_size))
    return checkpoint, cache


_WORKER = {}


def _worker_init(root: str, ring_size: int, checkpoint_root: str, threads: int) -> None:
    import torch

    torch.set_num_threads(threads)
    _WORKER["state"] = _open(root, ring_size, checkpoint_root)


def _worker_convert(key: tuple[str, int]) -> tuple[tuple[str, int], float, str | None]:
    checkpoint, cache = _WORKER["state"]
    started = time.monotonic()
    try:
        cache.convert_layer(checkpoint, *key)
    except BaseException as error:  # reported to the parent; one layer's failure does not stop the others
        return key, time.monotonic() - started, f"{type(error).__name__}: {error}"
    return key, time.monotonic() - started, None


def convert(args) -> int:
    keys = _parse_layers(args.layers, args.all)
    checkpoint, cache = _open(args.root, args.ring_size, args.checkpoint)
    todo = [key for key in keys if cache.record(*key) is None]
    print(f"cache {cache.root}: {len(keys) - len(todo)} of {len(keys)} requested layers already converted", flush=True)
    if not todo:
        return 0
    started = time.monotonic()
    failures = 0
    threads = max(1, (os.cpu_count() or 8) // max(1, args.workers))
    if args.workers <= 1:
        _WORKER["state"] = (checkpoint, cache)
        results = map(_worker_convert, todo)
    else:
        pool = multiprocessing.get_context("spawn").Pool(
            args.workers, initializer=_worker_init, initargs=(args.root, args.ring_size, args.checkpoint, threads)
        )
        results = pool.imap_unordered(_worker_convert, todo)
    for done, (key, seconds, error) in enumerate(results, start=1):
        status = "ok" if error is None else f"FAILED {error}"
        failures += error is not None
        elapsed = time.monotonic() - started
        print(
            f"[{done}/{len(todo)}] {key[0]} layer {key[1]}: {status} ({seconds:.1f} s, {elapsed:.0f} s total)",
            flush=True,
        )
    if args.workers > 1:
        pool.close()
        pool.join()
    return 1 if failures else 0


def verify(args) -> int:
    import torch

    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_reference_corpus import bfp4_round
    from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38MoEWeights
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import _fresh_expert_bf4_bytes, decode_expert
    from models.demos.blackhole.qwen38_flash_next.ttnn import bf4_pack
    import tempfile

    keys = _parse_layers(args.layers, args.all)
    checkpoint, cache = _open(args.root, args.ring_size, args.checkpoint)
    if args.experts == "all":
        experts = list(range(512))
    else:
        experts = [int(value) for value in args.experts.split(",")]
    status = 0
    for key in keys:
        started = time.monotonic()
        cache.verify_layer(*key, full_hash=args.full_hash)
        mismatches = []
        with tempfile.TemporaryDirectory(prefix="bf4-verify-") as scratch:
            for expert in experts:
                fresh = _fresh_expert_bf4_bytes(
                    checkpoint,
                    None,
                    namespace=key[0],
                    layer_index=key[1],
                    expert=expert,
                    ring_size=args.ring_size,
                    scratch=Path(scratch),
                )
                cached = cache.expert_bytes(*key, expert)
                if any(fresh[name] != cached[name] for name in bf4_pack.TENSOR_NAMES):
                    mismatches.append(expert)
        decoded = 0
        if args.decode:
            if key[0] == "backbone":
                weights = Qwen38MoEWeights(checkpoint, None, layer_index=key[1], tp_size=4)
            else:
                weights = Qwen38MoEWeights(checkpoint, None, mtp_layer_index=key[1], tp_size=4)
            for expert in torch.linspace(0, 511, args.decode).round().long().tolist():
                raw = cache.expert_bytes(*key, expert)
                values = decode_expert(raw["w0_w1"], raw["w2"], ring_size=args.ring_size)
                source = weights.expert(expert)
                gate_up = bfp4_round(source.gate_up).float()
                down = bfp4_round(source.down).float()
                exact = (
                    torch.equal(values["gate_t"], gate_up[:640].T)
                    and torch.equal(values["up_t"], gate_up[640:].T)
                    and torch.equal(values["down_t"], down.T)
                )
                if not exact:
                    mismatches.append(f"decode:{expert}")
                decoded += 1
        seconds = time.monotonic() - started
        verdict = "OK" if not mismatches else f"MISMATCH {mismatches[:16]}"
        print(
            f"{key[0]} layer {key[1]}: {len(experts)} experts byte-compared, {decoded} decoded vs bfp4_round: "
            f"{verdict} ({seconds:.1f} s)",
            flush=True,
        )
        status |= bool(mismatches)
    return status


def info(args) -> int:
    _checkpoint, cache = _open(args.root, args.ring_size, args.checkpoint)
    converted = cache.converted_layers()
    print(json.dumps({"root": str(cache.root), "key": cache.identity.key, "converted": len(converted)}, indent=2))
    for key in converted:
        record = cache.record(*key)
        print(key, {name: (entry["data_offset"], entry["bytes"]) for name, entry in record.files.items()})
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("convert", "verify", "info"))
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--checkpoint", default=os.environ.get("QWEN38_CHECKPOINT", "/data/models/Qwen3.8-Flash-Next"))
    parser.add_argument("--ring-size", type=int, default=DEFAULT_RING_SIZE)
    parser.add_argument("--layers", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--experts", default="0,127,128,255,256,383,384,511")
    parser.add_argument("--full-hash", action="store_true")
    parser.add_argument("--decode", type=int, default=0)
    parser.add_argument("--allow-hardware", action="store_true")
    args = parser.parse_args(argv)
    if args.command != "info" and not os.environ.get("TT_METAL_SIMULATOR") and not args.allow_hardware:
        print("set TT_METAL_SIMULATOR (ttnn's host BF4 conversion opens a MetalContext)", file=sys.stderr)
        return 2
    return {"convert": convert, "verify": verify, "info": info}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
