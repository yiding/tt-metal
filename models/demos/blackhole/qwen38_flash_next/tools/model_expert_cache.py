# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Build or check the routed-expert cache of a model at other than the reference dims (``ttnn/model_experts.py``).

ttnn's host block-float conversion needs a MetalContext: run under ``TT_METAL_SIMULATOR`` (no cards, no lock).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so QWEN38_MODEL=<key> python -m \\
        models.demos.blackhole.qwen38_flash_next.tools.model_expert_cache convert --all \\
        --checkpoint <dir> --cache-root <root>/caches [--dtype bf4|bf8] [--ring 8]

``status`` lists the recorded layers; ``verify`` re-hashes them.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("convert", "status", "verify"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cache-root", type=Path, required=True, help="the caches directory")
    parser.add_argument("--dtype", choices=("bf4", "bf8"), default=None, help="default: QWEN38_EXPERT_DTYPE or bf4")
    parser.add_argument("--ring", type=int, default=8)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--layers", default="", help="flat MoE layer numbers, e.g. 0,1,40 (the MTP layer is last)")
    args = parser.parse_args(argv)

    if args.action == "convert" and not os.environ.get("TT_METAL_SIMULATOR"):
        parser.error("convert runs ttnn's host conversion: set TT_METAL_SIMULATOR (it must not open the cards)")

    from models.demos.blackhole.qwen38_flash_next.ttnn import model_experts

    if model_experts.DIMS.manifest.reference_dims:
        parser.error("the reference model's experts use tools/bf4_group_cache.py")
    expert_dtype = (
        model_experts.expert_dtype_from_env() if args.dtype is None else model_experts.EXPERT_DTYPES[args.dtype]
    )
    cache = model_experts.model_expert_cache(args.cache_root, args.ring, expert_dtype)
    if args.all or not args.layers:
        keys = model_experts.MOE_LAYER_KEYS
    else:
        keys = tuple(model_experts.moe_layer_key(int(part)) for part in args.layers.split(","))
    print(json.dumps({"cache": str(cache.root), "dtype": expert_dtype.name, "layers": len(keys)}), flush=True)

    if args.action == "status":
        print(json.dumps({"converted": [list(key) for key in cache.converted_layers()]}))
        return 0
    if args.action == "verify":
        for key in keys:
            cache.verify_layer(*key, full_hash=True)
            print(json.dumps({"verified": list(key)}), flush=True)
        return 0

    if args.checkpoint is None:
        parser.error("convert needs --checkpoint")
    from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint

    checkpoint = Qwen38Checkpoint(args.checkpoint)
    for key in keys:
        started = time.monotonic()
        existed = cache.record(*key) is not None
        cache.convert_layer(checkpoint, *key)
        print(
            json.dumps({"layer": list(key), "existed": existed, "seconds": round(time.monotonic() - started, 1)}),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
