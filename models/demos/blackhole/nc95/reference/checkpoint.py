# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Zero-copy reader for the native Mistral consolidated safetensors of nc95.

The shards are memory-mapped; tensors come back as torch views over the page cache (no copy), so the
48 GB of packed MXFP4 experts are read on demand. Only plain safetensors parsing (8-byte header length +
JSON header) is used: no code from the download is executed.
"""

import json
import os
import struct

import numpy as np
import torch

DEFAULT_DIR = "/data/models/NemoChonk-Nano-95B-A7B-Preview"

_DTYPES = {
    "BF16": (np.int16, torch.bfloat16),
    "F32": (np.float32, torch.float32),
    "U8": (np.uint8, torch.uint8),
}


class Checkpoint:
    def __init__(self, path: str = DEFAULT_DIR):
        self.path = path
        with open(os.path.join(path, "params.json")) as f:
            self.params = json.load(f)
        self._index = {}
        self._maps = []
        shards = sorted(p for p in os.listdir(path) if p.startswith("consolidated-") and p.endswith(".safetensors"))
        for shard in shards:
            fn = os.path.join(path, shard)
            with open(fn, "rb") as f:
                (n,) = struct.unpack("<Q", f.read(8))
                header = json.loads(f.read(n))
            header.pop("__metadata__", None)
            mm = np.memmap(fn, dtype=np.uint8, mode="r")
            self._maps.append(mm)
            for name, meta in header.items():
                self._index[name] = (len(self._maps) - 1, 8 + n, meta)

    def __contains__(self, name: str) -> bool:
        return name in self._index

    def names(self):
        return self._index.keys()

    def meta(self, name: str):
        return self._index[name][2]

    def get(self, name: str) -> torch.Tensor:
        """Read-only zero-copy view (bf16 / f32 / u8)."""
        i, base, meta = self._index[name]
        a, b = meta["data_offsets"]
        npdt, tdt = _DTYPES[meta["dtype"]]
        raw = self._maps[i][base + a : base + b].view(npdt).reshape(meta["shape"])
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # non-writable numpy view: we never write
            t = torch.from_numpy(raw)
        return t.view(tdt) if tdt == torch.bfloat16 else t

    def f32(self, name: str) -> torch.Tensor:
        return self.get(name).float()


def blocks_of_sublayers(pattern: str) -> list[int]:
    """Sublayer index -> decoder block index (common/layer_pattern.py: blocks_of_sublayers)."""
    out, b = [], -1
    for ch in pattern:
        if ch in "M*":
            b += 1
        out.append(b)
    return out


def parse_blocks(pattern: str):
    """Blocks of one mixer ('gdp' | 'dsa') and an optional ffn ('none' | 'dense' | 'moe'), with the sublayer
    index of each part (the checkpoint stores an 'E' under the index of the mixer before it, a '-' under its
    own index)."""
    blocks = []
    for i, ch in enumerate(pattern):
        if ch in "M*":
            blocks.append({"mixer": "gdp" if ch == "M" else "dsa", "mixer_idx": i, "ffn": "none", "ffn_idx": None})
        elif ch in "-E":
            assert blocks and blocks[-1]["ffn"] == "none", (i, ch)
            blocks[-1]["ffn"] = "dense" if ch == "-" else "moe"
            blocks[-1]["ffn_idx"] = i
        else:
            raise ValueError(ch)
    return blocks
