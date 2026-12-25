# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 N38: host images of the N16 banked expert layout (``tt/fused/xlayout``), host only (no ttnn import).

The device builds the banked layout at load (``xlayout.relayout``: a tile copy of the interleaved cache tensor). A
cached / streamed layer never holds the full interleaved tensor on the device, so its banked bytes come from the host:

- the **full-layer image** (256 experts of a card) is the prefill stream's source (one whole-tensor write into a bank
  buffer of the resident layer's shape) and the CPU kernel's source (N38 S4 banked addressing mode);
- **one expert's runs** (:func:`expert_runs`) are the slot upload's source: with ``U % 8 == 0`` (w1 U = 128, w2 U = 96)
  an expert's units fill one contiguous run per bank, at the same offset in every bank.

Layout (``xlayout``): a [1, E, K, N] bfp4_b matrix = E x (KT x NT) tiles is cut into units (column block j of BW
columns x k part p of KT / KS tiles), u = j * KS + p, U = (NT / BW) * KS per expert, unit tiles [kt][c] (order 0) or
[c][kt] (order 1). Global unit g = e * U + u sits in bank g % 8 at byte offset (g // 8) * unit_tiles * 576.

Image bytes = the bank buffers concatenated bank-major, each ``bank_units * unit_tiles * 576`` bytes (the tile order
of ``xlayout.bank_buffer``'s [1, 1, 32, 32 * per_bank * 8] WIDTH_SHARDED tensor: shard b = tile columns
[b * per_bank, (b + 1) * per_bank)). The interleaved source (the weight cache's tensorbin shard of a card) holds each
expert's tiles in row-major tile order: tile (e, kt, n) at index (e * KT + kt) * NT + n.

Files (:func:`build`): ``<root>/<cache key>/<name>.c<card>.banked`` (name e.g. ``L18.moe.w1``) plus ``manifest.json``.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BANKS = 8
TB = 576  # bfp4_b tile bytes
LAT, HID = 768, 4096
CARD_EXPERTS = 256
FORMAT = "nc95-banked-v1"
ROOT = "/data/models/nc95-cache/banked"
W2_Q = 4  # experts_idx.Q: w2 k quarters (KS)


@dataclass(frozen=True)
class Layout:
    """``xlayout.Layout`` (same fields and math; no ttnn)."""

    E: int
    KT: int
    NT: int
    BW: int
    KS: int
    order: int = 0

    @property
    def U(self) -> int:
        return (self.NT // self.BW) * self.KS

    @property
    def unit_tiles(self) -> int:
        return self.BW * self.KT // self.KS

    @property
    def unit_bytes(self) -> int:
        return self.unit_tiles * TB

    @property
    def bank_units(self) -> int:
        return -(-self.E * self.U // BANKS)

    @property
    def bank_bytes(self) -> int:
        return self.bank_units * self.unit_bytes

    @property
    def image_bytes(self) -> int:
        return BANKS * self.bank_bytes

    def unit(self, e: int, j: int, p: int) -> tuple[int, int]:
        g = e * self.U + j * self.KS + p
        return g % BANKS, (g // BANKS) * self.unit_bytes

    def tile(self, e: int, kt: int, n: int) -> tuple[int, int]:
        kp = self.KT // self.KS
        j, c, p, k = n // self.BW, n % self.BW, kt // kp, kt % kp
        bank, off = self.unit(e, j, p)
        local = k * self.BW + c if self.order == 0 else c * kp + k
        return bank, off + local * TB

    def with_experts(self, E: int) -> "Layout":
        return Layout(E, self.KT, self.NT, self.BW, self.KS, self.order)


def matrix_layout(kind: str, E: int = CARD_EXPERTS) -> Layout:
    """The layouts ``MoELayer`` banks (``relayout(w1, 1, 1, 0)``, ``relayout(w2, 1, experts_idx.Q, 0)``)."""

    if kind == "w1":
        return Layout(E, LAT // 32, HID // 32, 1, 1, 0)
    if kind == "w2":
        return Layout(E, HID // 32, LAT // 32, 1, W2_Q, 0)
    raise ValueError(f"kind must be w1 or w2, got {kind!r}")


def banked_image(tiles: np.ndarray, lay: Layout) -> np.ndarray:
    """Interleaved tiles of E experts (uint8, ``E * KT * NT * 576`` bytes, row-major tile order per expert) -> the
    banked image (uint8 ``[8, bank_bytes]``; pad units past ``E * U`` are zero)."""

    E, KT, NT, BW, KS = lay.E, lay.KT, lay.NT, lay.BW, lay.KS
    kp = KT // KS
    assert NT % BW == 0 and KT % KS == 0, lay
    t = np.ascontiguousarray(tiles, dtype=np.uint8).reshape(E, KS, kp, NT // BW, BW, TB)  # e, p, k, j, c, byte
    axes = (0, 3, 1, 2, 4, 5) if lay.order == 0 else (0, 3, 1, 4, 2, 5)  # unit (e, j, p), tiles [k][c] or [c][k]
    units = t.transpose(axes).reshape(E * lay.U, lay.unit_bytes)
    out = np.zeros((lay.bank_units * BANKS, lay.unit_bytes), dtype=np.uint8)
    out[: E * lay.U] = units
    # global unit g -> bank g % 8, row g // 8
    return np.ascontiguousarray(out.reshape(lay.bank_units, BANKS, lay.unit_bytes).transpose(1, 0, 2)).reshape(
        BANKS, lay.bank_bytes
    )


def interleaved_from_image(image: np.ndarray, lay: Layout) -> np.ndarray:
    """The inverse of :func:`banked_image` (for checks): uint8 ``E * KT * NT * 576`` row-major tiles."""

    E, KT, NT, BW, KS = lay.E, lay.KT, lay.NT, lay.BW, lay.KS
    kp = KT // KS
    units = np.asarray(image, np.uint8).reshape(BANKS, lay.bank_units, lay.unit_bytes).transpose(1, 0, 2)
    units = units.reshape(lay.bank_units * BANKS, lay.unit_bytes)[: E * lay.U]
    if lay.order == 0:
        t = units.reshape(E, NT // BW, KS, kp, BW, TB).transpose(0, 2, 3, 1, 4, 5)
    else:
        t = units.reshape(E, NT // BW, KS, BW, kp, TB).transpose(0, 2, 4, 1, 3, 5)
    return np.ascontiguousarray(t).reshape(-1)


def expert_runs(lay: Layout, e: int) -> list[tuple[int, int, int]]:
    """Expert (or slot) ``e``'s bytes in a banked tensor of layout ``lay``: per bank ``(bank, byte offset within the
    bank, size)``, one contiguous run each (requires ``U % 8 == 0``)."""

    if lay.U % BANKS:
        raise ValueError(f"{lay}: U = {lay.U} is not a multiple of {BANKS}: an expert is not one run per bank")
    if not 0 <= e < lay.E:
        raise ValueError(f"expert {e} outside [0, {lay.E})")
    per = lay.U // BANKS
    return [(b, e * per * lay.unit_bytes, per * lay.unit_bytes) for b in range(BANKS)]


def expert_bytes(image: np.ndarray, lay: Layout, e: int) -> np.ndarray:
    """Expert ``e``'s runs of an image, concatenated bank by bank (uint8 [8, run])."""

    img = np.asarray(image).reshape(BANKS, lay.bank_bytes)
    return np.stack([img[b, o : o + n] for b, o, n in expert_runs(lay, e)])


def put_expert(image: np.ndarray, lay: Layout, slot: int, runs: np.ndarray) -> None:
    """Write one expert's per-bank runs (from :func:`expert_bytes` of another image) into slot ``slot`` (the device
    slot copy's effect, host reference)."""

    img = image.reshape(BANKS, lay.bank_bytes)
    for (b, o, n), r in zip(expert_runs(lay, slot), runs):
        img[b, o : o + n] = r


def slot_image(full: np.ndarray, full_lay: Layout, experts, slots: int) -> np.ndarray:
    """The banked image of a ``slots``-expert slot tensor holding ``experts[s]`` (local ids of ``full``'s card) in slot
    s (the rest zero): the warm fill's source."""

    lay = full_lay.with_experts(slots)
    out = np.zeros((BANKS, lay.bank_bytes), dtype=np.uint8)
    for s, e in enumerate(experts):
        put_expert(out, lay, s, expert_bytes(full, full_lay, int(e)))
    return out


# ---------------------------------------------------------------- files


def default_dir(device_cache: str) -> Path:
    return Path(ROOT) / Path(device_cache).name


def image_path(out_dir, name: str, card: int) -> Path:
    return Path(out_dir) / f"{name}.c{card}.banked"


def card_shards(path: str | Path, kind: str) -> list[tuple[int, int]]:
    """(file offset, size) of a TP2 expert tensorbin's card shards in mesh order, validated."""

    from models.demos.blackhole.qwen38_flash_next.cpu.cache_format import DTYPE_BFLOAT4_B, read_tensorbin_header

    h = read_tensorbin_header(path)
    shape = (1, CARD_EXPERTS, LAT, HID) if kind == "w1" else (1, CARD_EXPERTS, HID, LAT)
    size = CARD_EXPERTS * LAT * HID // 1024 * TB
    if tuple(h.shape) != shape or h.dtype != DTYPE_BFLOAT4_B or any(s.size != size for s in h.shards):
        raise ValueError(f"{path}: shape {h.shape} dtype {h.dtype}, expected {shape} bfloat4_b, {size} B per shard")
    return [(s.offset, s.size) for s in sorted(h.shards, key=lambda s: s.mesh_coordinate)]


def write_matrix(src: str | Path, kind: str, out_dir: Path, name: str) -> list[Path]:
    """One expert matrix's banked images, one file per card (skipped when present with the right size)."""

    lay = matrix_layout(kind)
    paths = []
    mm = np.memmap(src, np.uint8, mode="r")
    for card, (offset, size) in enumerate(card_shards(src, kind)):
        dst = image_path(out_dir, name, card)
        paths.append(dst)
        if dst.exists() and dst.stat().st_size == lay.image_bytes:
            continue
        img = banked_image(np.asarray(mm[offset : offset + size]), lay)
        tmp = dst.with_suffix(".tmp")
        img.tofile(tmp)
        os.replace(tmp, dst)
    return paths


def build(device_cache: str, layers: list[str], out: str | None = None) -> Path:
    """Banked images of ``layers`` (checkpoint MoE names such as ``L18``) from the device weight cache."""

    out_dir = Path(out) if out else default_dir(device_cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    for layer in layers:
        for kind in ("w1", "w2"):
            name = f"{layer}.moe.{kind}"
            write_matrix(Path(device_cache) / f"{name}.tensorbin", kind, out_dir, name)
        print(f"{layer}: done", flush=True)
    man_path = out_dir / "manifest.json"
    man = json.loads(man_path.read_text()) if man_path.exists() else {"format": FORMAT, "source": device_cache, "layers": []}
    if man["format"] != FORMAT or man["source"] != device_cache:
        raise ValueError(f"{man_path}: {man['format']} from {man['source']}, not {FORMAT} from {device_cache}")
    man["layers"] = sorted(set(man["layers"]) | set(layers))
    tmp = out_dir / "manifest.json.tmp"
    tmp.write_text(json.dumps(man, indent=1))
    os.replace(tmp, man_path)
    return out_dir


def main():
    from models.demos.blackhole.nc95 import config as C

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layers", nargs="+", required=True, help="checkpoint MoE layer names, e.g. L18 L21")
    p.add_argument("--device-cache", default=None)
    p.add_argument("--out", default=None)
    a = p.parse_args()
    print(build(a.device_cache or C.cache_dir(2), a.layers, a.out))


if __name__ == "__main__":
    main()
