# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N34 B1: the host store of prefix-cache restore points (q38fn's W17b host checkpoints and W19 host swap as one store;
design in the note `2026-12-20 - nc95 n34 prefix cache scoping`).

Two halves:

* **HostStore** (host only): restore points (tt/prefix.Point) keyed by (h, prefix_key of tokens [0, h)), each with its
  payload -- the GDP snapshot (host tensors), the target's hidden row h-1, and a reference to a KV image (the DSA / MTP
  K / V / IK rows [0, >= h), shared by the points of one history) -- in one LRU under a byte budget (default 32 GiB,
  q38fn W19's `host_gib`). Pinned entries (a restore in progress) are never evicted; a KV image is freed with its last
  point. Lookup is the longest matching point (tt/prefix.choose takes the store as its `index`).

* **Device transfers** (v1: whole tensors, blocking, CQ 0): GDP states (fused: S^T fp32 + the bf16 conv window;
  composed: S + 3 conv rows) and DSA caches (K, V, IK of the 8 target layers + the MTP drafter layer) to host tensors
  of the same spec (ttnn.allocate_tensor_on_host) and back in place (the device buffers keep their addresses: captured
  traces stay valid). GDP access settles a pending folded commit first (N29: tt/gdp.settle when present; without it
  a pending state is an error). v1 copies whole cache tensors (all max_ctx rows, both cards' replicas); a row-range
  gather (B3) would copy only the missing blocks.

Nothing here runs a model; the caller (B2: prefill / LaneDriver) decides when to save and what to restore.
"""

from __future__ import annotations

import time
from collections import OrderedDict
from dataclasses import dataclass, field

from models.demos.blackhole.nc95.tt.prefix import ChainKeys, Point

GIB = 1 << 30
DEFAULT_BUDGET = 32 * GIB


# ------------------------------------------------------------------------------------------------------ the store


@dataclass
class KVImage:
    """Host copy of a lane's DSA / MTP caches whose rows [0, rows) hold the history the referencing points share."""

    tensors: list
    rows: int
    nbytes: int
    refs: int = 0
    stored: bool = False


@dataclass
class Entry:
    point: Point
    gdp: list | None  # host tensors (save_gdp), None in host-only tests
    nbytes: int  # host bytes of this entry's own payload (GDP + hidden); the KV image is counted once, by itself
    hidden: object = None
    kv: KVImage | None = None
    pins: int = 0


@dataclass
class StoreStats:
    puts: int = 0
    rejected: int = 0
    evicted: int = 0
    images_freed: int = 0
    lookups: int = 0
    hits: int = 0
    meta: dict = field(default_factory=dict)


class StoreFull(Exception):
    pass


class HostStore:
    """Restore points with payloads in one LRU under `budget` bytes (q38fn W19: `host_gib`, LRU, pinned in-use entries)."""

    def __init__(self, seg: int, budget: int = DEFAULT_BUDGET):
        self.seg, self.budget = seg, int(budget)
        self.entries: OrderedDict[tuple[int, bytes], Entry] = OrderedDict()  # oldest first
        self.used = 0
        self.stats = StoreStats()

    # ---------------------------------------------------------------------------------------------- accounting
    def _image_cost(self, kv: KVImage | None) -> int:
        return kv.nbytes if kv is not None and not kv.stored else 0

    def reserve(self, nbytes: int, keep: tuple = ()) -> bool:
        """Evict least-recently-used unpinned entries (not those in `keep`) until `nbytes` more fit."""
        if nbytes > self.budget:
            return False
        while self.used + nbytes > self.budget:
            victim = next((k for k, e in self.entries.items() if e.pins == 0 and k not in keep), None)
            if victim is None:
                return False
            self._drop(victim)
            self.stats.evicted += 1
        return True

    def _drop(self, k):
        e = self.entries.pop(k)
        self.used -= e.nbytes
        if e.kv is not None:
            e.kv.refs -= 1
            if e.kv.refs == 0:
                self.used -= e.kv.nbytes
                e.kv.stored = False
                e.kv.tensors = None
                self.stats.images_freed += 1

    # ---------------------------------------------------------------------------------------------- put / get
    def put(self, point: Point, gdp=None, nbytes: int = 0, *, hidden=None, kv: KVImage | None = None) -> bool:
        """Add (or replace) a point. `nbytes`: its GDP + hidden host bytes; `kv` (optional): the KV image holding
        rows [0, >= point.h) of its history (counted once, at its first point). False: it does not fit (not stored)."""
        assert kv is None or kv.rows >= point.h, (kv.rows, point.h)
        k = (point.h, point.key)
        if k in self.entries:
            assert self.entries[k].pins == 0, "replacing a pinned point"
            self._drop(k)
        keep = () if kv is None else tuple(kk for kk, e in self.entries.items() if e.kv is kv)
        if not self.reserve(nbytes + self._image_cost(kv), keep=keep):
            self.stats.rejected += 1
            return False
        if kv is not None:
            if not kv.stored:
                kv.stored = True
                self.used += kv.nbytes
            kv.refs += 1
        self.entries[k] = Entry(point, gdp, int(nbytes), hidden, kv)
        self.used += int(nbytes)
        self.stats.puts += 1
        return True

    def lookup(self, tokens, *, max_h: int | None = None, kinds=("grid", "prompt", "turn"), lane: int | None = None):
        """The point with the largest h < len(tokens) whose key matches and whose KV is reachable (a host image, or
        the rows of `lane` itself); touches it (LRU). Same contract as tt/prefix.PointIndex.lookup (returns a Point)."""
        e = self.lookup_entry(tokens, max_h=max_h, kinds=kinds, lane=lane)
        return None if e is None else e.point

    def lookup_entry(self, tokens, *, max_h=None, kinds=("grid", "prompt", "turn"), lane=None) -> Entry | None:
        self.stats.lookups += 1
        limit = len(tokens) - 1 if max_h is None else min(max_h, len(tokens) - 1)
        keys = ChainKeys(tokens, self.seg)
        for h in sorted({h for h, _ in self.entries if h <= limit}, reverse=True):
            k = (h, keys.key(h))
            e = self.entries.get(k)
            if e is None or e.point.kind not in kinds or not self._reachable(e, lane):
                continue
            self.entries.move_to_end(k)
            self.stats.hits += 1
            return e
        return None

    @staticmethod
    def _reachable(e: Entry, lane) -> bool:
        return e.kv is not None or (lane is not None and e.point.where == f"lane:{lane}")

    class _Pin:
        def __init__(self, e):
            self.e = e

        def __enter__(self):
            self.e.pins += 1
            return self.e

        def __exit__(self, *exc):
            self.e.pins -= 1

    def pinned(self, e: Entry):
        """`with store.pinned(entry):` -- not evicted while a restore reads it"""
        return HostStore._Pin(e)

    # ---------------------------------------------------------------------------------------------- lanes
    def lane_points(self, lane: int) -> list[Entry]:
        return [e for e in self.entries.values() if e.point.where == f"lane:{lane}"]

    def spill_lane(self, lane: int, kv: KVImage | None, above: int = -1) -> int:
        """The lane takes another sequence. With `kv` (its caches, copied to the host): its points with h <= kv.rows
        move to the host and share the image; the rest (and all of them without `kv`) are dropped. Returns the number
        kept. The image is counted once; if it does not fit, the lane's points are dropped.
        above (N35): only the lane's points with h > above (a lane-mode prefill keeps rows < above and rewrites the
        rest); the others stay the lane's."""
        mine = [(k, e) for k, e in self.entries.items() if e.point.where == f"lane:{lane}" and e.point.h > above]
        keep = [(k, e) for k, e in mine if kv is not None and e.point.h <= kv.rows]
        kept = {k for k, _ in keep}
        for k, _ in mine:
            if k not in kept:
                self._drop(k)
        if not keep:
            return 0
        if not self.reserve(self._image_cost(kv), keep=tuple(k for k, _ in keep)):
            for k, _ in keep:
                self._drop(k)
            self.stats.rejected += 1
            return 0
        kv.stored = True
        self.used += kv.nbytes
        for _, e in keep:
            e.kv, e.point.where = kv, "host"
            kv.refs += 1
        return len(keep)

    def drop_lane(self, lane: int):
        self.spill_lane(lane, None)


# ------------------------------------------------------------------------------------------------------ device side


def gdp_states(model, st) -> list:
    """the GDP layer states of one sequence state (a model.new_state() dict) in block order"""
    return [st["layers"][bi] for bi, L in sorted(model.layers.items()) if L["kind"] == "gdp"]


def dsa_states(model, st) -> list:
    """the DSA cache dicts (k, v, ik) of one sequence state: the target layers in block order, then the MTP drafter's"""
    out = [st["layers"][bi] for bi, L in sorted(model.layers.items()) if L["kind"] == "dsa"]
    if "mtp" in st:
        out.append(st["mtp"])
    return out


def settle(states):
    """N29: a GDP state with a pending folded commit holds the verify's last-row S / window; settle it before reading
    or overwriting S / win. Uses tt/gdp.settle when this tree has it; otherwise no state may be pending."""
    from models.demos.blackhole.nc95.tt import gdp

    fn = getattr(gdp, "settle", None)
    if fn is not None:
        fn(states)
    bad = [i for i, s in enumerate(states) if dict.get(s, "pend") is not None]
    if bad:
        raise RuntimeError(f"GDP states {bad} still have a pending folded commit (N29): cannot snapshot / restore")


def gdp_tensors(s) -> list:
    """the persistent tensors of one GDP state (after settle): fused [S^T, win], composed [S, conv0, conv1, conv2]"""
    return [s["S"], s["win"]] if dict.get(s, "fused") else [s["S"], *s["conv"]]


def dsa_tensors(s) -> list:
    """the persistent cache tensors of one DSA state: K, V, IK, and (N30 KVP) the packed [V|K] cache, which holds the
    rows the decode / select paths read (K / V are then only its small dense-prefill copy)"""
    return [s["k"], s["v"], s["ik"]] + ([s["kvp"]] if "kvp" in s else [])


def tensor_bytes(t) -> int:
    """host bytes of a device tensor's copy: its padded volume x element size, one buffer per mesh device"""
    n = t.device().get_num_devices() if hasattr(t.device(), "get_num_devices") else 1
    return int(t.volume()) * int(t.element_size()) * n


class Transfers:
    """Whole-tensor host copies (v1). `timings` collects (what, bytes, seconds) per call."""

    def __init__(self, mesh, cq_id: int = 0):
        self.mesh, self.cq_id = mesh, cq_id
        self.timings: list[tuple[str, int, float]] = []

    def to_host(self, tensors, host=None, what="d2h") -> list:
        import ttnn

        t0 = time.perf_counter()
        if host is None:
            host = [ttnn.allocate_tensor_on_host(t.spec, self.mesh) for t in tensors]
        for t, h in zip(tensors, host, strict=True):
            ttnn.copy_device_to_host_tensor(t, h, blocking=True, cq_id=self.cq_id)
        self.timings.append((what, self.nbytes(tensors), time.perf_counter() - t0))
        return host

    def to_device(self, host, tensors, what="h2d"):
        import ttnn

        t0 = time.perf_counter()
        for h, t in zip(host, tensors, strict=True):
            ttnn.copy_host_to_device_tensor(h, t, cq_id=self.cq_id)
        ttnn.synchronize_device(self.mesh)
        self.timings.append((what, self.nbytes(tensors), time.perf_counter() - t0))

    @staticmethod
    def nbytes(tensors) -> int:
        return sum(tensor_bytes(t) for t in tensors)

    # -------------------------------------------------------------------------------------------- GDP
    def save_gdp(self, states, host=None) -> tuple[list, int]:
        """settle, then every state's tensors to host; returns (host tensors flat, bytes)"""
        settle(states)
        ts = [t for s in states for t in gdp_tensors(s)]
        return self.to_host(ts, host, "gdp_d2h"), self.nbytes(ts)

    def restore_gdp(self, host, states):
        """settle (a pending commit is applied, then overwritten), then the host copies into the states in place.
        The verify snapshots ("snap" / "hist") are stale afterwards: the caller's lane rollback window is 0."""
        settle(states)
        self.to_device(host, [t for s in states for t in gdp_tensors(s)], "gdp_h2d")

    # -------------------------------------------------------------------------------------------- KV
    def save_kv(self, states, rows: int, host=None) -> KVImage:
        """the DSA / MTP caches to a KV image whose rows [0, rows) are valid (v1: whole tensors)"""
        ts = [t for s in states for t in dsa_tensors(s)]
        h = self.to_host(ts, host, "kv_d2h")
        return KVImage(h, rows, self.nbytes(ts))

    def restore_kv(self, image: KVImage, states):
        assert image.tensors is not None, "KV image was freed"
        self.to_device(image.tensors, [t for s in states for t in dsa_tensors(s)], "kv_h2d")
