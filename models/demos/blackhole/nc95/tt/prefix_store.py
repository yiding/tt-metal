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

import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from models.demos.blackhole.nc95.tt.prefix import ChainKeys, Point

GIB = 1 << 30
DEFAULT_BUDGET = 32 * GIB
# N48: row-range KV images (tt/fused/kv_rows through a staging pair allocated at the serving open): an image holds rows
# [0, ceil32(rows)) in CHUNK-row host chunks, one replica (the cards' caches are replicated). "0" = whole tensors (v1).
KV_ROWS = os.environ.get("NC95_PREFIX_KV_ROWS", "1") != "0"
CHUNK = int(os.environ.get("NC95_PREFIX_KV_CHUNK", "1024"))
# validation only: after a row-range save / restore, read the staging back from both cards and compare (replicas equal;
# a restored chunk's rows equal the host chunk)
VERIFY = os.environ.get("NC95_PREFIX_VERIFY", "0") != "0"


def chunk_spans(rows: int, chunk: int = CHUNK) -> list[tuple[int, int]]:
    """the (first row, rows) of the chunks covering rows [0, rows): the last one ends at the 32-row tile holding row
    rows - 1 (its rows past `rows` are copied too: every reader masks by position, the next prefill rewrites them)"""
    assert chunk % 32 == 0 and chunk > 0, chunk
    r32 = -(-int(rows) // 32) * 32
    return [(lo, min(chunk, r32 - lo)) for lo in range(0, r32, chunk)]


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
        self.held: list[Entry] = []  # SP1: points a scheduler was told about; not evicted until its step ran

    # ---------------------------------------------------------------------------------------------- accounting
    def _image_cost(self, kv: KVImage | None) -> int:
        return kv.nbytes if kv is not None and not kv.stored else 0

    def reserve(self, nbytes: int, keep: tuple = ()) -> bool:
        """Evict least-recently-used unpinned entries (not those in `keep`) until `nbytes` more fit."""
        if nbytes > self.budget:
            return False
        while self.used + nbytes > self.budget:
            victim = next((k for k, e in self.entries.items() if e.pins == 0 and k not in keep
                           and not any(e is x for x in self.held)), None)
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

    def lookup_entry(self, tokens, *, max_h=None, kinds=("grid", "prompt", "turn"), lane=None,
                     others: bool = False) -> Entry | None:
        """others (N38 copy-out): also points held only by another lane's rows (PrefixCache copies them out on demand)"""
        self.stats.lookups += 1
        limit = len(tokens) - 1 if max_h is None else min(max_h, len(tokens) - 1)
        keys = ChainKeys(tokens, self.seg)
        for h in sorted({h for h, _ in self.entries if h <= limit}, reverse=True):
            k = (h, keys.key(h))
            e = self.entries.get(k)
            if e is None or e.point.kind not in kinds or not self._reachable(e, lane, others):
                continue
            self.entries.move_to_end(k)
            self.stats.hits += 1
            return e
        return None

    def peek_entry(self, keys, limit: int, floor: int, usable) -> Entry | None:
        """SP1: the point of the prompt behind `keys` (ChainKeys) with the largest h in (floor, limit] for which
        usable(entry); nothing is touched (no LRU move, no counter)"""
        for h in sorted({h for h, _ in self.entries if floor < h <= limit}, reverse=True):
            e = self.entries.get((h, keys.key(h)))
            if e is not None and usable(e):
                return e
        return None

    @staticmethod
    def _reachable(e: Entry, lane, others: bool = False) -> bool:
        """a host image, the rows of `lane` itself, or (others) any lane's rows. N38: a point may be both (a lane's
        rows and an image copied out of them while the lane kept running): its lane reads the rows, others the image"""
        if e.kv is not None or (lane is not None and e.point.where == f"lane:{lane}"):
            return True
        return others and e.point.where.startswith("lane:")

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
        # N38: a point that already has an image (copied out while the lane ran) goes to the host with it, kept or not
        own = [(k, e) for k, e in mine if e.kv is not None]
        for _, e in own:
            e.point.where = "host"
        mine = [(k, e) for k, e in mine if e.kv is None]
        keep = [(k, e) for k, e in mine if kv is not None and e.point.h <= kv.rows]
        kept = {k for k, _ in keep}
        for k, _ in mine:
            if k not in kept:
                self._drop(k)
        if not keep:
            return len(own)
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
        return len(keep) + len(own)

    def attach_image(self, lane: int, kv: KVImage) -> int:
        """N38 copy-out: `kv` holds rows [0, kv.rows) of `lane`'s history, copied while the lane keeps it (the lane's
        rows are read only). The lane's points with h <= kv.rows and no image yet share it and stay the lane's
        (where "lane:<lane>": that lane reads its own rows; every other lane restores from the image). Returns the
        number of points it serves; 0 when it does not fit (nothing attached, the image not stored)."""
        mine = [(k, e) for k, e in self.entries.items()
                if e.point.where == f"lane:{lane}" and e.kv is None and e.point.h <= kv.rows]
        if not mine or not self.reserve(self._image_cost(kv), keep=tuple(k for k, _ in mine)):
            if mine:
                self.stats.rejected += 1
            return 0
        if not kv.stored:
            kv.stored = True
            self.used += kv.nbytes
        for _, e in mine:
            e.kv = kv
            kv.refs += 1
        return len(mine)

    def detach_image(self, e: Entry):
        """N38: a lane-held point gives up its copied-out image (the image goes when no other point holds it)"""
        assert e.point.where.startswith("lane:") and e.kv is not None, e.point
        kv, e.kv = e.kv, None
        kv.refs -= 1
        if kv.refs == 0:
            self.used -= kv.nbytes
            kv.stored = False
            kv.tensors = None
            self.stats.images_freed += 1

    def unlane(self, k):
        """the lane's rows of point `k` are about to be rewritten: a point with an image (N38) becomes a host point,
        any other is dropped"""
        e = self.entries[k]
        if e.kv is not None:
            e.point.where = "host"
        else:
            self._drop(k)

    def drop_lane(self, lane: int):
        self.spill_lane(lane, None)

    def swap_lanes(self, a: int, b: int):
        """N54 S3b packed slots: the histories on lanes `a` and `b` trade lanes (their device rows moved with them):
        every lane-resident point follows its rows. Host points and the images are untouched."""
        if a == b:
            return
        wa, wb = f"lane:{a}", f"lane:{b}"
        for e in self.entries.values():
            if e.point.where == wa:
                e.point.where = wb
            elif e.point.where == wb:
                e.point.where = wa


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


@dataclass
class RowsPayload:
    """N48: a row-range KV image's host data: chunks [(kv host, ik host, first row, rows)] (the staging pair's form,
    one replica; state j at staging rows [j * chunk, j * chunk + rows)), the small dense K / V copies (one replica)"""

    chunks: list
    small: list
    chunk: int


def shared_chunks(base, chunk: int) -> list:
    """N48 step 2: the leading chunks of base = (image, valid) that a new image of the same lane can share: whole
    chunks (chunk rows) ending at or below both `valid` and the image's own rows. A chunk is shared by reference (its
    host tensors are never written after the save); the budget counts every image in full (shared bytes counted twice:
    a safe overcount)."""
    if base is None:
        return []
    img, valid = base
    pl = img.tensors
    if not isinstance(pl, RowsPayload) or pl.chunk != chunk:
        return []
    out = []
    for c in pl.chunks:
        lo, n = c[2], c[3]
        if n != chunk or lo + n > min(int(valid), int(img.rows)) or lo != len(out) * chunk:
            break
        out.append(c)
    return out


def _ndev(t) -> int:
    return t.device().get_num_devices() if hasattr(t.device(), "get_num_devices") else 1


def tensor_bytes(t) -> int:
    """host bytes of a device tensor's copy: its padded volume x element size, one buffer per mesh device"""
    n = t.device().get_num_devices() if hasattr(t.device(), "get_num_devices") else 1
    return int(t.volume()) * int(t.element_size()) * n


class RowStaging:
    """N48: two staging pairs (packed KV bf16 ROW_MAJOR [1, 1, n * chunk, W] + IK bf16 TILE [1, 1, n * chunk, 128], n =
    the DSA states of one lane) for the row-range copies. Allocated at the serving open (before the warm: the prefill
    fit and budgets see it), warmed there (one kv_rows program)."""

    def __init__(self, mesh, n_states: int, width: int, chunk: int = CHUNK):
        import ttnn

        from models.demos.blackhole.nc95.tt.fused import kv_rows

        self.n, self.chunk, self.width = int(n_states), int(chunk), int(width)
        dram = ttnn.DRAM_MEMORY_CONFIG
        self.pairs = [kv_rows.Pair(ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.n * chunk, width]), ttnn.bfloat16,
                                                                  ttnn.ROW_MAJOR_LAYOUT, mesh, dram),
                                   ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, self.n * chunk, kv_rows.IK_WIDTH]),
                                                                  ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, dram))
                      for _ in range(2)]

    def nbytes_device(self) -> int:
        """device bytes per card"""
        return 2 * self.n * self.chunk * (self.width + 128) * 2

    def warm(self):
        """the one kv_rows program (every launch is the same program)"""
        from models.demos.blackhole.nc95.tt.fused import kv_rows

        kv_rows.run([kv_rows.Job(self.pairs[0], 0, self.pairs[1], 0, 32)])

    def free(self):
        import ttnn

        for p in self.pairs:
            ttnn.deallocate(p.kv)
            ttnn.deallocate(p.ik)
        self.pairs = []


def held_rows(s) -> int | None:
    """N54: the logical rows a paged state's lane holds blocks for (min(lane rows, blocks x bs); 0 for a lane with no
    stream); None on a flat cache (every row is there)"""
    pv = s.get("pv") if isinstance(s, dict) else None
    if pv is None:
        return None
    pool = pv.pool
    return min(int(pv.rows), len(pool.lanes.get(pv.lane, ())) * int(pool.bs))


def need_rows(s, rows: int, what: str):
    """N54: refuse a read of logical rows [0, rows) past the rows the state's lane holds (a clear error, never a
    shorter compare)"""
    h = held_rows(s)
    if h is not None and int(rows) > h:
        pv = s["pv"]
        raise ValueError(f"nc95 paged: {what} reads rows [0, {int(rows)}) of lane {pv.lane}, which holds "
                         f"{len(pv.pool.lanes.get(pv.lane, ()))} blocks of {pv.pool.bs} = rows [0, {h})")


def state_runs(s, lo: int, n: int) -> list[tuple[int, int, int]]:
    """N54: logical rows [lo, lo + n) of one DSA state as (logical row, cache row, rows) runs: one run on a flat cache,
    split at the block ends of the lane's table on a paged pool (tt/paged.PageView). Rows past the lane's blocks are
    refused (need_rows)."""
    pv = s.get("pv") if isinstance(s, dict) else None
    if pv is None:
        return [(lo, lo, n)]
    need_rows(s, int(lo) + int(n), "a row copy")
    return pv.pool.runs(pv.lane, lo, n)


def lane_rows(s, x, rows: int | None = None, what: str = "lane_rows"):
    """N54: a host copy x [..., cache rows, w] of a state's kvp / ik as the lane's logical rows (a paged pool is
    gathered through the lane's table, only the rows the lane holds: held_rows; a flat cache is returned as is).
    rows: the caller reads rows [0, rows): refused past the held rows (need_rows); the result then has `rows` rows."""
    pv = s.get("pv") if isinstance(s, dict) else None
    if pv is None:
        return x if rows is None else x[..., : int(rows), :]
    import torch

    h = held_rows(s)
    if rows is not None:
        need_rows(s, rows, what)
        h = int(rows)
    return x[..., torch.tensor([pv.pool.row(pv.lane, g) for g in range(h)], dtype=torch.long), :]


def rows_ok(states, staging) -> bool:
    """the row path applies: a staging pair of this lane's state count and every state packed (kvp + ik)"""
    return (staging is not None and KV_ROWS and len(states) == staging.n
            and all("kvp" in s and int(tuple(s["kvp"].shape)[-1]) == staging.width for s in states))


class Transfers:
    """Host copies: whole tensors (v1), or (N48) KV row ranges through a RowStaging. `timings` collects
    (what, bytes, seconds) per call."""

    def __init__(self, mesh, cq_id: int = 0, staging: RowStaging | None = None):
        self.mesh, self.cq_id, self.staging = mesh, cq_id, staging
        self.timings: list[tuple[str, int, float]] = []
        self.verify: list[dict] = []  # NC95_PREFIX_VERIFY records
        self.shared: list[tuple[int, int]] = []  # N48 step 2: (chunks shared, chunks) per row-range save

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
    def save_kv(self, states, rows: int, host=None, base=None) -> KVImage:
        """the DSA / MTP caches to a KV image whose rows [0, rows) are valid (v1: whole tensors; N48: row chunks).
        base (N48 step 2, row path only): (image, valid): the caches' rows [0, valid) equal that image's; its whole
        chunks below `valid` are shared by the new image instead of copied."""
        if host is None and rows_ok(states, self.staging):
            return self._save_rows(states, rows, base)
        assert not any("pv" in s for s in states), "N54: paged pools are saved through the row path only"
        ts = [t for s in states for t in dsa_tensors(s)]
        h = self.to_host(ts, host, "kv_d2h")
        return KVImage(h, rows, self.nbytes(ts))

    def restore_kv(self, image: KVImage, states):
        assert image.tensors is not None, "KV image was freed"
        if isinstance(image.tensors, RowsPayload):
            assert rows_ok(states, self.staging), "a row-range image needs the staging pair"
            return self._restore_rows(image, states)
        assert not any("pv" in s for s in states), "N54: paged pools are restored through the row path only"
        self.to_device(image.tensors, [t for s in states for t in dsa_tensors(s)], "kv_h2d")

    # -------------------------------------------------------------------------------------------- KV rows (N48)
    @staticmethod
    def _dev0(t):
        import ttnn

        return ttnn.get_device_tensors(t)[0]

    def _d2h_dev0(self, t):
        """one card's buffer of a replicated tensor -> a host tensor (one replica)"""
        import ttnn

        d0 = self._dev0(t)
        h = ttnn.allocate_tensor_on_host(d0.spec, d0.device())
        ttnn.copy_device_to_host_tensor(d0, h, blocking=True, cq_id=self.cq_id)
        return h

    def _h2d_all(self, h, t):
        """one host replica -> every card's buffer of `t` (in place)"""
        import ttnn

        n = len(ttnn.get_device_tensors(t))
        if n > 1:
            # a one-replica host tensor would re-point `t` at card 0 alone (copy_host_to_device_tensor
            # adopts the host tensor's shard set); a host tensor of n shards over the same replica
            # writes every card
            h = ttnn.from_host_shards([h] * n, t.device().shape)
        ttnn.copy_host_to_device_tensor(h, t, cq_id=self.cq_id)
        if len(ttnn.get_device_tensors(t)) != n:
            raise RuntimeError(f"H2D changed the tensor's card count {n} -> {len(ttnn.get_device_tensors(t))}")

    def _src_bits(self, states):
        """NC95_PREFIX_VERIFY: every card's packed KV / IK caches of `states` on the host (bits), read once per save"""
        import ttnn

        return {nm: [[self._bits(lane_rows(s, ttnn.to_torch(d))) for d in ttnn.get_device_tensors(s[key])] for s in states]
                for nm, key in (("kv", "kvp"), ("ik", "ik"))}

    @staticmethod
    def _bits(x):
        import torch

        x = x.contiguous()
        return x.view(torch.int16) if x.element_size() == 2 else x.view(torch.int32)

    def _verify(self, what, pair, valid, lo=0, host=None, src=None):
        """NC95_PREFIX_VERIFY: the staging pair's live rows -- `valid` rows of each state slot (slot j at rows j * chunk;
        the chunk's rows [lo, lo + valid) are below the image's rows; tile padding past them and the rest of a slot is
        whatever an earlier copy or the allocation left, never read) -- are bitwise equal on every card (bits, so equal
        NaN patterns compare equal), and equal the host chunk after an H2D / for a shared chunk. A failure names the
        tensor, state slot, row (absolute: lo + row) and card. src (a save): _src_bits of the states gathered: each
        card's slot j rows equal that card's state j cache rows [lo, lo + valid) (the gather read those caches)."""
        import torch
        import ttnn

        C = self.staging.chunk
        rec = {"what": what, "lo": lo, "valid": valid}

        bits = self._bits
        for nm, t, hh in (("kv", pair.kv, None if host is None else host[0]), ("ik", pair.ik, None if host is None else host[1])):
            xs = [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]
            ns = xs[0].shape[-2] // C
            sel = torch.cat([torch.arange(j * C, j * C + valid) for j in range(ns)])
            xs = [bits(x[..., sel, :]) for x in xs]
            rec[f"{nm}_all_cards"] = len(xs) == self.mesh.get_num_devices()
            bad = [c for c, x in enumerate(xs[1:], 1) if not torch.equal(xs[0], x)]
            rec[f"{nm}_replicas_equal"] = not bad
            if bad:
                c = bad[0]
                r = int((xs[0] != xs[c]).reshape(-1, xs[0].shape[-1]).any(-1).nonzero()[0])
                rec[f"{nm}_first_diff"] = {"state": r // valid, "row": lo + r % valid, "card": c, "vs_card": 0}
            if src is not None:
                short = [(j, int(src[nm][j][0].shape[-2])) for j in range(ns) if src[nm][j][0].shape[-2] < lo + valid]
                if short:  # N54: the gathered source holds only the lane's blocks (lane_rows): never compare fewer rows
                    raise ValueError(f"NC95_PREFIX_VERIFY: {what} chunk rows [{lo}, {lo + valid}) past the source rows "
                                     f"the lane holds (state, rows): {short}")
                sb = [c for c, x in enumerate(xs) if not torch.equal(
                    x, torch.cat([src[nm][j][c][..., lo:lo + valid, :] for j in range(ns)], dim=-2))]
                rec[f"{nm}_source_equal"] = not sb
                if sb:
                    rec[f"{nm}_source_bad_cards"] = sb
            if hh is not None:
                hb = bits(ttnn.to_torch(hh)[..., sel, :])
                rec[f"{nm}_host_equal"] = torch.equal(xs[0], hb)
                if not rec[f"{nm}_host_equal"]:
                    r = int((xs[0] != hb).reshape(-1, hb.shape[-1]).any(-1).nonzero()[0])
                    rec[f"{nm}_host_first_diff"] = {"state": r // valid, "row": lo + r % valid, "card": 0}
        rec["ok"] = all(v for k, v in rec.items() if k.endswith(("_equal", "_cards")))
        self.verify.append(rec)
        if not rec["ok"]:
            raise RuntimeError(f"NC95_PREFIX_VERIFY failed: {rec}")

    def _verify_small(self, states, rows):
        """NC95_PREFIX_VERIFY: the small dense K / V caches' rows below `rows` are equal on every card (bits)"""
        import torch
        import ttnn

        rec = {"what": "small"}
        for j, s in enumerate(states):
            for nm in ("k", "v"):
                xs = [self._bits(ttnn.to_torch(d)[..., :rows, :]) for d in ttnn.get_device_tensors(s[nm])]
                rec[f"{nm}{j}"] = len(xs) == self.mesh.get_num_devices() and all(torch.equal(xs[0], x) for x in xs[1:])
        rec["ok"] = all(v for k, v in rec.items() if k != "what")
        self.verify.append(rec)
        if not rec["ok"]:
            raise RuntimeError(f"NC95_PREFIX_VERIFY failed: {rec}")

    def _save_rows(self, states, rows: int, base=None) -> KVImage:
        import ttnn

        from models.demos.blackhole.nc95.tt.fused import kv_rows

        t0 = time.perf_counter()
        sg = self.staging
        pairs = [kv_rows.Pair(s["kvp"], s["ik"]) for s in states]
        chunks, shared = [], 0
        reuse = shared_chunks(base, sg.chunk)
        tv = 0.0  # NC95_PREFIX_VERIFY time, left out of the save timing
        src = None
        if VERIFY:
            t1 = time.perf_counter()
            ttnn.synchronize_device(self.mesh)
            src = self._src_bits(states)
            tv += time.perf_counter() - t1
        for i, (lo, n) in enumerate(chunk_spans(rows, sg.chunk)):
            b = sg.pairs[i % 2]
            if i < len(reuse) and reuse[i][2:] == (lo, n):
                chunks.append(reuse[i])
                shared += 1
                if VERIFY:  # the assembled image against the live rows: the shared chunk must equal both cards' rows
                    t1 = time.perf_counter()
                    ttnn.synchronize_device(self.mesh)
                    kv_rows.run([kv_rows.Job(p, r, b, j * sg.chunk + g - lo, k)
                                 for j, (p, s) in enumerate(zip(pairs, states)) for g, r, k in state_runs(s, lo, n)])
                    self._verify("save_shared", b, min(n, rows - lo), lo, reuse[i][:2], src)
                    tv += time.perf_counter() - t1
                continue
            kv_rows.run([kv_rows.Job(p, r, b, j * sg.chunk + g - lo, k)
                         for j, (p, s) in enumerate(zip(pairs, states)) for g, r, k in state_runs(s, lo, n)])
            if VERIFY:  # both cards' live rows (gathered per card) equal: one stored replica is valid
                t1 = time.perf_counter()
                self._verify("save", b, min(n, rows - lo), lo, src=src)
                tv += time.perf_counter() - t1
            chunks.append((self._d2h_dev0(b.kv), self._d2h_dev0(b.ik), lo, n))
        if VERIFY:
            t1 = time.perf_counter()
            self._verify_small(states, rows)
            tv += time.perf_counter() - t1
        small = [self._d2h_dev0(t) for s in states for t in (s["k"], s["v"])]
        nb = len(chunks) * sg.nbytes_device() // 2 + sum(tensor_bytes(t) // max(1, _ndev(t)) for s in states for t in (s["k"], s["v"]))
        self.timings.append(("kv_rows_d2h", nb, time.perf_counter() - t0 - tv))
        if VERIFY:
            self.timings.append(("kv_rows_verify", 0, tv))
        self.shared.append((shared, len(chunks)))
        return KVImage(RowsPayload(chunks, small, sg.chunk), rows, nb)

    def _restore_rows(self, image: KVImage, states):
        import ttnn

        from models.demos.blackhole.nc95.tt.fused import kv_rows

        t0 = time.perf_counter()
        sg, pl = self.staging, image.tensors
        assert pl.chunk == sg.chunk, (pl.chunk, sg.chunk)
        tv = 0.0  # NC95_PREFIX_VERIFY time, left out of the restore timing (as for a save)
        pairs = [kv_rows.Pair(s["kvp"], s["ik"]) for s in states]
        for i, (hk, hi, lo, n) in enumerate(pl.chunks):
            b = sg.pairs[i % 2]
            if i >= 2:  # the scatter of chunk i - 2 reads this buffer: done before the H2D overwrites it
                ttnn.synchronize_device(self.mesh)
            self._h2d_all(hk, b.kv)
            self._h2d_all(hi, b.ik)
            if VERIFY:
                t1 = time.perf_counter()
                self._verify("restore", b, min(n, image.rows - lo), lo, (hk, hi))
                tv += time.perf_counter() - t1
            kv_rows.run([kv_rows.Job(b, j * sg.chunk + g - lo, p, r, k)
                         for j, (p, s) in enumerate(zip(pairs, states)) for g, r, k in state_runs(s, lo, n)])
        for h, t in zip(pl.small, [t for s in states for t in (s["k"], s["v"])], strict=True):
            self._h2d_all(h, t)
        ttnn.synchronize_device(self.mesh)
        self.timings.append(("kv_rows_h2d", image.nbytes, time.perf_counter() - t0 - tv))
        if VERIFY:
            self.timings.append(("kv_rows_verify", 0, tv))
