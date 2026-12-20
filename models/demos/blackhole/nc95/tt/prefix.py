# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N34 (scoping prototype, host only): prefill from a cached prefix for nc95 -- the continuation plan, the restore
points and the reuse decision. Nothing here touches a device; the device side (front-row GDP / DSA writes, the
host store transfers) is staged in the note `2026-12-20 - nc95 n34 prefix cache scoping`.

Design, carried over from q38fn (qwen38_flash_next/tools/qwen38_vllm_prefix.py, streamed_prefill.plan_passes(window=),
qwen38_vllm_swap.py) where it applies:

* **The cold plan is the reference** (q38fn's bitwise rule). nc95's cold plan (model.plan_prefill, N32) is full
  `seg`-row passes from 0, then a tail on the smallest covering form. So every multiple of `seg` below the last full
  pass's end is a pass boundary of *every* longer prompt's cold plan: the **grid points**. A restore at a grid point h
  followed by `plan_continue(P, h)` runs exactly the cold plan's passes after h (tested), so a hit is bitwise to the
  cold prefill and q38fn's window planner is not needed. (q38fn needed it because its cost-table planner put padded
  long passes and 32-row chunks at prompt-dependent places; ~7% of its last checkpoints were inside a pass: poison.)
* **Continuations from any position** (a lane continuing its own state, q38fn's `common >= h`): the first pass starts
  at the tile row p0 = floor32(start) with `front = start - p0` front pad rows (GDP identity rows, no KV / IK row
  write, outputs never read) and runs to the next grid point; later passes are the grid passes. Passes never cross a
  grid point, so grid points stay pass boundaries of continuations too.
* **Restore points** (`Point`): the GDP states (S, conv window) after h tokens, the target's final hidden of row h-1
  (to rewrite the drafter's KV row h-1 when the token at h differs from the one the drafter row was written with),
  and the DSA / indexer key rows < h (in the lane's own cache, or as host blocks of `seg` rows). Kinds:
    grid    h = k*seg reached by cold-plan passes from 0 (or from another grid point): hit == cold, bitwise;
    prompt  h = the end of a prompt's prefill (P): the state before decode; bitwise to the lane's own continuation;
    turn    h = the lane's position at the end of a generation; bitwise to the lane's own continuation.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

TILE = 32
TOPK = 2048


# ------------------------------------------------------------------------------------------------------ the plans


def _forms(seg: int, forms):
    if forms is not None:
        return tuple(forms)
    from models.demos.blackhole.nc95.tt.model import prefill_forms

    return prefill_forms(seg)


def plan_continue(P: int, start: int, seg: int, room: int, forms=None, cross_grid: bool = False):
    """Passes (a, front, n, F) of a prefill of positions [start, P) on a state that holds [0, start): pass rows
    a .. a+F-1, of which rows front .. front+n-1 are the real tokens start' .. start'+n-1 (start' = a + front); the
    first pass has front = start % 32, every later pass front = 0. A pass ends at the next multiple of `seg`
    (unless `cross_grid`), at P, or where its form ends; it never reaches past `room` (the cache rows). With start = 0
    this is model.plan_prefill (as (a, 0, n, F)); with start a grid point it is that plan's suffix."""
    assert 0 <= start < P <= room, (start, P, room)
    forms = _forms(seg, forms)
    out = []
    a, front, pos = start // TILE * TILE, start % TILE, start
    while pos < P:
        limit = P if cross_grid else min(P, (a // seg + 1) * seg)
        n_max = min(limit - pos, seg - front)
        fits = [f for f in forms if a + f <= room] or [TILE]
        assert a + fits[0] <= room and front < fits[0], (a, front, room, forms)
        cover = [f for f in fits if f >= front + n_max]
        F = cover[0] if cover else fits[-1]
        n = min(n_max, F - front)
        out.append((a, front, n, F))
        pos += n
        a, front = pos // TILE * TILE, pos % TILE
        assert front == 0 or pos == P, ("a pass ended off the tile grid", out)
    return out


def grid_points(P: int, seg: int, room: int, start: int = 0, forms=None) -> list[int]:
    """The grid points a prefill of [start, P) passes (multiples of seg in (start, P]) that are pass boundaries of its
    plan: where its state may be saved as a restore point."""
    bounds = {a + f + n for a, f, n, _ in plan_continue(P, start, seg, room, forms)}
    return [h for h in range((start // seg + 1) * seg, P + 1, seg) if h in bounds]


def dsa_program(a: int, F: int, smax: int, gran: int, *, continuation: bool, topk: int = TOPK, select: int = 1):
    """The DSA prefill program key of a pass of form F at tile row a (tt/dsa.DSALayer.__call__ / prefill_select):
    ("select", F, W) or ("dense", F, Sp) for the masked-dense chunks. A continuation pass with <= topk keys (a > 0,
    a + F <= topk) would make the dense path's Sp follow a (new shapes); it takes the dense path at the fixed width
    Sp = topk instead (masks are runtime values): one key per form."""
    if select and (a + F > topk or select >= 2) and smax >= topk:
        return ("select", F, max(topk, min(smax, -(-(a + F) // gran) * gran)))
    return ("dense", F, topk if continuation and a > 0 else None)


def warm_keys(room: int, seg: int, smax: int, gran: int, forms=None, *, continuation: bool):
    """The DSA program keys of every pass a prefill can run: the cold plans (continuation=False: every P from 0, i.e.
    serving.serve_passes) or also every continuation from any start (continuation=True)."""
    forms = _forms(seg, forms)
    keys = set()
    if not continuation:
        starts = range(0, room, seg)
        for a0 in starts:
            for F in forms:
                if a0 + F <= room:
                    keys.add(dsa_program(a0, F, smax, gran, continuation=False))
        for a0 in range(max(0, room - 2 * seg) // seg * seg, room, seg):  # the room-split tails near the cache end
            for n in range(1, min(seg, room - a0) + 1):
                for a, _, _, F in plan_continue(a0 + n, a0, seg, room, forms):
                    keys.add(dsa_program(a, F, smax, gran, continuation=False))
        return keys
    for a in range(0, room, TILE):
        for F in forms:
            if a + F <= room:
                keys.add(dsa_program(a, F, smax, gran, continuation=a % seg != 0))
    return keys


# ------------------------------------------------------------------------------------------------------ restore points


def chain_hash(tokens, upto: int, prev: bytes = b"", start: int = 0) -> bytes:
    """blake2b over the tokens [start, upto) on top of `prev`. Includes nothing about the token at `upto` (see Point).
    Prefix keys are chained per grid block (ChainKeys / prefix_key), not one hash from 0."""
    import numpy as np

    h = hashlib.blake2b(prev, digest_size=16)
    h.update(np.asarray(tokens[start:upto], dtype="<u4").tobytes())
    return h.digest()


class ChainKeys:
    """The canonical keys of a token list's prefixes (q38fn W19 chains its host points per block the same way):
    key(0) = b"", key(h) = chain_hash(tokens[g:h] on top of key(g)) with g the grid point below h
    (g = (h - 1) // seg * seg). Grid keys are cached, so the keys of every point of one prompt cost O(P) hashing."""

    def __init__(self, tokens, seg: int):
        self.tokens, self.seg = tokens, seg
        self._grid = {0: b""}
        self._top = 0

    def grid(self, g: int) -> bytes:
        assert g % self.seg == 0 and 0 <= g <= len(self.tokens), g
        while self._top < g:
            nxt = self._top + self.seg
            self._grid[nxt] = chain_hash(self.tokens, nxt, self._grid[self._top], self._top)
            self._top = nxt
        return self._grid[g]

    def key(self, h: int) -> bytes:
        assert 0 <= h <= len(self.tokens), h
        if h == 0:
            return b""
        g = (h - 1) // self.seg * self.seg
        return chain_hash(self.tokens, h, self.grid(g), g)


def prefix_key(tokens, h: int, seg: int) -> bytes:
    return ChainKeys(tokens, seg).key(h)


@dataclass
class Point:
    """A restore point: the state after `h` tokens whose hash (of tokens [0, h)) is `key`.

    kind: "grid" (cold-plan state: a hit is bitwise to the cold prefill), "prompt" or "turn" (a lane's own history:
    a hit is bitwise to that lane's continuation). where: "lane:<i>" (the lane still holds it) or "host".
    drafter_token: the token the drafter's KV row h-1 was written with (row h-1 = (token h, hidden h-1)); a prompt whose
    token h differs rewrites that row from the stored hidden (one 1-row drafter pass) instead of missing the point."""

    key: bytes
    h: int
    kind: str
    where: str
    drafter_token: int | None = None
    bytes_host: int = 0
    meta: dict = field(default_factory=dict)


class PointIndex:
    """Host-side index of restore points by (h, prefix_key of [0, h)); longest-prefix lookup. (The B1 store,
    tt/prefix_store.HostStore, has the same lookup with payloads, LRU and the byte budget.)"""

    def __init__(self, seg: int):
        self.seg = seg
        self.points: dict[tuple[int, bytes], Point] = {}

    def add(self, p: Point):
        self.points[(p.h, p.key)] = p

    def drop_lane(self, lane: int):
        """the lane took another sequence: its lane-resident points are gone (unless spilled to the host first)"""
        for k in [k for k, p in self.points.items() if p.where == f"lane:{lane}"]:
            del self.points[k]

    def lookup(self, tokens, *, max_h: int | None = None, kinds=("grid", "prompt", "turn")) -> Point | None:
        """the point with the largest h < len(tokens) (at least one token left to prefill) whose hash matches"""
        limit = len(tokens) - 1 if max_h is None else min(max_h, len(tokens) - 1)
        keys = ChainKeys(tokens, self.seg)
        for h in sorted({h for h, _ in self.points if h <= limit}, reverse=True):
            p = self.points.get((h, keys.key(h)))
            if p is not None and p.kind in kinds:
                return p
        return None


@dataclass
class Lane:
    """What a lane holds: `tokens` (exactly the tokens its state covers: [0, pos) plus the pending one at pos, i.e.
    the last emitted token whose KV row is not written yet; spec steps may hold accepted tokens the frontend never
    emitted, e.g. after EOS), `pos`, and its own points (prompt end, turn end)."""

    tokens: list
    pos: int
    prompt_end: int | None = None
    rollback: int = 0  # rows the last verify's snapshots can roll the GDP state back (<= spec depth)


@dataclass
class Decision:
    mode: str  # "own" (continue the lane at start), "rollback" (lane GDP from its prompt-end point / verify
    #           snapshot, KV rows resident), "restore" (a point from the host), "cold"
    start: int
    point: Point | None = None
    rewrite_drafter_row: bool = False  # the drafter's KV row start-1 is rewritten (token at start differs)


def lcp(a, b) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


def choose(prompt, lane: Lane | None, index: PointIndex | None, *, strict_cold: bool = False) -> Decision:
    """How a prompt meets the cached state (q38fn plan_prefill_split's order: own reuse when the resident state covers
    it, else a restore, else cold). `strict_cold`: only grid points (hits bitwise to the cold prefill); own reuse is
    then still taken -- it is what the lane computes without any cache (the reference for a continuing session)."""
    P = len(prompt)
    best = Decision("cold", 0)
    if lane is not None:
        c = lcp(lane.tokens, prompt)  # lane.tokens holds the pending token at lane.pos
        if c >= lane.pos and lane.pos < P:
            return Decision("own", lane.pos, rewrite_drafter_row=c == lane.pos)  # token at pos differs: rewrite row
        if lane.pos - lane.rollback <= c < lane.pos:
            return Decision("rollback", c, rewrite_drafter_row=True)  # inside the last verify: its snapshot row
        if lane.prompt_end is not None and lane.prompt_end <= c and lane.prompt_end < P:
            best = Decision("rollback", lane.prompt_end, rewrite_drafter_row=True)
    if index is not None:
        kinds = ("grid",) if strict_cold else ("grid", "prompt", "turn")
        p = index.lookup(prompt, kinds=kinds)
        if p is not None and p.h > best.start:
            return Decision("restore", p.h, p, rewrite_drafter_row=p.drafter_token != prompt[p.h])
    return best
