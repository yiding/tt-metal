# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N52: decode trace residency (NC95_TRACE_RESIDENT=1; default 0 = today's release policy).

Today every prefill, key bucket change, sampled / greedy first run and lane switch releases every decode trace
(decode.py module docstring: no eager work while a trace that will replay again is alive), so each reply pays a
warm-up (~0.36 s at B=1 with the run-time width on, m1w). Resident: after `serving.open_serving` (every program run,
misses forbidden, the lazy constants made: NC95Device.make_constants) those releases are skipped
(`NC95Device.release_traces()` without force), and safety comes from the allocator instead:

- Eager sections are allocation-neutral. The backend's eager entry points (NC95DeviceBackend.prefill, .release) run
  inside `section()`: the DRAM / L1 / L1_SMALL block tables at exit must hold no block that was not allocated at entry,
  except the outputs of traces captured inside the section. Any other block (whatever made it: a tensor, a program's
  binaries or semaphores, which tt-metal's trace tracker does not see) -> logged, every trace released (force; today's
  behaviour), counted (`stats["mismatch"]`; gates fail on any). Cost: two table reads per section (~4-5 ms each, 5.4k
  DRAM blocks at 262k).
- NC95_TRACE_CHECK=1 (debug / gates): also before every replay, against the table after the last section or capture
  (raises on a new block).
- Region budget: the opened trace region (read from the allocator, not a constant). Before a capture, the least
  recently used keys are released one by one until the region in use plus the key's size (measured at its kind's last
  capture, else REGION_GUESS_MB) fits.

Table addresses are relative to the allocator's bank start offset, tensor buffer addresses are absolute: the checks
compare table snapshots with each other only (no tensor or trace address is matched against a table).

Decoder interface (decode.Decoder / SpecDecoder, lanes._Traced; N38's segments.Tracer handles work the same: one
handle per key, released through `dec.release_key`): `dec.traces` = {key: (handle, out)}, `dec.release_key(key)`,
and the hooks `capturing(dec, key)` around a capture, `replayed(dec, key)` before a replay, `forget(dec)` in release().
"""

from __future__ import annotations

import bisect
import contextlib
import logging
import os
from collections import OrderedDict

import ttnn

RESIDENT = os.environ.get("NC95_TRACE_RESIDENT", "0") == "1"
CHECK = os.environ.get("NC95_TRACE_CHECK", "0") == "1"
REGION_GUESS_MB = 16.0  # a key's size before its kind was ever captured (B=1 step 11.1-11.5, B=2 12.6 MB at 6951871c)
TYPES = ("DRAM", "L1", "L1_SMALL")

logger = logging.getLogger(__name__)


def active(m) -> bool:
    return RESIDENT and getattr(m, "serving", None) is not None


# ------------------------------------------------------------------------------------------- block tables
def snapshot(mesh) -> dict:
    """allocated blocks (table address, size) per buffer type, sorted"""
    out = {}
    for bt in TYPES:
        v = ttnn.get_memory_view(mesh, getattr(ttnn.BufferType, bt))
        out[bt] = sorted((int(b["address"]), int(b["size"])) for b in v.block_table if b["allocated"] == "yes")
    return out


def _inside(blocks, a, s) -> bool:
    i = bisect.bisect_right(blocks, (a, float("inf"))) - 1
    return i >= 0 and blocks[i][0] <= a and a + s <= blocks[i][0] + blocks[i][1]


def extra(before: dict, after: dict, allowed: dict | None = None) -> dict:
    """blocks of `after` not inside an allocated block of `before` (a block freed and re-made at the same place, or a
    part of it, is not new) nor in `allowed`"""
    out = {}
    for bt, blocks in after.items():
        ref = before.get(bt, [])
        ok = set((allowed or {}).get(bt, ()))
        new = [b for b in blocks if b not in ok and not _inside(ref, *b)]
        if new:
            out[bt] = new
    return out


def region_mb(mesh) -> tuple[float, float]:
    """(trace region in use, its size) MB per card"""
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.TRACE)
    nb = int(v.num_banks)
    return nb * int(v.total_bytes_allocated_per_bank) / 1e6, nb * int(v.total_bytes_per_bank) / 1e6


# ------------------------------------------------------------------------------------------- per-model state
class State:
    def __init__(self):
        self.lru = OrderedDict()  # (id(dec), key) -> dec, oldest first
        self.allowed = {}  # (id(dec), key) -> {type: [blocks]} the outputs a capture left allocated
        self.sizes = {}  # (decoder type, kind) -> MB of region the last capture of that kind took
        self.ref = None  # table after the last section / capture (CHECK)
        self.stats = {"sections": 0, "mismatch": 0, "evicted": 0, "captures": 0, "checked_replays": 0, "last": []}

    def allowed_all(self) -> dict:
        out = {}
        for blk in self.allowed.values():
            for bt, bs in blk.items():
                out.setdefault(bt, []).extend(bs)
        return out


def state(m) -> State:
    s = getattr(m, "_residency", None)
    if s is None:
        s = m._residency = State()
    return s


def _kind(key):
    k = key[0] if isinstance(key, tuple) else key
    return k if isinstance(k, str) else "step"


@contextlib.contextmanager
def section(m, name: str):
    """an eager section of the backend (prefill incl. prefix restore / start, release incl. save / rollback):
    allocation-neutral or every trace is released"""
    if not active(m):
        yield
        return
    s = state(m)
    before = snapshot(m.mesh)
    try:
        yield
    finally:
        after = snapshot(m.mesh)
        s.stats["sections"] += 1
        new = extra(before, after, s.allowed_all())
        if new:
            s.stats["mismatch"] += 1
            rec = {"section": name, "blocks": {bt: bs[:16] for bt, bs in new.items()},
                   "n": sum(len(b) for b in new.values())}
            s.stats["last"] = (s.stats["last"] + [rec])[-8:]
            logger.error("nc95 residency: %s left %d new block(s) %s: releasing every trace", name, rec["n"],
                         rec["blocks"])
            m.release_traces(force=True)
            after = snapshot(m.mesh)
        s.ref = after


def make_room(m, dec, key):
    """release least recently used keys (not dec's `key`) until the key's size fits the opened region"""
    s = state(m)
    used, size = region_mb(m.mesh)
    need = s.sizes.get((type(dec).__name__, _kind(key)), REGION_GUESS_MB)
    while used + need > size and s.lru:
        (did, k), d = next(iter(s.lru.items()))
        if d is dec and k == key:
            s.lru.move_to_end((did, k))
            if len(s.lru) == 1:
                break
            continue
        d.release_key(k)
        s.stats["evicted"] += 1
        used, _ = region_mb(m.mesh)


@contextlib.contextmanager
def capturing(dec, key):
    """around a capture (begin .. end): budget, then the outputs it leaves allocated and its region size"""
    m = dec.m
    if not active(m):
        yield
        return
    s = state(m)
    make_room(m, dec, key)
    before = snapshot(m.mesh)
    r0, _ = region_mb(m.mesh)
    yield
    after = snapshot(m.mesh)
    r1, _ = region_mb(m.mesh)
    s.allowed[(id(dec), key)] = extra(before, after)
    s.sizes[(type(dec).__name__, _kind(key))] = max(r1 - r0, 0.0)
    s.lru[(id(dec), key)] = dec
    s.stats["captures"] += 1
    s.ref = after


def replayed(dec, key):
    """before a replay: LRU order; CHECK: no block allocated since the last section / capture"""
    m = dec.m
    if not active(m):
        return
    s = state(m)
    if (id(dec), key) in s.lru:
        s.lru.move_to_end((id(dec), key))
    if CHECK and s.ref is not None:
        now = snapshot(m.mesh)
        new = extra(s.ref, now, s.allowed_all())
        s.stats["checked_replays"] += 1
        if new:
            raise RuntimeError(f"nc95 residency check: {sum(len(b) for b in new.values())} block(s) allocated since "
                               f"the last section / capture are alive at the replay of {type(dec).__name__} {key}: "
                               f"{ {bt: bs[:8] for bt, bs in new.items()} }")


def forget(dec, key=None):
    """dec released its traces (all, or `key`)"""
    s = getattr(dec.m, "_residency", None)
    if s is None:
        return
    for k in [k for k in s.lru if k[0] == id(dec) and (key is None or k[1] == key)]:
        s.lru.pop(k, None)
        s.allowed.pop(k, None)
