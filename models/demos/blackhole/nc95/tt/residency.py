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
  behaviour), counted (`stats["mismatch"]`; gates fail on any). The entry table is the one checked last (`State.ref`:
  after the last section, capture or the open), less the trace outputs (resident or released: memory that was free at
  a capture, so possibly an earlier trace's scratch): one table read per section (~5 ms, 5.4k DRAM blocks at 262k).
- Freed-block rule: an entry block not allocated (same address and size) at exit releases every trace (counted,
  `stats["freed_unexpected"]`; gates fail on any) unless the caller named it freeable (NC95DeviceBackend._freeable:
  the lane's h_last when its state has no h_last_buf, the device embedding table). Without it, a persistent buffer
  freed and made again inside another freed entry block passes the containment check while a trace still reads its
  old place. Every freed entry block is recorded (`stats["freed"]`, `stats["freed_last"]`).
- NC95_TRACE_CHECK=1 (debug / gates): also before every replay, against the table after the last section or capture
  (raises on a new block).
- Region budget: the opened trace region (read from the allocator, not a constant). Before a capture, the least
  recently used keys are released one by one until the key's size (the largest measured for its kind, else
  REGION_GUESS_MB) fits: in total and contiguously (below).

Table addresses are relative to the allocator's bank start offset, tensor buffer addresses are absolute: the checks
compare table snapshots with each other; the freeable tensors are matched through `table_addr` (offset found once,
at the open).

Region size: tt/runtime.TRACE_MB is 192 MB with NC95_TRACE_RESIDENT=1 (64 otherwise; NC95_TRACE_MB overrides), the
serve script likewise. Recording at open (serving.record_resident, NC95_DSA_RT_WIDTH=2): each live count's sampled
step + each lane's chain unit, so no sampled reply captures; other kinds are captured at first use. Sizes are kept per
(decoder type, kind, live count) (`size_key`).

Region budget, contiguity: a trace buffer is one range per DRAM bank, so after evictions of keys of different sizes the
region can hold enough bytes in total and no hole that fits. A key fits when the region in use plus its size (plus the
leak below) is at most the region (tt-metal's total check, mesh_trace.cpp populate_mesh_buffer) AND its size is at most
the largest contiguous free range (largest_contiguous_bytes_free_per_bank x banks); the LRU evicts until both hold.

Failed capture (`capturing`'s failure path): if a capture still throws (end_trace_capture cannot place the buffer, or
the body), the trace is ended if the queue is still recording, released, every other trace is released (force), the
failure is logged and counted (`stats["capture_failed"]`; gates fail on any) and the exception is swallowed: the step's
eager result (computed before the capture: decode.Decoder.step `out`, the `_exec` sites' host copy) stands and the
key is captured again at its next use. If no other trace was resident the region cannot hold the key at all: the
error is raised (clear message), not retried every step. Runtime recovery (read from tt-metal at 06c280ea's shared
tree): end_mesh_trace finishes recording (record_end) before it allocates the buffer and registers the trace on any
exit, so after a placement failure the queue is out of trace mode and release_trace(tid) drops the empty trace; but
populate_mesh_buffer adds the padded size to the device's trace-size counter BEFORE its checks and the buffer
destructor only subtracts it for an allocated buffer, so each placement failure leaks its size from the counter (not
from memory) until close. Simulator check (validation/nc95-n52/trace_fail_sim.py, 2 MB region): after a 2.4 MB
trace failed, release_trace and eager ops worked, but a 98 KB trace then failed the total check too. So the queue
recovers, the capacity does not: the budget subtracts the leak (`State.leak_mb`, from tt-metal's message when it
names the counter, else the key's estimate), and once nothing fits the next capture raises the clear error. Captures
use the kind's largest measured size + MARGIN_MB, so a failure needs a key larger than every earlier one of its kind.

Outputs across resident traces (invariant): the output tensors a capture leaves allocated were placed in memory that
was free at that capture, which can be an EARLIER resident trace's scratch (its intermediates were freed after its
capture), so replaying the earlier trace overwrites them. Safe only if every trace's output is read (or copied into a
buffer allocated before any capture) before any other trace replays. Per kind (decode.py, lanes.py at this commit):
  Decoder.step  key Sp / (Sp, "s"|"h"): the pair / sample rows / logits -> read on the host by `_token` right after
                its replay (same call), never again
  SpecDecoder   ("step_s", Sp), ("verify_s"|"draft_s"|"chain_s", Sp) device-accept units (greedy and sampled: the
                N52 kind merge), ("chain_h", Sp) start()'s chain: no output read; everything handed on is in buffers made at __init__ (Hv, Hc,
                onehot, vin/din/cin rows + positions, ctl.drafts/abuf/rec/idx_*, sctl sp/qbuf/qcache) or the states
                (KV, GDP; the N29 folded commit's row is ctl.abuf); verify_s/draft_s/chain_s return their pair, which
                `_exec` drops (the next unit reads ctl / sctl buffers)
                ("verify"|"draft", Sp), ("chain"|"chain_h", Sp) host-accept units: the pair -> `_tokens` right after
  lanes         ("step", Sps) LaneDecoder: pairs -> `_tokens(out)` right after; ("step_s", Sps): rows -> to_torch right
                after; LaneSpecDecoder units as SpecDecoder's; ("commit", acc): none
  hand-offs     Hc (draft 1 of start() and every chain), the commit input (ctl.abuf), the drafts (ctl.drafts / sctl
                qcache, kept across a hand-back for N45b keep()), h_last (st["h_last_buf"]): all allocated before any
                capture. Logprobs are computed on the host from the read rows.
tests/test_n52_residency_no_device.py checks the call sites (every `_exec` result is dropped or read before the next
`_exec`, Decoder.step reads its pair in the same call).

Decoder interface (decode.Decoder / SpecDecoder, lanes._Traced; N38's segments.Tracer handles work the same: one
handle per key, released through `dec.release_key`): `dec.traces` = {key: (handle, out)}, `dec.release_key(key)`,
and the hooks `capturing(dec, key)` around a capture (the site sets `cap.tid` right after begin_trace_capture),
`replayed(dec, key)` before a replay, `forget(dec)` in release().
"""

from __future__ import annotations

import bisect
import contextlib
import json
import logging
import os
import re
import time
from collections import OrderedDict

import ttnn

RESIDENT = os.environ.get("NC95_TRACE_RESIDENT", "0") == "1"
CHECK = os.environ.get("NC95_TRACE_CHECK", "0") == "1"
REGION_GUESS_MB = 16.0  # a key's size before its kind was ever captured (B=1 step 11.1-11.5, B=2 12.6 MB at 6951871c)
MARGIN_MB = 1.0  # on a measured size: keys of one kind differ a little by bucket; a failed placement leaks (docstring)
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


def largest_mb(mesh) -> float:
    """the largest trace buffer the region can place now (largest contiguous free range per bank x banks), MB"""
    v = ttnn.get_memory_view(mesh, ttnn.BufferType.TRACE)
    return int(v.num_banks) * int(v.largest_contiguous_bytes_free_per_bank) / 1e6


# ------------------------------------------------------------------------------------------- per-model state
class State:
    def __init__(self):
        self.lru = OrderedDict()  # (id(dec), key) -> dec, oldest first
        self.allowed = {}  # (id(dec), key) -> {type: [blocks]} the outputs a capture left allocated
        self.sizes = {}  # size_key (decoder type, kind, live count) -> MB of region the last capture of that kind took
        self.ref = None  # table after the last section / capture / open: the next section's entry, CHECK's base
        self.dead = {}  # {type: [blocks]} outputs of released traces that may still be alive (not entry memory)
        self.leak_mb = 0.0  # trace-size counter tt-metal keeps for failed placements (module docstring)
        self.stats = {"sections": 0, "mismatch": 0, "evicted": 0, "captures": 0, "checked_replays": 0,
                      "capture_failed": 0, "last": []}
        self.open_captures = None  # captures when serving.open_serving finished (recording lines: since_open)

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


def table_offset(mesh) -> int:
    """the DRAM allocator's bank start offset: get_memory_view's block table lists addresses relative to it, while
    Tensor.buffer_address() is absolute. Found once per mesh: a scratch tensor's single new table block vs its buffer
    address (tools/n52_lazy_constants_check.py table_offset); the scratch is freed again (neutral in any section)."""
    k = id(mesh)
    if k not in _OFFSET:
        before = set(snapshot(mesh)["DRAM"])
        t = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 32, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh,
                                           ttnn.DRAM_MEMORY_CONFIG)
        new = sorted(set(snapshot(mesh)["DRAM"]) - before)
        addr = int(ttnn.get_device_tensors(t)[0].buffer_address())
        ttnn.deallocate(t)
        if len(new) != 1:
            raise RuntimeError(f"nc95 residency: table offset: {len(new)} new blocks for one scratch tensor")
        _OFFSET[k] = addr - new[0][0]
    return _OFFSET[k]


_OFFSET = {}


def table_addr(mesh, t) -> int:
    """a DRAM tensor's address as the block table lists it"""
    return int(ttnn.get_device_tensors(t)[0].buffer_address()) - table_offset(mesh)


def _minus(table: dict, drop: dict) -> dict:
    return {bt: [b for b in bs if b not in set(drop.get(bt, ()))] for bt, bs in table.items()}


def _gone(entry: dict, after: dict) -> dict:
    """entry blocks not allocated (exactly: same address and size) at exit"""
    out = {}
    for bt, bs in entry.items():
        now = set(after.get(bt, ()))
        g = [b for b in bs if b not in now]
        if g:
            out[bt] = g
    return out


@contextlib.contextmanager
def section(m, name: str, freeable=()):
    """an eager section of the backend (prefill incl. prefix restore / start, release incl. save / rollback):
    allocation-neutral or every trace is released (module docstring). Entry table: the table after the last section /
    capture / open (`State.ref`), less the resident traces' outputs and the released ones' (`State.dead`): a block
    made inside one of those is not covered by the induction (they lie in memory that was free at a capture, i.e. in
    an earlier trace's scratch). `freeable`: (reason, tensor) pairs whose DRAM block may be freed in the section (the
    caller names each; NC95DeviceBackend.prefill); any other entry block gone at exit -> every trace released, counted
    (`stats["freed_unexpected"]`): a persistent buffer freed and made again elsewhere (inside another freed block,
    which the containment check accepts) would otherwise leave a trace reading the old place.
    Host time (stats only, `stats["section_s"][name]`): entry (entry table + freeable addresses, incl. a first
    snapshot), snapshot (the exit snapshot), checks (containment / gone / dead bookkeeping), release (a mismatch's
    release + re-snapshot); totals, count and the largest section."""
    if not active(m):
        yield
        return
    t0 = time.perf_counter()
    s = state(m)
    ref = s.ref if s.ref is not None else snapshot(m.mesh)
    outs0 = s.allowed_all()
    entry = _minus(_minus(ref, outs0), s.dead)
    ok_gone = {}
    for why, t in freeable:
        if t is not None:
            ok_gone[table_addr(m.mesh, t)] = why
    t_entry = time.perf_counter() - t0
    try:
        yield
    finally:
        t1 = time.perf_counter()
        after = snapshot(m.mesh)
        t2 = time.perf_counter()
        t_rel = 0.0
        s.stats["sections"] += 1
        allow = s.allowed_all()
        for bt, bs in s.dead.items():
            allow.setdefault(bt, []).extend(bs)
        new = extra(entry, after, allow)
        gone = _gone(entry, after)
        bad = {bt: [b for b in bs if not (bt == "DRAM" and b[0] in ok_gone)] for bt, bs in gone.items()}
        bad = {bt: bs for bt, bs in bad.items() if bs}
        if gone:
            s.stats["freed"] = s.stats.get("freed", 0) + 1
            s.stats["freed_last"] = {"section": name, "blocks": {bt: bs[:8] for bt, bs in gone.items()},
                                     "named": sorted({ok_gone[b[0]] for b in gone.get("DRAM", ()) if b[0] in ok_gone})}
        if new or bad:
            if new:
                s.stats["mismatch"] += 1
            if bad:
                s.stats["freed_unexpected"] = s.stats.get("freed_unexpected", 0) + 1
            rec = {"section": name, "blocks": {bt: bs[:16] for bt, bs in new.items()},
                   "n": sum(len(b) for b in new.values()), "freed": {bt: bs[:16] for bt, bs in bad.items()}}
            s.stats["last"] = (s.stats["last"] + [rec])[-8:]
            logger.error("nc95 residency: %s left %d new block(s) %s, freed %s: releasing every trace", name, rec["n"],
                         rec["blocks"], rec["freed"])
            tr = time.perf_counter()
            m.release_traces(force=True)
            after = snapshot(m.mesh)
            t_rel = time.perf_counter() - tr
        s.dead = {bt: [b for b in bs if b in set(after.get(bt, ()))] for bt, bs in s.dead.items()}
        s.ref = after
        _section_time(s, name, t_entry, t2 - t1, time.perf_counter() - t2 - t_rel, t_rel)


def _section_time(s, name: str, entry: float, snap: float, checks: float, release: float) -> None:
    """N52: RS.section's own host time per section kind (stats only; the target run reports it)"""
    d = s.stats.setdefault("section_s", {}).setdefault(
        name, {"n": 0, "entry_s": 0.0, "snapshot_s": 0.0, "checks_s": 0.0, "release_s": 0.0, "max_s": 0.0})
    d["n"] += 1
    d["entry_s"] = round(d["entry_s"] + entry, 6)
    d["snapshot_s"] = round(d["snapshot_s"] + snap, 6)
    d["checks_s"] = round(d["checks_s"] + checks, 6)
    d["release_s"] = round(d["release_s"] + release, 6)
    d["max_s"] = round(max(d["max_s"], entry + snap + checks + release), 6)


def size_key(dec, key) -> tuple:
    """(decoder type, kind, live count): lanes' B=1 and B=2 keys differ by ~2 MB (r2: step_s 11.1 vs 12.2 MB)"""
    return type(dec).__name__, _kind(key), int(getattr(dec, "B", 1) or 1)


def _need(s, dec, key) -> float:
    k = size_key(dec, key)
    return s.sizes[k] + MARGIN_MB if k in s.sizes else REGION_GUESS_MB


def fits(m, need: float) -> bool:
    s = state(m)
    used, size = region_mb(m.mesh)
    return used + need + s.leak_mb <= size and need <= largest_mb(m.mesh)


def who(m, dec) -> str:
    """a decoder's name in the recording lines: class #index in m.decoders (stable for the server's life), lane(s)"""
    ds = getattr(m, "decoders", None) or []
    i = next((j for j, d in enumerate(ds) if d is dec), None)
    st = getattr(dec, "st", None)
    lanes = [st.get("lane")] if isinstance(st, dict) else [x.get("lane") for x in getattr(dec, "states", None) or []
                                                            if isinstance(x, dict)]
    lanes = [x for x in lanes if x is not None]
    return f"{type(dec).__name__}#{i if i is not None else hex(id(dec))}" + (f"@{lanes}" if lanes else "")


def make_room(m, dec, key) -> list:
    """release least recently used keys (not dec's `key`) until the key's size fits the opened region: in total and
    in one contiguous range; returns the released [decoder name, key]"""
    s = state(m)
    need = _need(s, dec, key)
    out = []
    while not fits(m, need) and s.lru:
        (did, k), d = next(iter(s.lru.items()))
        if d is dec and k == key:
            s.lru.move_to_end((did, k))
            if len(s.lru) == 1:
                break
            continue
        d.release_key(k)
        s.stats["evicted"] += 1
        out.append([who(m, d), str(k)])
    return out


class Capture:
    """what `capturing` yields: the site sets `tid` right after begin_trace_capture"""

    tid = None


def _failed(m, dec, key, cap, err, need, others, used):
    s = state(m)
    leaked = False
    if cap.tid is not None:
        try:  # the body failed while the queue records: end it (its buffer may place: no leak)
            ttnn.end_trace_capture(m.mesh, cap.tid, cq_id=0)
        except Exception:  # already ended (the placement failed): the counter keeps its size
            leaked = True
        try:
            ttnn.release_trace(m.mesh, cap.tid)
        except Exception as e2:  # noqa: BLE001
            logger.error("nc95 residency: release of the failed trace %s: %s", cap.tid, e2)
    elif re.search(r"Creating trace buffers of size", str(err)):  # N38: a segmented capture (no cap.tid) ended and
        leaked = True  # released its own segments; a placement failure of one of them still leaked its size
    dec.traces.pop(key, None)
    if leaked:  # tt-metal's message names the counter after the bump; else the key's estimate (a lower bound)
        mt = re.search(r"Creating trace buffers of size (\d+)B", str(err))
        s.leak_mb = max(s.leak_mb + need, int(mt.group(1)) / 1e6 - used) if mt else s.leak_mb + need
    if not others:
        raise RuntimeError(f"nc95 residency: capture of {type(dec).__name__} {key} failed with no other trace resident "
                           f"(region {region_mb(m.mesh)}, need ~{need:.1f} MB, leak {s.leak_mb:.1f} MB)") from err
    s.stats["capture_failed"] += 1
    rec = {"capture_failed": f"{type(dec).__name__} {key}", "error": str(err)[:300], "need_mb": need,
           "leak_mb": s.leak_mb}
    s.stats["last"] = (s.stats["last"] + [rec])[-8:]
    logger.error("nc95 residency: capture of %s %s failed (%s): releasing every trace, the eager result stands",
                 type(dec).__name__, key, err)
    m.release_traces(force=True)
    s.ref = snapshot(m.mesh)


@contextlib.contextmanager
def capturing(dec, key):
    """around a capture (begin .. end): budget, then the outputs it leaves allocated and its region size; a failure
    releases every trace and lets the step's eager result stand (module docstring)"""
    m = dec.m
    cap = Capture()
    if not active(m):
        yield cap
        return
    s = state(m)
    evicted = make_room(m, dec, key)
    need = _need(s, dec, key)
    others = len(s.lru) - ((id(dec), key) in s.lru)
    before = snapshot(m.mesh)
    r0, _ = region_mb(m.mesh)
    t0 = time.perf_counter()
    try:
        yield cap
    except Exception as err:  # noqa: BLE001
        _failed(m, dec, key, cap, err, need, others, r0)
        return
    after = snapshot(m.mesh)
    r1, _ = region_mb(m.mesh)
    s.allowed[(id(dec), key)] = extra(before, after)
    kk = size_key(dec, key)
    s.sizes[kk] = max(r1 - r0, s.sizes.get(kk, 0.0))  # the kind's largest (buckets differ a little)
    s.lru[(id(dec), key)] = dec
    s.stats["captures"] += 1
    s.ref = after
    # N38 soak: one line per recording (the soak client fails a key recorded twice without an eviction for room)
    print("nc95 recording: " + json.dumps(
        {"t": round(time.time(), 3), "dec": who(m, dec), "key": str(key), "s": round(time.perf_counter() - t0, 3),
         "trace_mb": round(r1 - r0, 2), "region_mb": round(r1, 2), "n": s.stats["captures"],
         "since_open": None if s.open_captures is None else s.stats["captures"] - s.open_captures,
         "evicted": evicted}), flush=True)


def opened(m) -> None:
    """serving.open_serving finished: later recordings count from here (`since_open`)"""
    s = state(m)
    stats = getattr(s, "stats", None)  # test fakes stand a bare namespace in for State
    if stats is None:
        return
    s.open_captures = stats["captures"]
    print(f"nc95 recording: open done, {s.open_captures} recorded at the open", flush=True)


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
    for k in [k for k in s.allowed if k[0] == id(dec) and (key is None or k[1] == key)]:
        s.lru.pop(k, None)
        for bt, bs in s.allowed.pop(k).items():
            s.dead.setdefault(bt, []).extend(bs)
    for k in [k for k in s.lru if k[0] == id(dec) and (key is None or k[1] == key)]:
        s.lru.pop(k, None)
