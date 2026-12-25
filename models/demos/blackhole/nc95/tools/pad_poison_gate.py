# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Padding poison gate (padding audit, coordinator 12-25): the TARGET configuration as n52_target_ref opens it
(K128 expert cache, the 524,288-row shared paged pool, 4 packed lanes, resident traces, mode 2, the prefix cache), run
through a fixed schedule with every free byte the next step could read filled with one value first, and compared bitwise
with the same schedule unpoisoned (--poison none, run first: --ref).

Poison (--poison nan | inf | big; bf16 0x7FC0 / 0x7F80 / 3e38, which an fp32 reader sees as NaN / NaN / 3e38):
  L1     every byte the L1 allocator has free (CB regions included): bf16 tile tensors from a fixed size ladder,
         allocated until none fits, written from the host (no program: nothing is compiled, no residency block), freed;
  DRAM   the same for free DRAM;
  pool   every free block of the shared KV pool (SharedBlockPool.free) in every DSA state's kvp / ik, through kv_rows
         (the prefix cache's row copy program, warmed at the open) from a poisoned staging pair; the null block 0 too
         with --poison-null (its readers: unused table entries); without it block 0 is CHECKED instead (below);
  scratch the verify scratch (GDP snap / hist) of a lane about to load a prompt, when its snapshots are stale
         (the prefix cache holds no verify for it).
When: before every prefill chunk (first prompts, follow-ups, appends of 1-16 rows, lane / host restores, copies) all
four; before every decode step L1, and DRAM + pool too when the live count changes (stream join / leave) or every
--dram-every steps.

Schedule: n52_target_ref's replies (1 to 4 live streams, greedy and sampled, a 40,960-token prompt in chunks, packing
swaps) and append (an own-lane continuation, a host restore after the pool's idle-lane release), then `follow`:
  own1   the first append reply's history + 1 token (a 1-row continuation off the tile grid)
  copy   the same history + 5 other tokens while own1 decodes on that lane (copy mode: the point is on a busy lane)
  lane   the ctx8k prompt + 16 tokens (its lane's prompt point: lane mode)
  host   the t40k history + 7 tokens after that lane is released to the host (host restore of ~41k rows)
  cold   the math prompt (cold, on a lane that held another history)
Every prefill's prefix-cache decision is recorded (modes_seen).

Compared (verdict same_as_ref): n52's result view (every stream's tokens, emitted counts per step, ends, lanes, prefix
decisions) for every part, and the state digests: after each part every lane's GDP states (S, win) and, at the end,
every lane's DSA cache rows [0, pos) (kvp and ik of every DSA state, both cards).

Null block (default): pool block 0 (kvp and ik of every DSA state, both cards) is read back at the open and at the end
of every part (replies, append, follow) through kv_rows into a staging pair; rule: still all zero (no writer may touch
it after the open's host zero fill). Verdict null_zero.

Pad rows (--pad-nan): every fixed-form prefill pass's DSA write (DSALayer._write_rows_kvp, the default packed / paged
path) gets NaN planted in the pad rows (front rows and rows >= nreal) of its k, v and index keys first (read back,
set, written back: no program, no allocation); after the write the lane's ik rows of the pass's tail pad rows are read
back (kv_rows) and must be exactly zero (the row mask). The dtypes at the mask multiply are recorded. With --poison
none and --ref the run must equal the reference (the pad rows reach no real row, no state, no block 0).

Planted leak (--leak 2): NC95_GDP_LEAK_TEST=2, gdp_step's reader takes its zero line (the P / z padding rows' source)
from a fresh DRAM tile that nothing writes: free memory at every replay, so only the DRAM fill puts NaN there. Finite
garbage in the padding rows does not leak (finite x 0-mask = 0 on the SFPU, k x 0 = 0 on the FPU); NaN does (the SFPU
0-mask gives NaN, then k^T delta carries it into the state). With --poison nan the gate must report a difference.
--leak 1: the zero line keeps L1 leftovers (whatever the programs before it left: informational).

Exit 0 when every part ran and (with --ref) the run equals the reference; 3 otherwise.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback

from models.demos.blackhole.nc95.tools import n38_target_run as TR
from models.demos.blackhole.nc95.tools import n52_target_ref as RF
from models.demos.blackhole.nc95.tools.common import load_avg

POISON = {"none": None, "nan": float("nan"), "inf": float("inf"), "big": 3.0e38}
# (rows, columns) of the bf16 tile tensors that fill free memory, largest first (DRAM: 256 MB .. 64 KB per tensor per
# card; L1: 4 MB .. one 2 KB tile, interleaved over the banks)
LADDER = {"DRAM": [(32768, 4096), (4096, 4096), (512, 4096), (64, 4096), (32, 1024)],
          "L1": [(2048, 1024), (256, 1024), (32, 1024), (32, 128), (32, 32)]}
FOLLOW_TAILS = {"own1": 1, "copy": 5, "lane": 16, "host": 7}


# --------------------------------------------------------------------------------------------- poison


class Poisoner:
    """the fills; `dev` holds the device calls (the real one below, a fake in the no-device test)"""

    def __init__(self, dev, value, *, dram_every: int = 16, scratch: bool = True):
        self.dev, self.value, self.dram_every, self.scratch = dev, value, int(dram_every), scratch
        self.stats = {"calls": {}, "l1_mb": 0.0, "dram_mb": 0.0, "pool_blocks": 0, "scratch_lanes": 0, "s": 0.0}
        self.steps = 0

    @property
    def on(self) -> bool:
        return self.value is not None

    def fill(self, kind: str) -> float:
        """free `kind` memory (L1 / DRAM) <- value; returns MB written per card"""
        held, mb = [], 0.0
        try:
            for shape in LADDER[kind]:
                while True:
                    t = self.dev.alloc(kind, shape)
                    if t is None:
                        break
                    self.dev.write(t, shape, self.value)
                    held.append(t)
                    mb += shape[0] * shape[1] * 2 / 2**20
            self.dev.sync()
        finally:
            for t in held:
                self.dev.free(t)
        return mb

    def before(self, kind: str, lane: int | None = None, first_chunk: bool = False):
        """kind: chunk / step / join_leave"""
        if not self.on:
            return
        t0 = time.perf_counter()
        self.stats["calls"][kind] = self.stats["calls"].get(kind, 0) + 1
        big = kind in ("chunk", "join_leave")
        if kind == "step":
            self.steps += 1
            big = self.dram_every > 0 and self.steps % self.dram_every == 0
        if big:
            self.stats["pool_blocks"] += self.dev.poison_pool(self.value)
            self.stats["dram_mb"] += self.fill("DRAM")
        if kind == "chunk" and first_chunk and self.scratch and lane is not None and self.dev.scratch_stale(lane):
            self.dev.poison_scratch(lane, self.value)
            self.stats["scratch_lanes"] += 1
        self.stats["l1_mb"] += self.fill("L1")
        self.stats["s"] += time.perf_counter() - t0


class Device:
    """the device side of the fills on the opened target (mesh, NC95Device, backend)"""

    def __init__(self, mesh, m, be, null_block: bool = True):
        import ttnn

        self.ttnn, self.mesh, self.m, self.be, self.null_block = ttnn, mesh, m, be, null_block
        self.host = {}
        self.cfg = {"DRAM": ttnn.DRAM_MEMORY_CONFIG, "L1": ttnn.L1_MEMORY_CONFIG}

    def _host(self, shape, value, layout=None, rm=False):
        import torch

        ttnn = self.ttnn
        key = (shape, value, rm)
        if key not in self.host:
            x = torch.full((1, 1, *shape), value, dtype=torch.bfloat16)
            self.host[key] = ttnn.from_torch(x, dtype=ttnn.bfloat16,
                                             layout=ttnn.ROW_MAJOR_LAYOUT if rm else ttnn.TILE_LAYOUT,
                                             mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
        return self.host[key]

    def alloc(self, kind, shape):
        ttnn = self.ttnn
        try:
            return ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, *shape]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                                  self.cfg[kind])
        except Exception:  # noqa: BLE001 (out of memory for this size: the ladder's next)
            return None

    def write(self, t, shape, value):
        self.ttnn.copy_host_to_device_tensor(self._host(shape, value), t)

    def sync(self):
        self.ttnn.synchronize_device(self.mesh)

    def free(self, t):
        self.ttnn.deallocate(t)

    def poison_pool(self, value) -> int:
        """the shared pool's free blocks and the null block <- value, every DSA state; returns blocks written"""
        from models.demos.blackhole.nc95.tt.fused import kv_rows

        pools = getattr(self.m, "_pools", None)
        if pools is None:
            return 0
        pool = pools.pool
        bs = int(pool.bs)
        ids = sorted({*pool.free} | ({0} if self.null_block else set()))
        runs, start, prev = [], None, None  # contiguous block runs -> row ranges (<= CHUNK rows each)
        for b in ids:
            if start is None:
                start = prev = b
            elif b == prev + 1:
                prev = b
            else:
                runs.append((start, prev + 1))
                start = prev = b
        if start is not None:
            runs.append((start, prev + 1))
        W = int(tuple(pools.kvp[0].shape)[-1])
        chunk = 8192
        ttnn = self.ttnn
        kv = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, chunk, W]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh,
                                            ttnn.DRAM_MEMORY_CONFIG)
        ik = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, chunk, kv_rows.IK_WIDTH]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                            self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        try:
            ttnn.copy_host_to_device_tensor(self._host((chunk, W), value, rm=True), kv)
            ttnn.copy_host_to_device_tensor(self._host((chunk, kv_rows.IK_WIDTH), value), ik)
            src = kv_rows.Pair(kv, ik)
            jobs = []
            for i in range(len(pools.kvp)):
                dst = kv_rows.Pair(pools.kvp[i], pools.ik[i])
                for b0, b1 in runs:
                    r, end = b0 * bs, b1 * bs
                    while r < end:
                        n = min(chunk, end - r)
                        jobs.append(kv_rows.Job(src, 0, dst, r, n))
                        r += n
            # (a launch must not read rows it writes: src is the poison pair, every dst range distinct)
            kv_rows.run(jobs)
            ttnn.synchronize_device(self.mesh)
        finally:
            ttnn.deallocate(kv)
            ttnn.deallocate(ik)
        return len(ids)

    def _staging(self, rows: int, W: int):
        from models.demos.blackhole.nc95.tt.fused import kv_rows

        ttnn = self.ttnn
        kv = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rows, W]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh,
                                            ttnn.DRAM_MEMORY_CONFIG)
        ik = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rows, kv_rows.IK_WIDTH]), ttnn.bfloat16, ttnn.TILE_LAYOUT,
                                            self.mesh, ttnn.DRAM_MEMORY_CONFIG)
        return kv_rows.Pair(kv, ik)

    def read_rows(self, kvp, ik, runs) -> tuple:
        """pool rows `runs` [(row, rows)] of one state's (kvp, ik) -> host (kv per card, ik per card), rows in run order
        (kv_rows into a fresh staging pair: no new program; freed again)"""
        from models.demos.blackhole.nc95.tt.fused import kv_rows

        ttnn = self.ttnn
        n = sum(r for _, r in runs)
        dst = self._staging(n, int(tuple(kvp.shape)[-1]))
        try:
            src, jobs, at = kv_rows.Pair(kvp, ik), [], 0
            for r0, m in runs:
                jobs.append(kv_rows.Job(src, r0, dst, at, m))
                at += m
            kv_rows.run(jobs)
            ttnn.synchronize_device(self.mesh)
            return ([ttnn.to_torch(x) for x in ttnn.get_device_tensors(dst.kv)],
                    [ttnn.to_torch(x) for x in ttnn.get_device_tensors(dst.ik)])
        finally:
            ttnn.deallocate(dst.kv)
            ttnn.deallocate(dst.ik)

    def null_check(self) -> dict:
        """pool block 0 of every DSA state (kvp, ik; both cards) still all zero"""
        pools = getattr(self.m, "_pools", None)
        if pools is None:
            return {"checked": 0, "bad": [], "note": "no pools"}
        bs = int(pools.pool.bs)
        arrs = []
        for i in range(len(pools.kvp)):
            kvs, iks = self.read_rows(pools.kvp[i], pools.ik[i], [(0, bs)])
            arrs += [(f"state {i} kvp card {c}", x) for c, x in enumerate(kvs)]
            arrs += [(f"state {i} ik card {c}", x) for c, x in enumerate(iks)]
        return zero_report(arrs)

    def pad_check(self, st, pos: int, F: int, nreal: int) -> dict:
        """the lane's ik rows pos+nreal..pos+F-1 (the pass's tail pad rows, through its table) all zero"""
        pv = st["pv"]
        t0 = nreal // 32 * 32
        runs = block_runs(lambda g: pv.pool.row(pv.lane, g), pos + t0, F - t0, int(pv.bs))
        _, iks = self.read_rows(st["kvp"], st["ik"], runs)
        return zero_report([(f"ik pad rows card {c}", x[..., nreal - t0 :, :]) for c, x in enumerate(iks)])

    def plant_rows(self, t, rows, value):
        """rows `rows` (dim -2) of device tensor t <- value on every card (read back, set, written back)"""
        import torch

        ttnn = self.ttnn
        xs = [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)]
        idx = torch.tensor(rows, dtype=torch.long)
        for x in xs:
            x[..., idx, :] = value
        h = ttnn.from_torch(torch.cat(xs, 0), dtype=t.dtype, layout=t.layout,
                            mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0))
        ttnn.copy_host_to_device_tensor(h, t)

    def scratch_stale(self, lane) -> bool:
        c = getattr(self.be, "cache", None)
        L = c.lanes[lane] if c is not None and lane < len(c.lanes) else None
        return L is None or L.verify is None

    def poison_scratch(self, lane, value):
        import torch

        from models.demos.blackhole.nc95.tt.prefix_store import gdp_states

        ttnn = self.ttnn
        for s in gdp_states(self.m, self.be.states[lane]):
            for k in ("snap", "hist"):
                t = s.get(k)
                if t is None or isinstance(t, list):
                    continue
                x = torch.full(tuple(t.shape), value, dtype=torch.float32)  # (logical rows; tile padding 0)
                h = ttnn.from_torch(x, dtype=t.dtype, layout=t.layout, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh))
                ttnn.copy_host_to_device_tensor(h, t)
        ttnn.synchronize_device(self.mesh)


# --------------------------------------------------------------------------------------------- digests


def block_runs(rowfn, start: int, n: int, bs: int) -> list:
    """physical (row, rows) runs of the logical rows [start, start + n) (rowfn(g): physical row of logical row g; blocks
    of bs rows), merged where the mapping continues"""
    runs, g, end = [], int(start), int(start) + int(n)
    while g < end:
        p, m = int(rowfn(g)), min(bs - g % bs, end - g)
        if runs and runs[-1][0] + runs[-1][1] == p:
            runs[-1] = (runs[-1][0], runs[-1][1] + m)
        else:
            runs.append((p, m))
        g += m
    return runs


def pad_rows(F: int, front: int, nreal: int) -> list:
    """a fixed form's pad rows: the front rows (history: rewritten from the cache) and rows nreal..F-1"""
    return list(range(int(front))) + list(range(int(nreal), int(F)))


def zero_report(arrs) -> dict:
    """arrs: [(label, host tensor)]; rule: every bit zero. {"checked", "bad": [{at, nonzero, nonfinite}]}"""
    import torch

    bad = []
    for label, x in arrs:
        x = x.contiguous()
        bits = x.view(-1).view(torch.int16) if x.element_size() == 2 else x.view(-1).view(torch.int32)
        nz = int((bits != 0).sum())
        if nz:
            bad.append({"at": label, "nonzero": nz, "nonfinite": int((~torch.isfinite(x.float())).sum())})
    return {"checked": len(arrs), "bad": bad}


class PadPlant:
    """--pad-nan: NaN in the pad rows of every fixed-form prefill pass's k / v / index keys before the DSA cache write;
    the lane's written ik tail pad rows checked zero after it (dev: Device)"""

    def __init__(self, dev, value=float("nan")):
        self.dev, self.value = dev, value
        self.stats = {"passes": 0, "rows": 0, "dtypes": {}, "ik_pad_rows_checked": 0, "bad": [], "unpaged": 0}
        self.orig = None

    def install(self):
        from models.demos.blackhole.nc95.tt import dsa as D

        self.orig = orig = D.DSALayer._write_rows_kvp
        plant = self

        def wrapped(layer, st, pos, k, v, ki):
            rmask = getattr(pos, "rowmask", None)
            F = int(tuple(k.shape)[-2])
            if rmask is None or F == 1:
                return orig(layer, st, pos, k, v, ki)
            front, nreal = int(getattr(pos, "front", 0)), int(pos.nreal)
            rows = pad_rows(F, front, nreal)
            key = f"k {k.dtype} v {v.dtype} ik {ki.dtype} mask {rmask.dtype}"
            plant.stats["dtypes"][key] = plant.stats["dtypes"].get(key, 0) + 1
            for t in (k, v, ki):
                plant.dev.plant_rows(t, rows, plant.value)
            plant.stats["passes"] += 1
            plant.stats["rows"] += len(rows)
            out = orig(layer, st, pos, k, v, ki)
            if st.get("pv") is None:
                plant.stats["unpaged"] += 1
            elif nreal < F:
                rep = plant.dev.pad_check(st, int(pos), F, nreal)
                plant.stats["ik_pad_rows_checked"] += F - nreal
                plant.stats["bad"] += [dict(b, pos=int(pos), F=F, nreal=nreal) for b in rep["bad"]][:8]
            return out

        D.DSALayer._write_rows_kvp = wrapped

    def remove(self):
        if self.orig is not None:
            from models.demos.blackhole.nc95.tt import dsa as D

            D.DSALayer._write_rows_kvp = self.orig
            self.orig = None


def _sha(chunks) -> str:
    h = hashlib.sha1()
    for c in chunks:
        h.update(c)
    return h.hexdigest()[:20]


def _dev_bytes(ttnn, t) -> list:
    return [ttnn.to_torch(x).contiguous().view(-1).view(dtype=__import__("torch").uint8).numpy().tobytes()
            for x in ttnn.get_device_tensors(t)]


def gdp_digest(m, be) -> list:
    """per lane: the GDP states' S and win (both cards), one hash"""
    import ttnn

    from models.demos.blackhole.nc95.tt.prefix_store import gdp_states, gdp_tensors

    out = []
    for st in be.states:
        out.append(_sha(b for s in gdp_states(m, st) for t in gdp_tensors(s) for b in _dev_bytes(ttnn, t)))
    return out


def kv_digest(m, be) -> list:
    """per lane: the DSA caches' rows [0, pos) (kvp and ik of every DSA state, both cards), one hash; pos from the
    prefix cache's lane state (None: no history)"""
    import ttnn

    from models.demos.blackhole.nc95.tt.prefix_store import dsa_states, lane_rows

    c = getattr(be, "cache", None)
    pos = [None if c is None or c.lanes[l] is None else int(c.lanes[l].pos) for l in range(len(be.states))]
    hs = [hashlib.sha1() for _ in be.states]
    gone = set()
    n_st = len(dsa_states(m, be.states[0]))
    for i in range(n_st):
        for key in ("kvp", "ik"):
            t0 = dsa_states(m, be.states[0])[i].get(key)
            if t0 is None:
                continue
            hosts = [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t0)]  # (the pool: shared by every lane)
            for l, st in enumerate(be.states):
                if not pos[l] or l in gone:
                    continue
                s = dsa_states(m, st)[i]
                try:
                    for x in hosts:
                        y = lane_rows(s, x, pos[l]).contiguous()
                        hs[l].update(y.view(-1).view(dtype=__import__("torch").uint8).numpy().tobytes())
                except ValueError:  # (the lane's blocks went back to the pool: its history is on the host)
                    gone.add(l)
    return [{"pos": p, "sha": None if not p or l in gone else h.hexdigest()[:20], "held": l not in gone}
            for l, (p, h) in enumerate(zip(pos, hs))]


# --------------------------------------------------------------------------------------------- schedule


class PoisonRun(RF.RefRun):
    """RefRun with the poison before every chunk / step"""

    def __init__(self, a, m, be, prompts, plan, poisoner):
        super().__init__(a, m, be, prompts, plan)
        self.poisoner, self.n_seen = poisoner, None

    def _chunk(self):
        lane, _, _, start = self.loading
        self.poisoner.before("chunk", lane=lane, first_chunk=start == 0)
        super()._chunk()

    def _step(self):
        n = len(self.live())
        self.poisoner.before("join_leave" if n != self.n_seen else "step")
        self.n_seen = n
        super()._step()


def run_part(m, be, prompts, a, plan, name, poisoner):
    """n52_target_ref.run_replies with PoisonRun"""
    old = RF.RefRun
    RF.RefRun = lambda a_, m_, be_, ps_, plan_: PoisonRun(a_, m_, be_, ps_, plan_, poisoner)
    try:
        return RF.run_replies(m, be, prompts, a, plan, name)
    finally:
        RF.RefRun = old


def follow_plan(prompts, done: dict, tail) -> tuple[list, list]:
    """the follow part's prompts and (id, sampled, max_new) plan from the finished streams `done` (id -> seq)"""
    a1 = done[RF.APPEND[0] + "+"]
    hist = lambda s: list(s["tokens"]) + list(s["gen"])  # noqa: E731
    ps = [
        {"id": "own1", "tokens": hist(a1) + tail[: FOLLOW_TAILS["own1"]]},
        {"id": "copy", "tokens": hist(a1) + tail[20 : 20 + FOLLOW_TAILS["copy"]]},
        {"id": "lane", "tokens": list(prompts["ctx8k"]["tokens"]) + tail[: FOLLOW_TAILS["lane"]]},
        {"id": "host", "tokens": hist(done[RF.LONG_ID]) + tail[30 : 30 + FOLLOW_TAILS["host"]]},
        {"id": "cold", "tokens": list(prompts["math"]["tokens"])},
    ]
    plan = [("own1", False, 64), ("copy", True, 24), ("lane", True, 40), ("host", False, 32), ("cold", True, 24)]
    return ps, plan


def run_follow(m, be, prompts, a, done, poisoner) -> dict:
    tail = list(prompts["capital"]["tokens"][1:]) * 4
    ps, plan = follow_plan(prompts, done, tail)
    for p in ps:
        prompts[p["id"]] = p
    # the t40k history to the host first (the pool's idle-lane release, as n52's append (b))
    lane_h = be.choose_lane(ps[3]["tokens"], list(range(a.lanes)), True)
    pool = m._pools.pool
    r0 = pool.stats["idle_release_rows"]
    if lane_h in pool.idle:
        pool._release_idle(lane_h)
        m._pools.sync()
    res, seqs = run_part(m, be, prompts, a, plan, "follow", poisoner)
    res["released"] = {"lane": lane_h, "rows": pool.stats["idle_release_rows"] - r0}
    return res, seqs


# --------------------------------------------------------------------------------------------- compare / main


def compare(ref: dict, out: dict) -> dict:
    """the outputs (result view) and the digests, key by key, over the parts `out` has: {"same", "n", "diff"}"""
    diff = []

    def walk(x, y, path):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if k not in x or k not in y:
                    diff.append(f"{path}/{k} missing")
                else:
                    walk(x[k], y[k], f"{path}/{k}")
        elif isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
            for i, (u, v) in enumerate(zip(x, y)):
                walk(u, v, f"{path}[{i}]")
        elif x != y:
            diff.append(path)

    for key in ("result", "digests"):  # the parts this run has (a --parts subset compares that subset)
        mine = out.get(key) or {}
        walk({k: (ref.get(key) or {}).get(k) for k in mine}, mine, key)
    return {"same": not diff, "n": len(diff), "diff": diff[:40]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help="validation/nc95-dp11/prompts.json (capital .. ctx262k)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--poison", choices=list(POISON), default="nan")
    ap.add_argument("--ref", help="the --poison none run's json: compare against it")
    ap.add_argument("--leak", choices=["0", "1", "2"], default="0",
                    help="planted leak NC95_GDP_LEAK_TEST: 2 = gdp_step's zero line from a fresh DRAM tile nothing "
                         "writes (the gate must fail with poison on), 1 = from L1 leftovers")
    ap.add_argument("--dram-every", type=int, default=16, help="decode steps between DRAM + pool fills (0: never)")
    ap.add_argument("--no-scratch", action="store_true", help="do not poison stale verify scratch (snap / hist)")
    ap.add_argument("--no-kv-digest", action="store_true")
    ap.add_argument("--poison-null", action="store_true",
                    help="poison the pool's null block 0 too (its readers); default: block 0 is checked all zero instead")
    ap.add_argument("--pad-nan", action="store_true",
                    help="plant NaN in every prefill pass's pad rows at the DSA cache write; check the written ik pad rows")
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--pool", type=int, default=TR.POOL)
    ap.add_argument("--trace-mb", type=int, default=192)
    ap.add_argument("--gap-steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1225)
    ap.add_argument("--parts", nargs="*", default=["replies", "append", "follow"])
    ap.add_argument("--grammar", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args(argv)
    if a.leak != "0":
        os.environ["NC95_GDP_LEAK_TEST"] = a.leak
    a.prefill_only, a.cut_trace, a.fit_check, a.max_new = False, False, True, max(n for _, _, n in RF.REPLIES)
    prompts = RF.prompts_from(a.prompts)
    missing = sorted(({i for i, _, _ in RF.REPLIES} | {"capital", "math", "ctx8k"}) - set(prompts))
    if missing:
        ap.error(f"--prompts lacks {missing}")
    out = {"args": {k: v for k, v in vars(a).items() if k != "out"}, "load_start": load_avg(), "error": None,
           "env": {k: v for k, v in os.environ.items() if k.startswith("NC95") or k.startswith("TT_METAL_PINNED")},
           "digests": {}}
    t0 = time.time()
    mesh = m = be = None
    pz = plant = None
    out["null_block"] = {}
    try:
        mesh, m, be, info = TR.open_target(a)
        out["open"] = info
        dev = Device(mesh, m, be, null_block=a.poison_null)
        pz = Poisoner(dev, POISON[a.poison], dram_every=a.dram_every, scratch=not a.no_scratch)

        def null(phase):
            if not a.poison_null:
                out["null_block"][phase] = dev.null_check()

        null("open")
        if a.pad_nan:
            plant = PadPlant(dev)
            plant.install()
        if pz.on:  # one fill of each kind at the open (and the pool fill's kv_rows launch: warmed at the open already)
            pz.before("chunk")
        done = {}
        if "replies" in a.parts:
            out["replies"], seqs = run_part(m, be, prompts, a, RF.REPLIES, "replies", pz)
            done.update({s["id"]: s for s in seqs})
            out["digests"]["replies"] = gdp_digest(m, be)
            null("replies")
        if "append" in a.parts:
            old = RF.RefRun
            RF.RefRun = lambda a_, m_, be_, ps_, plan_: PoisonRun(a_, m_, be_, ps_, plan_, pz)
            try:
                out["append"] = RF.run_append(m, be, prompts, a, list(done.values()))
            finally:
                RF.RefRun = old
            for i in RF.APPEND:
                done[i + "+"] = {"id": i + "+", "tokens": prompts[i + "+"]["tokens"],
                                 "gen": out["append"]["streams"][i + "+"]["gen"]}
            out["digests"]["append"] = gdp_digest(m, be)
            null("append")
        if "follow" in a.parts:
            out["follow"], _ = run_follow(m, be, prompts, a, done, pz)
            out["digests"]["follow"] = gdp_digest(m, be)
            null("follow")
        if not a.no_kv_digest:
            tk = time.time()
            out["digests"]["kv"] = kv_digest(m, be)
            out["kv_digest_s"] = round(time.time() - tk, 1)
        out["result"] = RF.result_view(out)
        for part in ("follow",):
            if part in out:
                p = out[part]
                out["result"][part] = {"live_counts": p["live_counts"], "released": p.get("released"),
                                       "streams": {i: {k: s.get(k) for k in RF.STREAM_KEYS}
                                                   for i, s in sorted(p["streams"].items())}}
        out["modes_seen"] = sorted({(s.get("prefix") or {}).get("mode") for p in ("replies", "append", "follow")
                                    if p in out for s in out[p]["streams"].values()} - {None})
        out["residency"] = dict(__import__("models.demos.blackhole.nc95.tt.residency", fromlist=["x"]).state(m).stats)
    except Exception as e:  # noqa: BLE001 (recorded; the verdict fails)
        out["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        out["poison_stats"] = pz.stats if pz is not None else None
        if plant is not None:
            plant.remove()
            out["pad_plant"] = plant.stats
        out["load_end"] = load_avg()
        out["wall_s"] = round(time.time() - t0, 1)
        if mesh is not None:
            try:
                TR.close_target(mesh, m, be)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
    served = [out[p]["d"].get("mismatch") for p in ("replies", "append", "follow") if p in out]
    out["verdict"] = {"no_error": out["error"] is None, "no_mismatch": not any(served),
                      "parts": all(p in out for p in a.parts)}
    if not a.poison_null:  # the open and every part checked, nothing nonzero
        nb = out["null_block"]
        out["verdict"]["null_zero"] = ("open" in nb and all(p in nb for p in a.parts)
                                       and all(not r["bad"] and r["checked"] > 0 for r in nb.values()))
    if a.pad_nan:
        ps = out.get("pad_plant") or {}
        out["verdict"]["pad_rows_zero"] = bool(ps.get("passes")) and not ps.get("bad") and not ps.get("unpaged")
    if a.ref:
        out["compare"] = compare(json.load(open(a.ref)), out)
        out["verdict"]["same_as_ref"] = out["compare"]["same"]
    out["ok"] = all(out["verdict"].values())
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print("pad poison gate", a.poison, f"leak {a.leak}" if a.leak != "0" else "", "PASS" if out["ok"] else "FAIL", out["verdict"],
          json.dumps(out.get("compare", {}))[:600], "modes", out.get("modes_seen"), "poison",
          json.dumps(out["poison_stats"])[:300], "null", {k: (v["checked"], len(v["bad"])) for k, v in out["null_block"].items()},
          "pad", json.dumps(out.get("pad_plant"))[:400], flush=True)
    return 0 if out["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
