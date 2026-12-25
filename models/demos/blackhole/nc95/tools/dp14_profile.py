# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DP14 decode profile of the TARGET configuration (coordinator 12-25): the server's backend opened as N38's target
run opens it (tools/n38_target_run.open_target: K128 expert cache on 14 cached layers with streamed prefill, the
524,288-row paged pool shared by up to 4 packed lanes, N52 residency with the recordings made at the open,
NC95_DSA_RT_WIDTH=2, the 192 MB trace region, N53's mask table), sampled speculative steps (T 1.0 / top_p 1.0 /
min_p 0.005, depth 2) at 1, 2, 3 and 4 live streams.

Points (one open, in this order; --points picks a subset):
  ctx:1..4     T1's contexts: lane 0 t8k, + t32k, + t120k, + t250k (prompts from tools/n38_target_prompts)
  near8k:2..4  the same live counts with every stream near 8k: lanes 1..3 released after ctx:4 and loaded with the
               other three documents cut to ~8k (--near-prompts; lane 0 keeps decoding t8k), so the context cost
               separates from the stream count
  solo:2..4    (DS3, named with --points only; after the others) one stream alone: every lane released, then t32k /
               t120k / t250k loaded into lane 0 (the B=1 step at a long context)
A prompt loads whole before its point (its chunks back to back, no decode between them: the decode profile, not the
chunked-prefill schedule). Each point: --warm steps (the expert cache settles on the new mix), then the measured steps.

--mode time (profiler off): --reps measured steps: wall ms, emitted, the cache counters' deltas (n38_target_run
  .counters) and N38's per-step host split (StepClock: pre / cuts (cut_read, cut_kernel, cut_host) / enqueue / tail /
  between / post, with each cut's records).
--mode prof (TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1,
  TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=N): --steps measured steps, each read back alone (the profiler's DRAM
  buffers are emptied after every measured step and once before them): raw programs [chip, start, end, kernel ns,
  cores, label id] as dp11_profile packs them, plus each program's [trace id, trace counter] (the segment boundaries:
  the expert-cache cuts), and the StepClock split of the same step. Labels: dp11_profile's (op, component, site,
  layer, layer kind, unit path), recorded from before the backend's open (the decode traces are recorded there), plus
  `label_w`: the weight each DS linear multiplied (its name in DP13's table: gdp_qkvz, moe_down, ...), so a cached
  layer's linears (down / gate before the mixer, N38 A) are named by weight, not by position.

Marker capacity (per measured step and chip): programs on a chip >= programs on its busiest core, so a step fits the
profiler's per-RISC DRAM buffer when programs per chip <= TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT; each point records
the count, the limit and `fits`; a point that does not fit prints "DP14 MARKER CAPACITY" (the queue stops on it; run
that point alone with fewer steps per read: each measured step is already read alone). The limit costs DRAM:
N x 48 B x 5 RISCs x 20 cores per channel x 8 channels per card (N = 6000: 230 MB per card; the target open's
fit margin was 780 MB, T1).

    run_py.sh dp14_profile --mode time --prompts t/prompts.json --near-prompts dp14/prompts_near8k.json --out t.json
    run_py.sh dp14_profile --mode prof ... --out p.json      -> tools/dp14_analyze.py
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import traceback

from models.demos.blackhole.nc95.tools.common import load_avg

CTX_IDS = ("t8k", "t32k", "t120k", "t250k")
NEAR_IDS = ("n8_t32k", "n8_t120k", "n8_t250k")
POINTS = ("ctx:1", "ctx:2", "ctx:3", "ctx:4", "near8k:2", "near8k:3", "near8k:4")
# DS3: one stream alone at a long context (named only: not in the default set); solo:N = CTX_IDS[N - 1] alone
SOLO = ("solo:2", "solo:3", "solo:4")
SUPPORT_ENV = "TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT"
DEFAULT_SUPPORT = 1000  # tt-metal's default (profiler_state_manager.cpp)
PROFILER_BYTES_PER_PROGRAM = 48  # 2 uint32 x (2 program-id + 4 guaranteed markers) per RISC
DRAM_PER_CARD = 5 * 20 * 8  # RISCs x cores per DRAM channel (Blackhole HAL) x channels

# DP13's DS-linear names by (module kind, weight attribute)
WNAMES = {("gdp", "wqkvz"): "gdp_qkvz", ("gdp", "wdb"): "gdp_db", ("gdp", "wo"): "gdp_wo",
          ("dsa", "wqkv"): "dsa_qkv", ("dsa", "iwq"): "dsa_iwq", ("dsa", "iwp"): "dsa_iwp", ("dsa", "wo"): "dsa_wo",
          ("moe", "gate"): "moe_gate", ("moe", "down"): "moe_down", ("moe", "up"): "moe_up", ("moe", "sw1"): "moe_sw1",
          ("moe", "sw2"): "moe_sw2", ("ffn", "w1"): "ffn_w1", ("ffn", "w2"): "ffn_w2", ("mtp", "linear"): "mtp_eh"}


def support_count(env=None) -> int:
    env = os.environ if env is None else env
    return int(env.get(SUPPORT_ENV) or DEFAULT_SUPPORT)


def profiler_dram_mb(support: int) -> float:
    """DRAM per card the device profiler reserves at `support` programs (bh_hal get_dram_profiler_size)"""
    return support * PROFILER_BYTES_PER_PROGRAM * DRAM_PER_CARD / 1e6


def capacity(rows, support: int) -> dict:
    """programs per chip of one measured step against the per-RISC buffer (programs on a chip bound those on any core)"""
    per = {}
    for r in rows:
        per[r["chip"]] = per.get(r["chip"], 0) + 1
    mx = max(per.values()) if per else 0
    return {"programs": {str(k): v for k, v in sorted(per.items())}, "support": support, "fits": mx <= support}


def module_kind(obj) -> str | None:
    n = type(obj).__name__
    return {"GDPLayer": "gdp", "DSALayer": "dsa", "MoELayer": "moe", "DenseFFN": "ffn"}.get(n)


def weight_names(m) -> dict:
    """id(weight tensor) -> DP13 linear name, from the layers' modules (and the MTP layer's) and the weight dict"""
    out = {}

    def add(kind, obj):
        for attr, v in vars(obj).items():
            nm = WNAMES.get((kind, attr))
            if nm is not None and v is not None:
                out.setdefault(id(v), nm)

    for bi, L in getattr(m, "layers", {}).items():
        for part in ("mixer", "ffn_mod"):
            obj = L.get(part) if isinstance(L, dict) else None
            k = module_kind(obj) if obj is not None else None
            if k:
                add(k, obj)
    mtp = getattr(m, "mtp", None) or {}
    for part in ("dsa", "moe"):
        obj = mtp.get(part)
        k = module_kind(obj) if obj is not None else None
        if k:
            add(k, obj)
    for key, v in (getattr(m, "W", None) or {}).items():
        parts = str(key).split(".")
        if len(parts) >= 2:
            nm = WNAMES.get((parts[-2], parts[-1]))  # "L3.gdp.wqkvz", "mtp.dsa.wo", "mtp.linear" (the eh projection)
            if nm is not None:
                out.setdefault(id(v), nm)
    return out


def cached_blocks(m) -> list:
    cp = getattr(m, "cache_path", None)
    if cp is None:
        return []
    mods = {id(x) for x in getattr(cp, "layers", {}).values()}
    return sorted(bi for bi, L in getattr(m, "layers", {}).items()
                  if isinstance(L, dict) and id(L.get("ffn_mod")) in mods)


class Labeler:
    """dp11_profile.Labeler with the layer kind resolved after the open and the DS linear's weight id recorded"""

    def __init__(self):
        self.records, self.active, self._orig = [], False, None

    def __enter__(self):
        import ttnn
        from ttnn import decorators

        from models.demos.blackhole.nc95.tools import dp11_profile as DP11
        from models.demos.blackhole.nc95.tools.dp11_profile import _label

        # this tool is a driver too: without it the component of every label was "dp14_profile.<module>" (DP14 run 1,
        # recovered in dp14_analyze.recover_comp)
        DP11.DRIVERS.add("dp14_profile")

        orig, lab, get_id = decorators.FastOperation.__call__, self, ttnn._ttnn.get_device_operation_id
        self._orig = orig

        def call(op_self, *args, **kwargs):
            if lab.active:
                name = op_self.python_fully_qualified_name
                comp, site, layer, unit = _label(name)  # frame 2 = this call's caller, as in dp11_profile
                wid = None
                if site == "dsmm.linear":
                    f = sys._getframe(1)
                    while f is not None and not (f.f_code.co_name == "linear" and f.f_code.co_filename.endswith("dsmm.py")):
                        f = f.f_back
                    if f is not None:
                        wid = id(f.f_locals.get("w"))
                lab.records.append((int(get_id()), name, comp, site, layer, unit, wid))
            return orig(op_self, *args, **kwargs)

        decorators.FastOperation.__call__ = call
        return self

    def __exit__(self, *exc):
        from ttnn import decorators

        decorators.FastOperation.__call__ = self._orig

    def find(self, base_id):
        import bisect

        if not hasattr(self, "_starts") or len(self._starts) != len(self.records):
            self._starts = [r[0] for r in self.records]
        i = bisect.bisect_right(self._starts, base_id) - 1
        return self.records[i] if i >= 0 else None


class Packer:
    """rows -> [chip, start, end, kernel ns, cores, label id] (dp11_profile's form) + [trace id, counter] per row;
    labels (op, comp, site, layer, kind, unit) and label_w (the DS weight's name or None) shared per output"""

    def __init__(self, lab, kinds, wnames):
        self.lab, self.kinds, self.wnames = lab, kinds, wnames
        self.keys = {}

    def pack(self, rows):
        progs, trace = [], []
        for r in sorted(rows, key=lambda r: (r["chip"], r["start"])):
            rec = self.lab.find(r["base_id"])
            if rec:
                _, op, comp, site, layer, unit, wid = rec
                key = (op, comp, site, layer, self.kinds.get(layer, "-"), unit, self.wnames.get(wid))
            else:
                key = ("?", "?", "?", -1, "-", "?", None)
            if key not in self.keys:
                self.keys[key] = len(self.keys)
            progs.append([r["chip"], r["start"], r["end"], r["kernel_ns"], r["cores"], self.keys[key]])
            trace.append([r.get("trace_id", -1), r.get("trace_counter", -1)])
        return progs, trace

    @staticmethod
    def base_ids(rows):
        """each program's runtime base id, in pack's order (NX1: the zone rows' run host ID >> DEVICE_ID_BITS)"""
        return [r["base_id"] for r in sorted(rows, key=lambda r: (r["chip"], r["start"]))]

    def labels(self):
        ks = [k for k, _ in sorted(self.keys.items(), key=lambda kv: kv[1])]
        return [list(k[:6]) for k in ks], [k[6] for k in ks]


class Driver:
    """the lanes: packed (lanes 0..n-1 live), prompts loaded whole (chunks back to back), sampled spec steps"""

    def __init__(self, a, m, be, prompts):
        from models.demos.blackhole.nc95.tt.sampling import SamplingParams

        self.a, self.m, self.be, self.prompts = a, m, be, prompts
        self.params = {pid: SamplingParams(temperature=1.0, top_p=1.0, min_p=0.005, seed=a.seed + 101 * i)
                       for i, pid in enumerate(prompts)}
        self.lanes = []  # packed: lane i = self.lanes[i]
        self.loads = []

    def admit(self, pid):
        toks = self.prompts[pid]["tokens"]
        lane, P, seg = len(self.lanes), len(toks), self.be.seg
        tb = time.time()
        stop = seg
        while stop < P:
            self.be.prefill_chunk(lane, toks, stop)
            stop += seg
        t0, _, nxt = self.be.prefill(lane, toks, self.params[pid], True, False)
        self.lanes.append({"id": pid, "P": P, "gen": [int(t0)], "drafts": nxt, "params": self.params[pid], "verify": None})
        self.loads.append({"id": pid, "lane": lane, "P": P, "s": round(time.time() - tb, 3), "load": load_avg()})
        print("dp14 admit", json.dumps(self.loads[-1]), flush=True)

    def release_top(self):
        lane = len(self.lanes) - 1
        s = self.lanes.pop()
        # as n38_target_run hands a lane back: every token the steps emitted (none cut here) and the last verify
        self.be.release(lane, emitted=s["gen"], raw=s["gen"], verify=s["verify"])

    def positions(self):
        return [s["P"] + len(s["gen"]) - 1 for s in self.lanes]

    def step(self):
        req = {l: (s["gen"][-1], s["drafts"], s["P"] + len(s["gen"]) - 1, s["params"]) for l, s in enumerate(self.lanes)}
        res = self.be.spec_step(req)
        em = []
        for l, (e, nd) in sorted(res.items()):
            s = self.lanes[l]
            s["drafts"] = nd
            s["verify"] = (req[l][2], len(e) - 1)
            s["gen"].extend(int(t) for t in e)
            em.append(len(e))
        return em


def device_csv() -> str | None:
    """the device profiler's CSV (TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv): every ReadDeviceProfiler
    appends the markers it read (tt_metal profiler.cpp dumpDeviceResultsToCSV, synchronous), so the file's size before
    and after a step's read brackets that step's rows (tools/nx1_zones)"""
    d = os.environ.get("TT_METAL_PROFILER_DIR")
    return os.path.join(d, ".logs", "profile_log_device.csv") if d else None


def device_csv_size() -> int:
    p = device_csv()
    return os.path.getsize(p) if p and os.path.exists(p) else 0


def plan_points(points) -> list:
    """[(arm, n)] in run order; ctx before near8k, each arm's counts ascending (the lanes are added one by one)"""
    want = list(points or POINTS)
    bad = [p for p in want if p not in POINTS + SOLO]
    if bad:
        raise ValueError(f"unknown points {bad} (known: {' '.join(POINTS + SOLO)})")
    return [(p.split(":")[0], int(p.split(":")[1])) for p in POINTS + SOLO if p in want]


def measure_point(a, drv, clock, counters, delta, prof, packer, support, read_programs):
    """warm, then the measured steps of the current lanes; returns the point's record"""
    m, be = drv.m, drv.be
    warm = []
    for _ in range(a.warm):
        tb = time.time()
        drv.step()
        warm.append(round(1e3 * (time.time() - tb), 3))
    rec = {"n": len(drv.lanes), "ids": [s["id"] for s in drv.lanes], "pos_start": drv.positions(), "warm_ms": warm,
           "load_start": load_avg(), "steps": []}
    if prof:
        rec["discarded_rows"] = len(read_programs(m.mesh))  # the warm steps' programs (buffers emptied)
        drv.step()
        rec["discarded_rows"] += len(read_programs(m.mesh))
    n = a.steps if prof else a.reps
    for _ in range(n):
        c0 = counters(m, be)
        if clock is not None:
            clock.begin()
        tb = time.time()
        em = drv.step()
        ms = 1e3 * (time.time() - tb)
        split = clock.end() if clock is not None else None
        st = {"ms": round(ms, 3), "emitted": em, "pos": drv.positions(), "d": delta(c0, counters(m, be)),
              "split": split}
        if prof:
            c0 = device_csv_size()
            rows = read_programs(m.mesh)
            st["csv"] = [c0, device_csv_size()]  # NX1: this step's rows of the device CSV (byte range; zone parse)
            st["programs"], st["trace"] = packer.pack(rows)
            st["base_ids"] = packer.base_ids(rows)
            st["capacity"] = capacity(rows, support)
        rec["steps"].append(st)
    rec["load_end"] = load_avg()
    rec["ms_median"] = round(statistics.median(s["ms"] for s in rec["steps"]), 3) if rec["steps"] else None
    if prof:
        caps = [s["capacity"] for s in rec["steps"]]
        rec["capacity"] = {"support": support, "fits": all(c["fits"] for c in caps),
                           "programs_max": max((max(c["programs"].values(), default=0) for c in caps), default=0),
                           "programs_per_chip": [c["programs"] for c in caps],
                           "same_count": len({json.dumps(c["programs"], sort_keys=True) for c in caps}) <= 1}
        if not rec["capacity"]["fits"]:
            print(f"DP14 MARKER CAPACITY: {rec['capacity']['programs_max']} programs on a chip per step > "
                  f"{SUPPORT_ENV}={support}", flush=True)
    return rec


def load_prompts(a) -> dict:
    ps = {p["id"]: p for p in json.load(open(a.prompts))}
    missing = [i for i in CTX_IDS if i not in ps]
    if missing:
        raise ValueError(f"{a.prompts}: no {missing}")
    if a.near_prompts:
        near = {p["id"]: p for p in json.load(open(a.near_prompts))}
        miss = [i for i in NEAR_IDS if i not in near]
        if miss:
            raise ValueError(f"{a.near_prompts}: no {miss}")
        ps.update({i: near[i] for i in NEAR_IDS})
    return ps


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["time", "prof"], required=True)
    ap.add_argument("--prompts", required=True, help="tools/n38_target_prompts output (t8k t32k t120k t250k)")
    ap.add_argument("--near-prompts", help="n8_t32k n8_t120k n8_t250k (the near8k points)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--points", nargs="*", help=f"subset of {' '.join(POINTS + SOLO)} (default: {' '.join(POINTS)})")
    ap.add_argument("--warm", type=int, default=48, help="steps before a point's measured steps")
    ap.add_argument("--reps", type=int, default=64, help="time: measured steps per point")
    ap.add_argument("--steps", type=int, default=4, help="prof: measured steps per point (each read alone)")
    ap.add_argument("--seed", type=int, default=1225)
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--pool", type=int, default=524_288)
    ap.add_argument("--trace-mb", type=int, default=192)
    ap.add_argument("--grammar", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--fit-check", action=argparse.BooleanOptionalAction, default=True)
    a = ap.parse_args(argv)
    pts = plan_points(a.points)
    if any(arm == "near8k" for arm, _ in pts) and not a.near_prompts:
        ap.error("the near8k points need --near-prompts")
    if max(1 if arm == "solo" else n for arm, n in pts) > a.lanes:
        ap.error(f"a point needs more than --lanes {a.lanes} lanes")
    prompts = load_prompts(a)
    prof = a.mode == "prof"
    support = support_count()
    if prof and os.environ.get("TT_METAL_DEVICE_PROFILER") != "1":
        ap.error("--mode prof needs TT_METAL_DEVICE_PROFILER=1 (and MID_RUN_DUMP, CPP_POST_PROCESS) in the environment")

    from models.demos.blackhole.nc95.tools import n38_target_run as TR

    out = {"args": vars(a), "points_planned": [f"{x}:{n}" for x, n in pts], "load_start": load_avg(),
           "env": {k: v for k, v in os.environ.items() if k.startswith(("NC95", "TT_METAL_PROFILER", "TT_METAL_PINNED",
                                                                         "TT_METAL_DEVICE_PROFILER", "QWEN38"))},
           "prompts": {k: {"P": len(v["tokens"]), "source": v.get("source")} for k, v in prompts.items()},
           "support": support, "profiler_dram_mb_per_card": round(profiler_dram_mb(support), 1) if prof else 0,
           "points": [], "error": None}
    lab = Labeler() if prof else None
    mesh = m = be = packer = None
    t0 = time.time()
    try:
        if lab is not None:
            lab.__enter__()
            lab.active = True  # the open records the decode traces (N52): label from before it
        mesh, m, be, info = TR.open_target(a)
        out["open"] = info
        out["open_total_s"] = round(time.time() - t0, 2)
        kinds = {bi: f"{L['kind']}+{L['ffn']}" for bi, L in m.layers.items()}
        out["layers"] = {str(k): v for k, v in kinds.items()}
        out["cached_blocks"] = cached_blocks(m)
        print("dp14 open", json.dumps({k: info.get(k) for k in ("seg", "packed", "max_model_len", "cache")}, default=str),
              "cached", out["cached_blocks"], flush=True)
        packer = Packer(lab, kinds, weight_names(m)) if prof else None
        read_programs = None
        if prof:
            from models.demos.blackhole.nc95.tools.n4_profile import read_programs
        clock = TR.StepClock(m, be)
        drv = Driver(a, m, be, prompts)
        c_all = TR.counters(m, be)
        for arm, n in pts:
            if arm == "solo":
                ids = (CTX_IDS[n - 1],)
            else:
                ids = CTX_IDS[:n] if arm == "ctx" else ("t8k",) + NEAR_IDS[: n - 1]
            while drv.lanes and [s["id"] for s in drv.lanes] != list(ids[: len(drv.lanes)]):
                drv.release_top()  # leaving ctx: the near8k lanes 1..3 take other prompts (solo: every lane)
            while len(drv.lanes) < len(ids):
                drv.admit(ids[len(drv.lanes)])
            rec = measure_point(a, drv, clock, TR.counters, TR.delta, prof, packer, support, read_programs)
            rec["arm"], rec["point"] = arm, f"{arm}:{n}"
            out["points"].append(rec)
            print("dp14 point", rec["point"], "ms", rec["ms_median"], "pos", rec["pos_start"],
                  "capacity", rec.get("capacity", {}).get("fits"), "load", rec["load_end"], flush=True)
            if prof and not rec["capacity"]["fits"]:
                break
        out["totals"] = TR.delta(c_all, TR.counters(m, be))
        from models.demos.blackhole.nc95.tt import residency as RS

        out["residency"] = dict(RS.state(m).stats)
        out["admits"] = drv.loads
    except Exception as e:  # noqa: BLE001 (recorded; exit 3)
        out["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        if lab is not None:
            lab.active = False
            lab.__exit__(None, None, None)
            if packer is not None:
                out["labels"], out["label_w"] = packer.labels()
            out["label_records"] = len(lab.records)
        out["load_end"] = load_avg()
        out["wall_s"] = round(time.time() - t0, 2)
        json.dump(out, open(a.out, "w"))
        print("dp14 wrote", a.out, "error", out["error"], flush=True)
        if mesh is not None:
            TR.close_target(mesh, m, be)
    tot = out.get("totals") or {}
    ok = (out["error"] is None and len(out["points"]) == len(pts) and tot.get("captures", 0) == 0
          and tot.get("dropped", 0) == 0 and all(p.get("capacity", {"fits": True})["fits"] for p in out["points"]))
    print("dp14", "ok" if ok else "FAIL", flush=True)
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())
