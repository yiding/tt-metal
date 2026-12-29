# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 one-open probe of the target configuration's memory (coordinator 12-25): the real serving open (NC95Device +
NC95DeviceBackend + open_serving, misses forbidden) at K128 x 14 cached layers, streamed prefill, the N54 paged pool
of 524,288 rows, the N53 mask table, a 192 MB trace region and N52 residency, then one 8192-row chunk per lane at a
deep position and decode captures at 1 and 2 live lanes.

Stand-ins (the base has N54 S1 only: 2 lanes, no S3 ops). The pool is S1's 2 x 262,144 (LANE_MAX_CTX lifted to
262,144 in this process only; N54 S2 lets one lane reach the B=1 limit on the shared pool, so this is the target's
pool size). What 3 and 4 lanes would add is allocated as plain DRAM buffers of the measured sizes, in the order the
real open makes them (NC95DeviceBackend.__init__), each logged with "standin": the fixed state of lanes 3 and 4 and
the packed-slot spare (3 x the 2nd state's measured DRAM), SharedLaws for 4 lanes (+ the 2-lane object's size),
SpecDecoder and Decoder of lanes 3 and 4 (2 x the 2nd one's size each), LaneSpecDecoder of 4 lanes (+ the 2-lane
one's size: buffers scale with rows). Sizes are the allocator's per-card delta around each real constructor.

Logged per stage: time, DRAM free / largest block, the largest block with the device embedding table released (once
the table exists; release + upload, the open places it again anyway), the trace region in use. The NC95Device open
split (images / pre-pin / rest: tools/n38_open_log) and the serving open's own split (prefill warm, decode warm).

After the open (all through the model's own calls, each prefill in a residency section as the backend's):
  1. lane 0: rows [253952, 262144) (the last 8192 rows of a 262,144 context) as a continuation from pos 253952
     (the state's earlier rows are zeros: the memory and the programs are a deep chunk's; the tokens are not checked)
  2. lane 1: rows [245760, 253952), start, decode alone (B=1 captures)
  3. lane 0: rows [245760, 253952), start, both lanes decode (B=2 captures)
  4. lane 0 again: the same chunk, both decode: nothing captured (the recordings kept)
Per chunk: the eviction decision, DRAM free / largest at the pass start (after any eviction), the margin of the
worst-case need (model.prefill_need_mb). Pass: serving seg 8192, margin >= 500 MB at the open and at every chunk
(free with the table released, minus the need; the largest block is printed too), no exception (misses are
forbidden: a miss raises), residency: no mismatch, no failed capture, no eviction, round 4 captures nothing.
Exit 0 pass, 3 fail.

With N52's record-at-open (after the rebase) the open also captures step_s / chain_h per live count (under the
cache's suspend); the probe then logs the region after the open and expects no capture from round 2 on.
"""

import argparse
import functools
import json
import os
import sys
import time
import traceback

from models.demos.blackhole.nc95.tools.common import load_avg, require_cached
from models.demos.blackhole.nc95.tools import n38_open_log as OL
from models.demos.blackhole.nc95.tt import model as M
from models.demos.blackhole.nc95.tt import residency as RS
from models.demos.blackhole.nc95.tt import runtime as R

BENCH = "/data/q38fn-ws/validation/nc95-n22/bench_prompts.json"
CTX = 262144
CHUNK = 8192
MARGIN_MB = 500.0

STAGES = []
STANDINS = []
MAPS = []  # DRAM block maps around the open (run 4: what splits the free space)
T0 = [0.0]


def _view(mesh):
    dv = R.dram_view(mesh)
    return {"allocated_gb": round(dv["allocated_gb"], 4), "free_gb": round(dv["free_gb"], 4),
            "largest_gb": round(dv["largest_free_gb"], 4)}


def stage(m_or_mesh, name, **extra):
    """one log line: time since the start, DRAM view, the view with the embedding table released (if it exists and no
    trace is alive), the trace region in use"""
    mesh = getattr(m_or_mesh, "mesh", m_or_mesh)
    rec = {"stage": name, "t_s": round(time.time() - T0[0], 2), **_view(mesh),
           "trace_mb": round(RS.region_mb(mesh)[0], 2)}
    m = m_or_mesh if hasattr(m_or_mesh, "mesh") else None
    emb = getattr(m, "emb_dev", None) if m is not None else None
    alive = m is not None and any(getattr(d, "traces", None) for d in m.decoders)
    if emb is not None and emb.resident and not alive:
        emb.release()
        try:
            v = _view(mesh)
            rec["released"] = {"free_gb": v["free_gb"], "largest_gb": v["largest_gb"]}
        finally:
            emb.upload()
        rec["emb_moved"] = bool(emb.moved)
    elif emb is None:
        rec["released"] = "no table yet (+0.805 GB/card comes with the first SpecDecoder)"
    rec.update(extra)
    STAGES.append(rec)
    print("n38 probe stage", json.dumps(rec), flush=True)
    return rec


def dram_map(m, name):
    """the DRAM block table of card 0 (get_memory_view: per-bank addresses relative to the bank start, every block
    allocated or free) with the blocks new since the previous map marked, and the embedding table's block named"""
    import ttnn

    v = ttnn.get_memory_view(m.mesh, ttnn.BufferType.DRAM)
    blocks = [(int(b["address"]), int(b["size"]), b["allocated"] == "yes") for b in v.block_table]
    prev = {(a, s) for a, s, used in (MAPS[-1]["blocks"] if MAPS else []) if used}
    emb, emb_at = getattr(m, "emb_dev", None), None
    if emb is not None and emb.resident:
        emb_at = int(emb.w.buffer_address()) - RS.table_offset(m.mesh)
    holes = sorted(((s, a) for a, s, used in blocks if not used), reverse=True)[:6]
    new = [(a, s) for a, s, used in blocks if used and (a, s) not in prev]
    rec = {"map": name, "t_s": round(time.time() - T0[0], 2), "blocks": blocks, "emb_at": emb_at,
           "holes_mb": [[a, round(s / 1e6, 2)] for s, a in holes], "new_blocks": len(new),
           "new_mb": round(sum(s for _, s in new) / 1e6, 3)}
    MAPS.append(rec)
    print("n38 probe map", json.dumps({k: v for k, v in rec.items() if k != "blocks"}), flush=True)
    return rec


def standin(mesh, name, bytes_per_card):
    """a plain DRAM buffer of `bytes_per_card` per card (replicated shape: every card holds it whole)"""
    import ttnn

    rows = max(1, -(-int(bytes_per_card) // 2048))
    t = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, rows, 1024]), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, mesh,
                                       ttnn.DRAM_MEMORY_CONFIG)
    STANDINS.append(t)
    rec = {"standin": name, "mb_per_card": round(rows * 2048 / 1e6, 3)}
    stage(mesh, f"standin {name}", **rec)
    return rec


def measured(mesh, fn, *a, **kw):
    a0 = R.dram_view(mesh)["allocated_gb"]
    out = fn(*a, **kw)
    return out, (R.dram_view(mesh)["allocated_gb"] - a0) * 1e9


def install_open_hooks(m, lanes_target=4):
    """wrap the constructors NC95DeviceBackend.__init__ calls (module attributes, looked up at call time) to log each
    and to add the stand-ins right after the last real one of each kind; restored when open_serving starts"""
    from models.demos.blackhole.nc95.tt import decode as D
    from models.demos.blackhole.nc95.tt import lanes as LN
    from models.demos.blackhole.nc95.tt import serving as SV
    from models.demos.blackhole.nc95.tt.fused import samp_ctl as SC

    lanes = m.lanes
    extra = lanes_target - lanes
    orig = {"new_state": m.new_state, "open_masks": m.open_masks, "Spec": D.SpecDecoder, "Dec": D.Decoder,
            "LaneSpec": LN.LaneSpecDecoder, "Laws": SC.SharedLaws, "open": SV.open_serving,
            "warm_prefill": SV.warm_prefill, "place": SV.place_embedding, "warm_decoder": SV.warm_decoder}
    seen = {"state": [], "spec": [], "dec": []}

    def open_masks(*a, **kw):
        out, b = measured(m.mesh, orig["open_masks"], *a, **kw)
        stage(m, "open_masks (N53 mask table)", mb=round(b / 1e6, 3))
        return out

    def new_state(*a, **kw):
        out, b = measured(m.mesh, orig["new_state"], *a, **kw)
        seen["state"].append(b)
        stage(m, f"new_state {len(seen['state'])}" + (" (+ the paged pool)" if len(seen["state"]) == 1 else ""),
              mb=round(b / 1e6, 3))
        if len(seen["state"]) == lanes:  # lanes 3, 4 and the packed-slot spare: the 2nd state's size (no pool)
            for i in range(extra):
                standin(m.mesh, f"lane {lanes + i + 1} fixed state", b)
            standin(m.mesh, "packed-slot spare (one lane's fixed state)", b)
        return out

    def laws(*a, **kw):
        out, b = measured(m.mesh, orig["Laws"], *a, **kw)
        stage(m, "SharedLaws (2 lanes)", mb=round(b / 1e6, 3))
        standin(m.mesh, f"SharedLaws {lanes_target} lanes (extra)", b * extra / lanes)
        return out

    def spec(*a, **kw):
        out, b = measured(m.mesh, orig["Spec"], *a, **kw)
        seen["spec"].append(b)
        stage(m, f"SpecDecoder {len(seen['spec'])}", mb=round(b / 1e6, 3))
        if len(seen["spec"]) == lanes:
            for i in range(extra):
                standin(m.mesh, f"SpecDecoder lane {lanes + i + 1}", b)
        return out

    def lanespec(*a, **kw):
        out, b = measured(m.mesh, orig["LaneSpec"], *a, **kw)
        stage(m, "LaneSpecDecoder (2 lanes)", mb=round(b / 1e6, 3))
        standin(m.mesh, f"LaneSpecDecoder {lanes_target} lanes (extra rows)", b * extra / lanes)
        return out

    def dec(*a, **kw):
        out, b = measured(m.mesh, orig["Dec"], *a, **kw)
        seen["dec"].append(b)
        stage(m, f"Decoder {len(seen['dec'])}", mb=round(b / 1e6, 3))
        if len(seen["dec"]) == lanes:
            for i in range(extra):
                standin(m.mesh, f"Decoder lane {lanes + i + 1}", b)
        return out

    def restore():
        m.new_state, m.open_masks = orig["new_state"], orig["open_masks"]
        D.SpecDecoder, D.Decoder, LN.LaneSpecDecoder, SC.SharedLaws = orig["Spec"], orig["Dec"], orig["LaneSpec"], orig["Laws"]
        SV.open_serving = orig["open"]

    def mapped(key, name):  # open_serving's own steps (module globals, looked up at call time): a map either side
        def f(*a, **kw):
            dram_map(m, f"before {name}")
            out = orig[key](*a, **kw)
            dram_map(m, f"after {name}")
            return out
        return f

    @functools.wraps(orig["open"])
    def open_serving(*a, **kw):
        restore()  # the classes are real again before any isinstance check of the open
        stage(m, "before open_serving")
        dram_map(m, "before open_serving")
        SV.warm_prefill, SV.place_embedding = mapped("warm_prefill", "warm_prefill"), mapped("place", "place_embedding")
        try:
            info = orig["open"](*a, **kw)
        finally:
            SV.warm_prefill, SV.place_embedding = orig["warm_prefill"], orig["place"]
        dram_map(m, "after open_serving")
        stage(m, "after open_serving")
        return info

    m.new_state, m.open_masks = new_state, open_masks
    D.SpecDecoder, D.Decoder, LN.LaneSpecDecoder, SC.SharedLaws = spec, dec, lanespec, laws
    SV.open_serving = open_serving
    return restore


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--trace-mb", type=int, default=192)
    ap.add_argument("--steps", type=int, default=6, help="decode steps per round")
    ap.add_argument("--blocks", default="all", help="simulator: a block subset (and --ctx)")
    ap.add_argument("--ctx", type=int, default=CTX)
    ap.add_argument("--chunk", type=int, default=CHUNK)
    a = ap.parse_args()
    ctx, chunk = a.ctx, a.chunk
    assert os.environ.get("NC95_KV_PAGED") == "1" and RS.RESIDENT, "the target shape: NC95_KV_PAGED=1 NC95_TRACE_RESIDENT=1"
    M.LANE_MAX_CTX = max(M.LANE_MAX_CTX, ctx)  # stand-in: S1 pool of 2 x ctx (see the module docstring)
    corpus = json.load(open(BENCH))
    pool = [t for c in corpus for t in c["tokens"]]
    tokens = (pool * (-(-ctx // len(pool))))[:ctx]
    blocks = None if a.blocks == "all" else [int(x) for x in a.blocks.split(",")]
    out = {"args": vars(a), "load_start": load_avg(), "env": {k: v for k, v in os.environ.items() if k.startswith("NC95")},
           "stages": STAGES, "maps": MAPS, "chunks": [], "rounds": []}
    ok, err = False, None
    T0[0] = time.time()
    OL.install()
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    out["mesh_open_s"] = round(time.time() - T0[0], 2)
    stage(mesh, "mesh open (trace region, CQs)", cqs=getattr(mesh, "nc95_cqs", None))
    import ttnn

    from models.demos.blackhole.nc95.tools.nc95_vllm import NC95DeviceBackend
    from models.demos.blackhole.nc95.tt import sampling as S

    try:
        t1 = time.time()
        m = M.NC95Device(mesh, max_ctx=ctx, blocks=blocks, load_mtp=True, load_head=True, lanes=2)
        out["model_open"] = OL.open_split(time.time() - t1)
        cp = require_cached(m)
        out["cache"] = None if cp is None else {"slots": cp.config.slots, "cached": list(cp.config.cached),
                                                 "stream": cp.streamer is not None}
        stage(m, "NC95Device (resident weights, K128 slots, stream buffers, cache path)")
        install_open_hooks(m)
        t2 = time.time()
        be = NC95DeviceBackend(m, 2, a.depth, True, seg=None, open_serving=True, grammar=True)
        out["backend_open_s"] = round(time.time() - t2, 2)
        sv = be.serving
        out["serving"] = {k: sv.get(k) for k in ("seg", "open_s", "decode_s", "forms_s", "dsa_s", "programs",
                                                 "program_dram_mb", "fit", "budget_mb", "emb_moved_end",
                                                 "emb_merges_top_end", "dram_free_gb", "dram_largest_free_gb",
                                                 "record", "record_s", "record_trace_mb", "table_kept")}
        out["open_total_s"] = round(time.time() - T0[0], 2)
        rs = RS.state(m)
        prm = [S.SamplingParams(temperature=1.0, min_p=0.005, seed=11 + 11 * l) for l in range(2)]
        live = {}
        tm = {"evict": None, "at_pass": None}
        pf = m._prefill_fixed

        def at_pass(*x, **kw):  # the pass's view after the eviction decision (the table released or not)
            emb = getattr(m, "emb_dev", None)
            tm["at_pass"] = {**_view(m.mesh), "table_resident": bool(emb is not None and emb.resident)}
            return pf(*x, **kw)

        m._prefill_fixed = at_pass

        def chunk_at(lane, start):
            st = be.states[lane]
            c0, mm0 = rs.stats["captures"], rs.stats["mismatch"]
            tb = time.time()
            with RS.section(m, "prefill"):
                be._state_changed(lane)
                m.reset_state(st)
                st["pos"] = start
                t0, g_last = m.prefill(tokens[: start + chunk], st, seg=be.seg, mtp=True, params=prm[lane])
                # start() writes drafter rows past the chunk: not at the context's end (round 1 has no decode after it)
                if start + chunk < ctx:
                    drafts = be.one[lane].start(g_last, start + chunk)  # start() frees g_last
                else:  # run 3 (12-25): a skipped start() left g_last alive, a new block the residency rule caught
                    drafts = None
                    if g_last is not None:
                        ttnn.deallocate(g_last)
            need = M.prefill_need_mb(min(be.seg, chunk))
            ap_ = tm["at_pass"]
            rec = {"lane": lane, "rows": [start, start + chunk], "s": round(time.time() - tb, 2), "need_mb": round(need, 1),
                   "at_pass": ap_, "margin_mb": round(ap_["free_gb"] * 1e3 - need, 1),
                   "largest_minus_need_mb": round(ap_["largest_gb"] * 1e3 - need, 1),
                   "evict_log": (m.evict_log[-1] if m.evict_log else None), "captures": rs.stats["captures"] - c0,
                   "mismatch": rs.stats["mismatch"] - mm0}
            out["chunks"].append(rec)
            print("n38 probe chunk", json.dumps(rec), flush=True)
            stage(m, f"after chunk lane {lane} {start}")
            live[lane] = {"P": start + chunk, "out": [int(t0)], "drafts": drafts}

        def steps(lanes, n, name):
            c0 = rs.stats["captures"]
            ms = []
            for _ in range(n):
                req = {l: (live[l]["out"][-1], live[l]["drafts"], live[l]["P"] + len(live[l]["out"]) - 1, prm[l])
                       for l in lanes}
                ts = time.time()
                res = be.spec_step(req)
                ms.append(round(1e3 * (time.time() - ts), 2))
                for l, (em, nd) in res.items():
                    live[l]["out"] += em
                    live[l]["drafts"] = nd
            rec = {"round": name, "lanes": lanes, "steps_ms": ms, "captures": rs.stats["captures"] - c0,
                   "region_mb": round(RS.region_mb(m.mesh)[0], 2), "largest_region_free_mb": round(RS.largest_mb(m.mesh), 2),
                   "kind_mb": {"/".join(str(x) for x in k): round(v, 2) for k, v in rs.sizes.items()}}
            out["rounds"].append(rec)
            print("n38 probe round", json.dumps(rec), flush=True)
            stage(m, f"after round {name}")

        chunk_at(0, ctx - chunk)  # 1. the last rows of the context (no decode room after it)
        chunk_at(1, ctx - 2 * chunk)  # 2.
        steps([1], a.steps, "1 lane")
        chunk_at(0, ctx - 2 * chunk)  # 3.
        steps([0, 1], a.steps, "2 lanes")
        chunk_at(0, ctx - 2 * chunk)  # 4. kept
        steps([0, 1], a.steps, "2 lanes again")
        out["residency"] = dict(rs.stats)
        out["traces"] = {f"{type(d).__name__}@{i}": [str(k) for k in d.traces] for i, d in enumerate(m.decoders)
                         if getattr(d, "traces", None)}
        out["cache_summary"] = None if cp is None else cp.summary()
        ok = True
    except Exception as e:  # noqa: BLE001 (recorded; the verdict fails)
        err = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        out["error"] = err
        out["load_end"] = load_avg()
        out["wall_s"] = round(time.time() - T0[0], 1)
        try:
            R.close_mesh(mesh)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
    out["verdict"] = verdict(out) if ok else {"ran": False}
    out["ok"] = ok and all(out["verdict"].values())
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print("n38 probe", "PASS" if out["ok"] else "FAIL", out["verdict"], flush=True)
    return 0 if out["ok"] else 3


def verdict(out) -> dict:
    sv, st = out["serving"], out["residency"]
    fit = sv.get("fit") or {}
    v = {"seg_chunk": sv.get("seg") == out["args"]["chunk"],
         "open_margin": (fit.get("margin_released_mb") or -1) >= MARGIN_MB,
         "chunk_margins": bool(out["chunks"]) and all(c["margin_mb"] >= MARGIN_MB for c in out["chunks"]),
         "no_mismatch": st.get("mismatch", 1) == 0, "no_capture_failed": st.get("capture_failed", 0) == 0,
         "no_eviction": st.get("evicted", 1) == 0,
         "kept": bool(out["rounds"]) and out["rounds"][-1]["captures"] == 0}
    return v


if __name__ == "__main__":
    sys.exit(main())
