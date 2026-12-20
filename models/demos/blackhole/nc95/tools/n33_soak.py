# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N33 layout soak: is the DRAM layout static after the serving open? Two lanes of --ctx (default 131072) caches,
the serving open (seg 8192 fixed forms, misses forbidden), then --cycles admit cycles on both lanes alternating a
--long-row prompt (the ctx32k prompt's tokens repeated, as n13_open131k) and the ctx32k prompt (--pattern cycles:
cycle i runs lane 0 long / lane 1 short when i is even, the other way round when odd; --pattern queue: one run of
2 x cycles requests, long and short alternating, so lanes are admitted while the other lane decodes).

After every admit (the prefill's transients freed; the other lane's decode traces may be alive) it logs the per-card
free / largest free DRAM, and after every cycle (traces released) the same plus the bank-0 block table diffed against
the one after the open: every allocated block that was not there after the open, attributed to the live tensor at its
address (walk of the model, the states and the drivers), and the free blocks above / below it.

Pass (the coordinator's soak criterion): neither free nor largest trends down after the first cycle.

    /data/tools/tt-hw -n nc95-n33-soak .../paged/hwguard.sh 3600 python models/demos/blackhole/nc95/tools/n33_soak.py \
        --prompts .../bench_prompts.json --out soak.json
"""

import argparse
import json
import os
import time

from models.demos.blackhole.nc95.tools.common import load_avg, serve_open
from models.demos.blackhole.nc95.tools.n33_ledger import walk
from models.demos.blackhole.nc95.tt import runtime as R


def block_table(mesh, tag):
    """bank-0 DRAM block table [(addr, size, allocated)] from ttnn.dump_device_memory_state's detailed CSV"""
    import ttnn

    ttnn.dump_device_memory_state(mesh, prefix=f"n33soak_{tag}_")
    path = os.path.join(os.environ.get("TT_METAL_LOGS_PATH", "."), "generated", "reports",
                        f"n33soak_{tag}_detailed_memory_usage.csv")
    lines = open(path).read().splitlines()
    try:
        os.remove(path)
    except OSError:
        pass
    i = next(j for j, ln in enumerate(lines) if ln.strip().strip(",").startswith("DRAM"))
    i = next(j for j in range(i, len(lines)) if lines[j].startswith("Block table:"))
    blocks = []
    for ln in lines[i + 2:]:
        f = ln.split()
        if len(f) != 6 or not f[0].isdigit():
            break
        blocks.append((int(f[1]), int(f[2]), f[5] == "yes"))
    return sorted(blocks)


def live_addrs(roots):
    """bank-0 DRAM address -> path of every live device tensor reachable from roots"""
    import ttnn

    ts, seen, out = [], set(), {}
    for name, obj in roots:
        walk(obj, name, ts, seen)
    for path, t in ts:
        try:
            if t.storage_type() != ttnn.StorageType.DEVICE or not t.is_allocated():
                continue
            d = ttnn.get_device_tensors(t)[0]
            if d.memory_config().buffer_type != ttnn.BufferType.DRAM:
                continue
            out.setdefault(int(d.buffer_address()), path)
        except Exception:  # noqa: BLE001
            continue
    return out


def diff(base, now, addrs):
    """blocks allocated now that were not after the open (with their neighbours' free sizes), and blocks gone"""
    b0 = {(a, s) for a, s, al in base if al}
    b1 = {(a, s) for a, s, al in now if al}
    idx = {a: k for k, (a, s, al) in enumerate(now)}
    MB = 1e6
    new = []
    for a, s in sorted(b1 - b0):
        k = idx[a]
        lo = now[k - 1] if k > 0 else None
        hi = now[k + 1] if k + 1 < len(now) else None
        new.append({"addr": a, "mb_bank": round(s / MB, 3), "tensor": addrs.get(a, "?"),
                    "free_below_mb": round(lo[1] / MB, 2) if lo and not lo[2] else 0.0,
                    "free_above_mb": round(hi[1] / MB, 2) if hi and not hi[2] else 0.0})
    gone = [{"addr": a, "mb_bank": round(s / MB, 3)} for a, s in sorted(b0 - b1)]
    free = sorted((s for a, s, al in now if not al), reverse=True)
    return {"new": new, "gone": gone, "new_mb_bank": round(sum(x["mb_bank"] for x in new), 3),
            "free_blocks_mb_bank": [round(s / MB, 2) for s in free[:6]]}


def trend(xs):
    """least-squares slope per cycle (MB) of xs"""
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = (n - 1) / 2, sum(xs) / n
    return sum((i - mx) * (x - my) for i, x in enumerate(xs)) / sum((i - mx) ** 2 for i in range(n))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ctx", type=int, default=131072)
    ap.add_argument("--long", type=int, default=130000)
    ap.add_argument("--cycles", type=int, default=20)
    ap.add_argument("--max-new", type=int, default=17)
    ap.add_argument("--pattern", choices=["cycles", "queue"], default="cycles")
    ap.add_argument("--greedy", action="store_true", help="greedy requests (default: sampled, T 1.0 top_p 1.0 min_p 0.005)")
    ap.add_argument("--spec", type=int, default=1)
    ap.add_argument("--trace-mb", type=int, default=R.TRACE_MB)
    a = ap.parse_args()
    t_all = time.time()
    P = {p["id"]: p for p in json.load(open(a.prompts))}
    c = P["ctx32k"]["tokens"]
    long0 = (c[:1] + (c[1:] * (a.long // len(c) + 2)))[: a.long]
    out = {"args": vars(a), "load_start": load_avg(), "admits": [], "cycles": []}
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    from models.demos.blackhole.nc95.tt import sampling as S
    from models.demos.blackhole.nc95.tt.lanes import LaneDriver
    from models.demos.blackhole.nc95.tt.model import NC95Device

    def params(i):
        if a.greedy:
            return None
        return S.SamplingParams(temperature=1.0, top_p=1.0, min_p=0.005, seed=1000 + i)

    def dv():
        v = R.dram_view(mesh)
        return {"free_mb": round(v["free_gb"] * 1e3, 2), "largest_mb": round(v["largest_free_gb"] * 1e3, 2)}

    try:
        m = NC95Device(mesh, max_ctx=a.ctx, lanes=2)
        out["model_load_s"] = m.load_s
        states = [m.new_state() for _ in range(2)]
        d = LaneDriver(m, spec=bool(a.spec), states=states)
        serve_open(m, states, [d], out=out)
        roots = [("m", m), ("state", states), ("dec", d)]
        m.release_traces()
        out["after_open"] = dv()
        base = block_table(mesh, "open")
        print("after open", out["after_open"], flush=True)
        adm = d._admit
        cyc = [0]

        def admit(lane, req):  # log free / largest after every admit
            s = adm(lane, req)
            r = {"cycle": cyc[0], "lane": lane, "id": req["id"], "P": s["P"], "prefill_s": round(s["prefill_s"], 2),
                 **dv()}
            out["admits"].append(r)
            print("admit", r, flush=True)
            return s

        d._admit = admit

        def req(i, long_):
            return {"id": f"{'L' if long_ else 'S'}{i}", "tokens": long0 if long_ else c, "max_new": a.max_new,
                    "params": params(i)}

        def end_cycle(i, t0, res):
            m.release_traces()
            r = {"cycle": i, "wall_s": round(time.time() - t0, 1), **dv(),
                 "diff": diff(base, block_table(mesh, f"c{i}"), live_addrs(roots)), "load": load_avg(),
                 "gen": {s["id"]: len(s["gen"]) for s in res}}
            out["cycles"].append(r)
            print("cycle", json.dumps({k: v for k, v in r.items() if k != "diff"}), "new blocks", r["diff"]["new"][:8],
                  flush=True)

        if a.pattern == "cycles":
            for i in range(a.cycles):
                cyc[0] = i
                t0 = time.time()
                res = d.run([req(2 * i, i % 2 == 0), req(2 * i + 1, i % 2 == 1)])
                end_cycle(i, t0, res)
        else:
            t0 = time.time()
            res = d.run([req(i, i % 2 == 0) for i in range(2 * a.cycles)])
            end_cycle(0, t0, res)
        # pass: after the first cycle, neither free nor largest trends down (least-squares slope > -0.05 MB per
        # cycle) or falls more than 1 MB under its first later value: per-cycle ends (traces released) and per admit
        # group (lane x prompt kind: the same traces alive at the same point)
        ad, ce = out["admits"], out["cycles"]
        groups = {}
        for x in ad:
            if a.pattern == "queue" or x["cycle"] >= 1:
                groups.setdefault(f"lane{x['lane']}_{x['id'][0]}", []).append(x)
        if a.pattern == "cycles":
            groups["cycle_end"] = ce[1:]
        out["trend_mb"], ok = {}, True
        for g, xs in groups.items():
            xs = xs[1:] if a.pattern == "queue" else xs  # queue: the group's first admit is the "first cycle"
            for k in ("free_mb", "largest_mb"):
                v = [x[k] for x in xs]
                if len(v) < 2:
                    continue
                sl, drop = trend(v), v[0] - min(v)
                out["trend_mb"][f"{g}.{k}"] = {"slope": round(sl, 3), "first": v[0], "min": min(v), "last": v[-1]}
                ok = ok and sl > -0.05 and drop <= 1.0
        out["pass"] = bool(out["trend_mb"]) and ok
        print("soak", json.dumps({k: out[k] for k in ("after_open", "trend_mb", "pass")}),
              flush=True)
    finally:
        R.close_mesh(mesh)
    out["wall_s"] = time.time() - t_all
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
