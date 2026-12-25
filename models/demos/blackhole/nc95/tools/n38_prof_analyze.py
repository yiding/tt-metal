# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 profile analysis (host only): n38_tf_rows --mode prof outputs of the cache off and on (cached blocks from the on
arm), per block (rows1 / rows3), chip 0 (--chip), the median over the measured steps:

- the step: first program start -> last program end, kernel sum, idle (span - union of busy time);
- per layer (label layer = block index): span from its first program start to the next layer's first start, kernel
  sum, programs, idle inside; off vs on and the difference, cached layers marked;
- the op listing of one cached layer (--block, default the first cached) in both arms: op, site, kernel us, the gap
  before it (from the previous program's end), so a segment boundary shows as a gap.

    python n38_prof_analyze.py --off prof_off.json --on prof_on6.json [--block 41] [--json out.json]
"""

import argparse
import json
import statistics


def steps_rows(d, blk, chip):
    labels = d["labels"]
    out = []
    for s in d["prof"][blk]["steps"]:
        rows = sorted((r for r in s["programs"] if r[0] == chip), key=lambda r: r[1])
        out.append([{"start": r[1], "end": r[2], "kns": r[3], "cores": r[4], "op": labels[r[5]][0],
                     "comp": labels[r[5]][1], "site": labels[r[5]][2], "layer": labels[r[5]][3],
                     "unit": labels[r[5]][5] if len(labels[r[5]]) > 5 else "-"} for r in rows])
    return out


def busy(rows):
    """union of [start, end) intervals"""
    tot, cur_s, cur_e = 0, None, None
    for r in sorted(rows, key=lambda r: r["start"]):
        if cur_e is None or r["start"] > cur_e:
            if cur_e is not None:
                tot += cur_e - cur_s
            cur_s, cur_e = r["start"], r["end"]
        else:
            cur_e = max(cur_e, r["end"])
    return tot + ((cur_e - cur_s) if cur_e is not None else 0)


def layer_table(rows):
    """{layer: (span ns to the next layer's first start, kernel ns, programs, idle ns)} for one step"""
    first = {}
    for r in rows:
        if r["layer"] >= 0 and r["layer"] not in first:
            first[r["layer"]] = r["start"]
    order = sorted(first, key=first.get)
    end = rows[-1]["end"] if rows else 0
    out = {}
    for i, L in enumerate(order):
        nxt = first[order[i + 1]] if i + 1 < len(order) else end
        mine = [r for r in rows if r["layer"] == L]
        win = [r for r in rows if first[L] <= r["start"] < nxt]
        out[L] = (nxt - first[L], sum(r["kns"] for r in mine), len(mine), (nxt - first[L]) - busy(win))
    return out


def step_stats(rows):
    span = rows[-1]["end"] - rows[0]["start"] if rows else 0
    return {"span_us": span / 1e3, "kernel_us": sum(r["kns"] for r in rows) / 1e3, "programs": len(rows),
            "idle_us": (span - busy(rows)) / 1e3}


def med(xs):
    return statistics.median(xs) if xs else float("nan")


def listing(rows, L):
    mine = [r for r in rows if r["start"] >= min(x["start"] for x in rows if x["layer"] == L)]
    out, prev = [], None
    lay = [r for r in rows if r["layer"] == L]
    t0, t1 = lay[0]["start"], lay[-1]["end"]
    for r in mine:
        if r["start"] >= t1:
            break
        gap = (r["start"] - prev) / 1e3 if prev is not None else 0.0
        out.append({"op": r["op"].split(".")[-1], "site": r["site"], "layer": r["layer"], "kernel_us": r["kns"] / 1e3,
                    "gap_us": gap, "at_us": (r["start"] - t0) / 1e3})
        prev = r["end"] if prev is None else max(prev, r["end"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", required=True)
    ap.add_argument("--on", required=True)
    ap.add_argument("--chip", type=int, default=0)
    ap.add_argument("--block", type=int, default=None)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    off, on = json.load(open(a.off)), json.load(open(a.on))
    cached = set(on.get("cached_blocks") or [])
    res = {"cached_blocks": sorted(cached)}
    for blk in ("rows1", "rows3"):
        so, sn = steps_rows(off, blk, a.chip), steps_rows(on, blk, a.chip)
        st = {k: {n: med([step_stats(r)[n] for r in s]) for n in ("span_us", "kernel_us", "programs", "idle_us")}
              for k, s in (("off", so), ("on", sn))}
        print(f"== {blk} step (median of {len(so)} / {len(sn)} steps): " + " | ".join(
            f"{k} span {v['span_us']:.1f} kernel {v['kernel_us']:.1f} idle {v['idle_us']:.1f} us, {v['programs']:.0f} programs"
            for k, v in st.items()))
        to, tn = [layer_table(r) for r in so], [layer_table(r) for r in sn]
        layers = sorted(set(to[0]) | set(tn[0]))
        tab = {}
        for L in layers:
            vo = [t[L] for t in to if L in t]
            vn = [t[L] for t in tn if L in t]
            o = [med([v[i] for v in vo]) / (1e3 if i != 2 else 1) for i in range(4)]
            n = [med([v[i] for v in vn]) / (1e3 if i != 2 else 1) for i in range(4)]
            tab[L] = {"off": o, "on": n}
        dc = [tab[L]["on"][0] - tab[L]["off"][0] for L in layers if L in cached]
        dr = [tab[L]["on"][0] - tab[L]["off"][0] for L in layers if L not in cached]
        print(f"  layer span on - off: cached {len(dc)} layers sum {sum(dc):+.1f} us (mean {sum(dc) / max(1, len(dc)):+.1f}),"
              f" resident {len(dr)} layers sum {sum(dr):+.1f} us")
        print("  layer   span off/on (us)   kernel off/on   programs off/on   idle off/on")
        for L in layers:
            o, n = tab[L]["off"], tab[L]["on"]
            mark = "*" if L in cached else " "
            print(f"  {mark}{L:4d} {o[0]:8.1f} {n[0]:8.1f} {n[0] - o[0]:+7.1f} | {o[1]:7.1f} {n[1]:7.1f} | {o[2]:4.0f} "
                  f"{n[2]:4.0f} | {o[3]:6.1f} {n[3]:6.1f}")
        L = a.block if a.block is not None else (min(cached) if cached else None)
        if L is not None:
            lo, ln = listing(so[0], L), listing(sn[0], L)
            print(f"  -- block {L} op listing, first measured step (off | on)")
            for i in range(max(len(lo), len(ln))):
                x = lo[i] if i < len(lo) else None
                y = ln[i] if i < len(ln) else None
                f = lambda z: (f"{z['op'][:28]:28s} {z['kernel_us']:7.1f} gap {z['gap_us']:6.1f}" if z else " " * 50)  # noqa: E731
                print(f"    {f(x)} | {f(y)} {y['site'] if y else ''}")
            res.setdefault("listing", {})[blk] = {"off": lo, "on": ln}
        res[blk] = {"step": st, "layers": {str(k): v for k, v in tab.items()}}
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
