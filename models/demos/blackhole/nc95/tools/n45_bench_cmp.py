# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N45: compare two n23_bench outputs (A = int, B = N45) token by token, plus a perf summary. CPU only.

  B=1          every (prompt, arm, rep) gen identical (lane-0 / B=1 keys unchanged by N45).
  B=2 off      lane-0 sequences identical (their keys are unchanged and plain decode carries no state across a switch).
  B=2 MTP      lane-0 sequences identical up to the first decoder switch in either run. After a switch the new decoder
               accepts the drafts as point masses for one step, and the partner's (lane 1) changed draws move the
               switch. Reported, not gated.
  lane 1       reported (expected to differ: these are the keys N45 changes).
Perf: B=1 steady tok/s per arm, B=2 paired aggregate tok/s per arm, B / A.

    python models/demos/blackhole/nc95/tools/n45_bench_cmp.py A.json [A2.json] --b B.json [B2.json]
"""

import argparse
import json


def first_div(a, b):
    return next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def switch_tok(seq):
    """the token count when the sequence first changed decoder (B -> 1 or 1 -> B), None if never"""
    n, prev = 1, None
    for mode, e in zip(seq["step_mode"], seq["emitted"]):
        mode = mode.lstrip("e")
        if prev is not None and mode != prev:
            return n
        prev = mode
        n += e
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a", nargs="+")
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--out")
    x = ap.parse_args()
    A = [json.load(open(p)) for p in x.a]
    B = [json.load(open(p)) for p in x.b]
    rep = {"b1": [], "b2": [], "perf": {}}
    ok = True
    a0, b0 = A[0], B[0]
    if a0.get("b1") and b0.get("b1"):
        ia = {(i["id"], i["arm"], i["rep"]): i["gen"] for i in a0["b1"]["items"]}
        for i in b0["b1"]["items"]:
            k = (i["id"], i["arm"], i["rep"])
            same = ia.get(k) == i["gen"]
            ok &= same
            rep["b1"].append({"key": k, "same": same, "first_div": first_div(ia.get(k, []), i["gen"])})
    if a0.get("b2") and b0.get("b2"):
        for arm, ra in a0["b2"].items():
            rb = b0["b2"].get(arm)
            if rb is None:
                continue
            for sid, sa in ra["seqs"].items():
                sb = rb["seqs"][sid]
                fd = first_div(sa["gen"], sb["gen"])
                sw = [s for s in (switch_tok(sa), switch_tok(sb)) if s is not None]
                sw = min(sw) if sw else None
                row = {"arm": arm, "id": sid, "lane": sa["lane"], "lane_b": sb["lane"], "first_div": fd, "switch": sw}
                if sa["lane"] == 0 and sb["lane"] == 0:
                    row["gated"] = True
                    row["ok"] = fd is None if arm == "off" else (fd is None or (sw is not None and fd >= sw))
                    ok &= row["ok"]
                rep["b2"].append(row)
    for b in ("b1", "b2"):
        for arm in (a0.get(b) or {}).get("agg", {}) if b == "b1" else (a0.get(b) or {}):
            def val(r):
                return r[b]["agg"][arm]["steady_tok_s"] if b == "b1" else r[b][arm]["agg"]["paired_agg_tok_s"]
            va, vb = [val(r) for r in A if r.get(b)], [val(r) for r in B if r.get(b)]
            if va and vb and all(va) and all(vb):
                ma, mb = sum(va) / len(va), sum(vb) / len(vb)
                rep["perf"][f"{b}_{arm}"] = {"A": va, "B": vb, "ratio": mb / ma}
    rep["ok"] = bool(ok)
    for k in ("b1", "b2"):
        for r in rep[k]:
            print(k, json.dumps(r))
    print("perf", json.dumps(rep["perf"]))
    print("ok", ok)
    if x.out:
        json.dump(rep, open(x.out, "w"), indent=1)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
