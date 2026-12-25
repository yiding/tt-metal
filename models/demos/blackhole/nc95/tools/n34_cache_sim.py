# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N34 B2 check (simulator-sized, or a card): tt/prefix_cache.PrefixCache with DeviceOps on one lane state of a block
subset with the MTP drafter. Prompts: A (P_A tokens), C (unrelated), B = A[:h] + other tokens (shares a grid point),
A2 = A + [t0_A] + more (the conversation's next prompt).

  hit     cold B (reference: reset + NC95Device.prefill) vs PrefixCache: A, C (A's points spilled: one KV image to the
          host), then B (host mode: KV + GDP H2D at the grid point h, then the cold passes after h): first token, last
          hidden, drafter output, every cache row < P_B and the GDP states BITWISE (strict_cold, drafter row matches)
  own     A, then A2 (own continuation of the lane at P_A: front rows, the pending t0 is the drafter row's token)
  restore A, C, B, then A2 (host mode: the prompt point P_A, KV + GDP H2D): BITWISE the own continuation (q38fn
          W19's a1 / b / a2: evict + restore == keep). One cache runs A, C, B, A2 (7 prefills in all: the sim is slow)

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so python .../n34_cache_sim.py --out f.json
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--blocks", type=int, nargs="*", default=[2, 3])
    ap.add_argument("--seg", type=int, default=64)
    ap.add_argument("--max-ctx", type=int, default=512)
    ap.add_argument("--pa", type=int, default=150)
    ap.add_argument("--h", type=int, default=128, help="B shares A[:h + 5]; the grid point used is h")
    a = ap.parse_args()
    toks = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"]
    A = toks[: a.pa]
    C = toks[1000 : 1000 + 90]
    B = A[: a.h + 5] + toks[2000:2030]
    out = {"args": vars(a), "load_start": load_avg(), "checks": {}}
    mesh = R.open_mesh(a.tp)
    import ttnn

    from models.demos.blackhole.nc95.tt.model import NC95Device
    from models.demos.blackhole.nc95.tt.prefix_cache import DeviceOps, PrefixCache

    def cards(t):
        return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]

    def snap(m, st, P, g):
        s = {"h_last": cards(st["h_last"])[0], "g": cards(g)[0]}
        for bi, L in m.layers.items():
            ls = st["layers"][bi]
            if L["kind"] == "gdp":
                s[f"S{bi}"], s[f"win{bi}"] = cards(ls["S"]), cards(ls["win"])
            else:
                for k in ("k", "v", "ik", "kvp"):
                    if k in ls:
                        s[f"{k}{bi}"] = cards(ls[k])[0][0, 0, :P]
        for k in ("k", "v", "ik", "kvp"):
            if k in st.get("mtp", {}):
                s[f"mtp_{k}"] = cards(st["mtp"][k])[0][0, 0, :P]
        return s

    def cmp(x, y):
        if isinstance(x, list):
            r = [cmp(a_, b_) for a_, b_ in zip(x, y)]
            return {"bitwise": all(v["bitwise"] for v in r), "maxdiff": max(v["maxdiff"] for v in r)}
        return {"bitwise": bool(torch.equal(x, y)), "maxdiff": float((x - y).abs().max()) if x.numel() else 0.0}

    def compare(name, r0, r1):
        (t0a, sa), (t0b, sb) = r0, r1
        r = {"t0": [t0a, t0b], **{k: cmp(sa[k], sb[k]) for k in sa}}
        r["ok"] = t0a == t0b and all(v["bitwise"] for k, v in r.items() if isinstance(v, dict))
        out["checks"][name] = r
        print(name, json.dumps(r), flush=True)
        return r["ok"]

    ok_all = True
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, blocks=a.blocks, load_mtp=True, load_head=True)
        st = m.new_state(mtp=True)
        seg = a.seg

        def cold(P):
            m.reset_state(st)
            t0, g = m.prefill(P, st, seg=seg, mtp=True)
            return t0, snap(m, st, len(P), g)

        t1 = time.time()
        ref_b = cold(B)
        # one cache (not strict: B's point is a grid point either way): A, C (A spilled), B (hit), A2 (restore)
        ops = DeviceOps(m, [st], seg)
        c = PrefixCache(ops, 1, seg)
        m.reset_state(st)
        dec = []

        def run(P):
            t0, g, d = c.prefill(0, P, mtp=True)
            dec.append({"P": len(P), "mode": d.mode, "start": d.start, "drafter": d.drafter, "clean": d.clean})
            return t0, g

        t0a, _ = run(A)
        run(C)
        t0b, gb = run(B)
        hit = (t0b, snap(m, st, len(B), gb))
        assert dec[-1]["mode"] == "host" and dec[-1]["start"] == a.h and dec[-1]["clean"], dec
        ok_all &= compare("hit_vs_cold", ref_b, hit)
        A2 = A + [t0a] + toks[3000:3020]
        t0x, gx = run(A2)
        rst = (t0x, snap(m, st, len(A2), gx))
        assert dec[-1]["mode"] == "host" and dec[-1]["start"] == a.pa and dec[-1]["drafter"] == "ok", dec
        out["decisions"], out["timings"] = dec, ops.T.timings
        ops2 = DeviceOps(m, [st], seg)
        c2 = PrefixCache(ops2, 1, seg)
        m.reset_state(st)
        c2.prefill(0, A, mtp=True)
        t0o, go, do = c2.prefill(0, A2, mtp=True)
        assert do.mode == "own" and do.start == a.pa and do.drafter == "ok", do
        own = (t0o, snap(m, st, len(A2), go))
        ok_all &= compare("restore_vs_own", own, rst)
        out["sim_s"] = round(time.time() - t1, 1)
    finally:
        out["ok"] = ok_all
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)
    print("ALL OK" if ok_all else "FAIL", flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
