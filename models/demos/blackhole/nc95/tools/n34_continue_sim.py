# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N34 integration check (simulator-sized, or a card): continuation prefill (NC95Device.prefill from st["pos"] > 0)
against the cold prefill of the same prompt, on a block subset with the MTP drafter:

  grid   prefill tokens[:h] (h = k * seg), rewrite the drafter row h-1 with token h (mtp_row), continue to P:
         the passes after h are the cold plan's, so the first token, the last hidden, the drafter output, every cache
         and the GDP states must be BITWISE the cold prefill's (the drafter row h-1 too, if the drafter's rows are
         form-invariant; reported)
  off    the same from a start s off the tile grid (front rows): first token equal (greedy), hidden / drafter output /
         caches rows >= s / GDP state close (max |diff| reported); rows < s bitwise (they are the first prefill's)

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so python .../n34_continue_sim.py --blocks 2 3 --out f.json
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
    ap.add_argument("--prompt-len", type=int, default=300)
    ap.add_argument("--seg", type=int, default=128)
    ap.add_argument("--max-ctx", type=int, default=512)
    ap.add_argument("--starts", type=int, nargs="*", default=[141, 133])
    ap.add_argument("--skip-grid", action="store_true")
    a = ap.parse_args()
    toks = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"]
    prompt = toks[: a.prompt_len]
    P = len(prompt)
    out = {"args": vars(a), "load_start": load_avg(), "checks": {}}
    mesh = R.open_mesh(a.tp)
    import ttnn

    from models.demos.blackhole.nc95.tt.model import NC95Device

    def cards(t):
        return [ttnn.to_torch(d).float() for d in ttnn.get_device_tensors(t)]

    def snap(m, st):
        s = {"h_last": cards(st["h_last"])[0]}
        for bi, L in m.layers.items():
            ls = st["layers"][bi]
            if L["kind"] == "gdp":
                s[f"S{bi}"], s[f"win{bi}"] = cards(ls["S"]), cards(ls["win"])
            else:
                for k in ("k", "v", "ik", "kvp"):
                    if k in ls:
                        s[f"{k}{bi}"] = cards(ls[k])[0][0, 0]
        for k in ("k", "v", "ik", "kvp"):
            if k in st.get("mtp", {}):
                s[f"mtp_{k}"] = cards(st["mtp"][k])[0][0, 0]
        return s

    def cmp(x, y, rows=None):
        if isinstance(x, list):
            r = [cmp(a_, b_, rows) for a_, b_ in zip(x, y)]
            return {"bitwise": all(v["bitwise"] for v in r), "maxdiff": max(v["maxdiff"] for v in r)}
        first = None
        if rows is not None:
            x, y = x[rows[0] : rows[1]], y[rows[0] : rows[1]]
            ne = (x != y).reshape(x.shape[0], -1).any(-1).nonzero()
            first = rows[0] + int(ne[0]) if ne.numel() else None  # the first differing row (row by row vs cold)
        r = {"bitwise": bool(torch.equal(x, y)), "maxdiff": float((x - y).abs().max()) if x.numel() else 0.0}
        if first is not None:
            r["first_row"] = first
        return r

    ok_all = True
    t_start = time.time()
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, blocks=a.blocks, load_mtp=True, load_head=True)
        st = m.new_state(mtp=True)
        seg = a.seg
        m.reset_state(st)
        t0c, gc = m.prefill(prompt, st, seg=seg, mtp=True)
        cold = snap(m, st)
        cold["g"] = cards(gc)[0]
        out["cold_s"] = round(time.time() - t_start, 1)
        print("cold", t0c, out["cold_s"], flush=True)
        for name, h in ([] if a.skip_grid else [("grid", seg)]) + [(f"off{s}", s) for s in a.starts]:
            t1 = time.time()
            m.reset_state(st)
            m.prefill(prompt[:h], st, seg=seg, mtp=True)
            pre = snap(m, st)
            m.mtp_row(st, h - 1, prompt[h], st["h_last"], seg=seg)
            t0, g = m.prefill(prompt, st, seg=seg, mtp=True)
            cur = snap(m, st)
            cur["g"] = cards(g)[0]
            r = {"t0": t0, "t0_cold": t0c, "s": round(time.time() - t1, 1)}
            for k in cold:
                if k.startswith(("k", "v", "ik", "mtp_")):  # cache rows: [0, h-1) (the first prefill), h-1, [h, P)
                    r[k] = {"lo": cmp(cur[k], cold[k], (0, h - 1)), "row_h-1": cmp(cur[k], cold[k], (h - 1, h)),
                            "hi": cmp(cur[k], cold[k], (h, P)), "lo_kept": cmp(cur[k], pre[k], (0, h - 1))}
                else:
                    r[k] = cmp(cur[k], cold[k])
            if name == "grid":
                ok = t0 == t0c and all(
                    (v["bitwise"] if "bitwise" in v else (v["lo"]["bitwise"] and v["hi"]["bitwise"]))
                    for k, v in r.items() if isinstance(v, dict) and not k.startswith("mtp_"))
            else:
                ok = t0 == t0c and all(v["lo_kept"]["bitwise"] and v["lo"]["bitwise"]
                                       for k, v in r.items() if isinstance(v, dict) and "lo" in v)
            r["ok"] = ok
            ok_all &= ok
            out["checks"][name] = r
            print(name, json.dumps(r), flush=True)
    finally:
        out["ok"] = ok_all
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)
    print("ALL OK" if ok_all else "FAIL", flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
