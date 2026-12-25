# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Resid bundle check, one device (simulator or card): every decode / verify form of tt/fused/resid with the bundle
switches (T1 the 1.0 tile after the inputs' push, T2 the stateful row-part reads, C3 the root gather + broadcast) each
alone and all together gives the same bytes as all off, at the given row counts; then a repeat loop of back-to-back
calls (no readback in between) alternating a 32-core 2-read form and the 24-core latent form with every switch on,
every call's outputs compared at the end (a lost flag hangs or gives wrong bytes).

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/rb1_check.py --out r.json

Forms: w1 (write + 1 read, TILE y), w1pr (y as row-major TP parts, N39: the common verify form), w2 / w2pr (2 reads),
w1z (ZParts, N18), r1 / r2 (reads only, 3 streams: the first norm, the MTP 2-read form), n1pr (the MoE latent norm:
D 768 on 24 cores, row-major parts), f1 / f2 (N49's one-stream fold, add=, keep; 1 / 2 reads).
"""

import argparse
import json
import os
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R

ARMS = {"T1": ("T1",), "T2": ("T2",), "C3": ("C3",), "all": ("T1", "T2", "C3")}
FORMS = ["w1", "w1pr", "w2", "w2pr", "w1z", "r1", "r2", "n1pr", "f1", "f2"]


def forms(mesh, g):
    """The resid forms on mesh: (dev, raw, case, outs); case(form, rows) -> a call returning (S', outputs)."""
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import resid

    DR = ttnn.DRAM_MEMORY_CONFIG

    def dev(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout, device=mesh, memory_config=DR)

    def dev_rows(x):
        a_, b_, rows, w = x.shape
        full = torch.randn(a_, b_, 32, w, generator=g) * 50.0
        full[:, :, :rows] = x
        t = dev(full)
        return ttnn.reshape(t, ttnn.Shape([a_, b_, rows, w]), ttnn.Shape([a_, b_, 32, w]))

    def raw(t):
        x = ttnn.get_device_tensors(t)[0].cpu().to_torch_with_padded_shape()
        return x.view(torch.int32) if x.dtype == torch.float32 else x.view(torch.int16)

    def case(form, rows):
        D = 768 if form == "n1pr" else 3072
        nw = [resid.replicate_rows(1 + 0.1 * torch.randn(D, generator=g), mesh),
              resid.replicate_rows(0.5 + 0.2 * torch.randn(D, generator=g), mesh)]
        if form == "n1pr":
            parts = dev(torch.randn(2, 1, rows, D, generator=g), layout=ttnn.ROW_MAJOR_LAYOUT)
            return lambda: (None, [resid.norm(parts, nw[0])])
        if form in ("f1", "f2"):
            gp = dev(torch.randn(2, 1, rows, D, generator=g), layout=ttnn.ROW_MAJOR_LAYOUT)
            x = dev_rows(torch.randn(1, 1, rows, D, generator=g))
            reads = [((1.0,), nw[0])] + ([((0.7,), nw[1])] if form == "f2" else [])
            return lambda: resid.run(gp, add=x, keep=True, reads=reads)
        fs = [[0.2, 0.5, 0.9], [0.6, 0.1, 0.33]]
        S = dev_rows(torch.randn(1, 3, rows, D, generator=g) * torch.tensor([1.0, 3.0, 0.3]).view(1, 3, 1, 1))
        nr = 2 if form in ("w2", "w2pr", "r2") else 1
        reads = [(fs[r], nw[r]) for r in range(nr)]
        if form in ("r1", "r2"):
            return lambda: resid.run(S, reads=reads)
        if form in ("w1pr", "w2pr"):
            y = dev(torch.randn(2, 1, rows, D, generator=g) * 2, layout=ttnn.ROW_MAJOR_LAYOUT)
        elif form == "w1z":
            y = resid.ZParts(dev(torch.randn(2, 1, rows, D, generator=g) * 2, layout=ttnn.ROW_MAJOR_LAYOUT),
                             dev_rows(torch.randn(1, 1, rows, D, generator=g)), 0.5)
        else:
            y = dev_rows(torch.randn(1, 1, rows, D, generator=g) * 2)
        return lambda: resid.run(S, y=y, ret=[0.9, 1.1, 0.7], wr=[0.3, 0.5, 1.2], reads=reads)

    def outs(r):
        Sn, os_ = r
        return ([Sn] if Sn is not None else []) + [o[0] if isinstance(o, tuple) else o for o in os_]

    return dev, raw, case, outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6, 9, 12])
    ap.add_argument("--forms", nargs="*", default=FORMS)
    ap.add_argument("--arms", nargs="*", default=list(ARMS))
    ap.add_argument("--repeat", type=int, default=200, help="back-to-back calls of the repeat loop (0: skip)")
    ap.add_argument("--repeat-rows", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bad = [f for f in a.forms if f not in FORMS] + [x for x in a.arms if x not in ARMS]
    if bad:
        ap.error(f"unknown {bad}")
    mesh = R.open_mesh(1)
    from models.demos.blackhole.nc95.tt.fused import resid

    g = torch.Generator().manual_seed(1226)
    res = {"args": vars(a), "load": os.getloadavg(), "cases": [], "repeat": None}
    ok = True

    dev, raw, case, outs = forms(mesh, g)

    def setsw(names):
        resid.T1, resid.T2, resid.C3 = ("T1" in names), ("T2" in names), ("C3" in names)

    try:
        for form in a.forms:
            for rows in a.rows:
                t0 = time.time()
                f = case(form, rows)
                setsw(())
                ref = [raw(t) for t in outs(f())]
                arms = {}
                for arm in a.arms:
                    setsw(ARMS[arm])
                    got = [raw(t) for t in outs(f())]
                    arms[arm] = len(got) == len(ref) and all(torch.equal(x, y) for x, y in zip(ref, got))
                setsw(())
                r = {"form": form, "rows": rows, "outputs": len(ref), "arms": arms, "ok": all(arms.values()),
                     "s": round(time.time() - t0, 1)}
                ok &= r["ok"]
                res["cases"].append(r)
                print("CASE", json.dumps(r), flush=True)
        if a.repeat:
            t0 = time.time()
            fa, fb = case("w2pr", a.repeat_rows), case("n1pr", a.repeat_rows)
            setsw(())
            ra, rb = [raw(t) for t in outs(fa())], [raw(t) for t in outs(fb())]
            setsw(ARMS["all"])
            kept = [outs((fa if i % 2 == 0 else fb)()) for i in range(a.repeat)]  # no readback in between
            bad = [i for i, ts in enumerate(kept)
                   if not all(torch.equal(x, raw(t)) for x, t in zip(ra if i % 2 == 0 else rb, ts))]
            setsw(())
            res["repeat"] = {"calls": a.repeat, "rows": a.repeat_rows, "bad": bad[:20], "n_bad": len(bad),
                             "s": round(time.time() - t0, 1)}
            ok &= not bad
            print("REPEAT", json.dumps(res["repeat"]), flush=True)
    finally:
        R.close_mesh(mesh)
    res["ok"] = ok
    res["load_end"] = os.getloadavg()
    json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "ALL OK" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
