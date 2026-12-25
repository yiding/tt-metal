# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""NX1 zone build check, one device (simulator or card): the zoned builds of tt/fused/resid (NC95_RESID_ZONES) and
gdp_step (NC95_GDP_ZONES, B = 1 and the lanes form) give the same bytes as the zone-free builds, and every program's
zones pair up on every core of the program.

Run with the device profiler on (TT_METAL_DEVICE_PROFILER=1), else the zone macros compile to nothing:

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_DIR=<dir> \
        python models/demos/blackhole/nc95/tools/nx1_zone_check.py --out z.json

Cases: resid w1 / w2 (write + 1 / 2 reads, D 3072 on 32 cores), w2pr (y as row-major TP parts, N39), w1z (ZParts),
n1pr (the MoE latent norm: 2 row-major parts, D 768 on 24 cores), f1 (N49's one-stream fold, add=, keep); rows 3 and 12.
gdp: verify rows 3 at B = 1 and B = --lanes. head_sample is checked by i3_check --lanes 4 with NC95_SAMPLE_ZONES=1.
The zone rows of the device CSV are paired per core and RISC (tools/nx1_zones._instances): the simulator's coarse
timer can drop one of two markers on the same tick (XI1), so the pairing result is informational there, and the
host post-process may abort the process at ReadDeviceProfiler: the bitwise result is written first, --no-read skips
the read.
"""

import argparse
import collections
import csv
import json
import os
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[3, 12])
    ap.add_argument("--forms", nargs="*", default=["w1", "w2", "w2pr", "w1z", "n1pr", "f1"])
    ap.add_argument("--gdp-rows", type=int, nargs="*", default=[3])
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--skip", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-read", action="store_true",
                    help="skip ReadDeviceProfiler (ttsim: the host post-process aborts on same-tick marker order)")
    a = ap.parse_args()
    if os.environ.get("TT_METAL_DEVICE_PROFILER") != "1":
        ap.error("TT_METAL_DEVICE_PROFILER=1 is needed (else the zones compile to nothing)")
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tools import nx1_zones as NZ
    from models.demos.blackhole.nc95.tt.fused import gdp_step, resid

    g = torch.Generator().manual_seed(1225)
    DR = ttnn.DRAM_MEMORY_CONFIG
    res = {"args": vars(a), "load": os.getloadavg(), "resid": [], "gdp": []}
    ok = True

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

    def resid_case(form, rows):
        D = 768 if form == "n1pr" else 3072
        nw = [resid.replicate_rows(1 + 0.1 * torch.randn(D, generator=g), mesh),
              resid.replicate_rows(0.5 + 0.2 * torch.randn(D, generator=g), mesh)]
        fs = [[0.2, 0.5, 0.9], [0.6, 0.1, 0.33]]
        if form == "n1pr":
            parts = dev(torch.randn(2, 1, rows, D, generator=g), layout=ttnn.ROW_MAJOR_LAYOUT)
            return lambda: (None, [resid.norm(parts, nw[0])])
        if form == "f1":
            gp = dev(torch.randn(2, 1, rows, D, generator=g), layout=ttnn.ROW_MAJOR_LAYOUT)
            x = dev_rows(torch.randn(1, 1, rows, D, generator=g))
            return lambda: resid.run(gp, add=x, keep=True, reads=[((1.0,), nw[0])])
        S = dev_rows(torch.randn(1, 3, rows, D, generator=g) * torch.tensor([1.0, 3.0, 0.3]).view(1, 3, 1, 1))
        nr = 2 if form.startswith("w2") else 1
        reads = [(fs[r], nw[r]) for r in range(nr)]
        if form == "w2pr":
            y = dev(torch.randn(2, 1, rows, D, generator=g) * 2, layout=ttnn.ROW_MAJOR_LAYOUT)
        elif form == "w1z":
            y = resid.ZParts(dev(torch.randn(2, 1, rows, D, generator=g) * 2, layout=ttnn.ROW_MAJOR_LAYOUT),
                             dev_rows(torch.randn(1, 1, rows, D, generator=g)), 0.5)
        else:
            y = dev_rows(torch.randn(1, 1, rows, D, generator=g) * 2)
        return lambda: resid.run(S, y=y, ret=[0.9, 1.1, 0.7], wr=[0.3, 0.5, 1.2], reads=reads)

    def outs_of(r):
        Sn, outs = r
        ts = ([Sn] if Sn is not None else []) + [o[0] if isinstance(o, tuple) else o for o in outs]
        return [raw(t) for t in ts]

    try:
        for form in a.forms if "resid" not in a.skip else []:
            for rows in a.rows:
                t0 = time.time()
                f = resid_case(form, rows)
                resid.ZONES = False
                off = outs_of(f())
                resid.ZONES = True
                on = outs_of(f())
                resid.ZONES = False
                r = {"form": form, "rows": rows, "outputs": len(off),
                     "ok": len(off) == len(on) and all(torch.equal(x, y) for x, y in zip(off, on)),
                     "s": round(time.time() - t0, 1)}
                ok &= r["ok"]
                res["resid"].append(r)
                print("resid", r, flush=True)

        B, H, dk, dv, nh = a.lanes, a.heads, 128, 64, 3
        C = H * (dk + nh * dk + nh * dv)
        rnd = lambda *s, scale=1.0: torch.randn(*s, generator=g) * scale  # noqa: E731
        taps = [dev(rnd(1, 1, 1, C, scale=0.4), ttnn.bfloat16) for _ in range(4)]
        gc = torch.zeros(1, 1, 32, 64)
        gc[0, 0, :, :H] = rnd(H, scale=0.5).bfloat16().float()
        gc[0, 0, :, 32 : 32 + H] = -torch.exp(rnd(H, scale=0.5))
        gc_d = dev(gc)
        onw_d = dev((1 + rnd(H * dv, scale=0.1)).bfloat16().float().reshape(1, 1, 1, H * dv))
        for lanes in ([1, B] if "gdp" not in a.skip else []):
            for R_ in a.gdp_rows:
                t0 = time.time()
                S_h = [rnd(1, H, dk, dv, scale=0.05) for _ in range(lanes)]
                win_h = [rnd(1, 1, 3, C).bfloat16() for _ in range(lanes)]
                P_h = rnd(1, 1, lanes * R_, C + H * dv).bfloat16()
                db_h = torch.zeros(1, 1, lanes * R_, 64)
                db_h[..., : H + nh * H] = rnd(1, 1, lanes * R_, H + nh * H)
                db_h = db_h.bfloat16()

                def arm(zones):
                    os.environ["NC95_GDP_ZONES"] = "1" if zones else "0"
                    Ss = [dev(s) for s in S_h]
                    ws = [dev(w, ttnn.bfloat16) for w in win_h]
                    sn = [dev(torch.zeros(R_, H, dk, dv)) for _ in range(lanes)]
                    hi = [dev(torch.zeros(1, 1, R_ + 3, C), ttnn.bfloat16) for _ in range(lanes)]
                    one = lanes == 1
                    o = gdp_step.run(dev(P_h, ttnn.bfloat16), dev(db_h, ttnn.bfloat16), ws[0] if one else ws, taps, gc_d,
                                     onw_d, Ss[0] if one else Ss, heads=H, rows=R_, snap=sn[0] if one else sn,
                                     hist=hi[0] if one else hi)
                    return [raw(o)] + [raw(x) for x in Ss + ws + sn + hi]

                off, on = arm(False), arm(True)
                os.environ.pop("NC95_GDP_ZONES", None)
                r = {"lanes": lanes, "rows": R_, "tensors": len(off),
                     "ok": all(torch.equal(x, y) for x, y in zip(off, on)), "s": round(time.time() - t0, 1)}
                ok &= r["ok"]
                res["gdp"].append(r)
                print("gdp", r, flush=True)

        # The bitwise result is written before the profiler read: on ttsim the host post-process can abort the
        # process (C++ abort, not catchable) with "Start and end marker IDs do not match" when the coarse timer
        # gives two markers the same tick and the sort puts a later zone's end between them (z1, 12-25).
        res["ok"] = ok
        json.dump(res, open(a.out, "w"), indent=1)
        if a.no_read:
            return 0 if ok else 1
        ttnn.ReadDeviceProfiler(mesh)
        d = os.environ.get("TT_METAL_PROFILER_DIR")
        p = os.path.join(d, ".logs", "profile_log_device.csv") if d else None
        if p and os.path.exists(p):
            by = collections.defaultdict(list)
            with open(p) as f:
                for row in csv.reader(f):
                    if len(row) >= 13 and row[10].startswith(("rs-", "g-")):
                        by[(row[0], row[1], row[2], row[3])].append((int(row[5]), row[10], row[11], int(row[7])))
            per, unpaired = collections.Counter(), 0
            for k, rows in by.items():
                insts, bad = NZ._instances(rows)
                unpaired += bad
                for i in insts:
                    per[(i["fam"], k[3])] += 1
            res["zones"] = {"core_programs": {f"{f}/{r}": n for (f, r), n in sorted(per.items())}, "unpaired": unpaired}
            print("zones", res["zones"], flush=True)
    finally:
        R.close_mesh(mesh)
    res["ok"] = ok
    json.dump(res, open(a.out, "w"), indent=1)
    print("nx1 zone check", "ok" if ok else "FAIL", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
