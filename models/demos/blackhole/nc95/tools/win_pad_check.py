# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Window / history tile padding check (simulator or card, one device): the GDP state's conv window (bf16 [1, 1, 3, C])
and verify history ([1, 1, R + 3, C]) carry tile padding rows (>= 3, >= R + 3) that no program zeroes: gdp_step's
writer sends its scratch tile's rows >= 3 (L1 left by earlier programs) to the window. This plants non-finite bf16
(+-inf, NaN, 0xFFFF) and the largest finite magnitudes in those rows and runs the consumers against the same state with
zero padding:
  prefill  gdp_prefill.run (pre2: the window enters a 0/1 slot matmul over all 32 rows at row tile 0), front 0
           (prompt after a reset state) and front > 0 (a continuation off the tile grid, N34);
  step     gdp_step verify, then a folded verify per accepted row a (the fold redirect reads history rows); with
           --dirty, l1_fill leaves NaN / +inf in every core's CB region first (the scratch tile's leftovers), and the
           window padding the step writes is recorded. --no-pad-zero: the 916bb15e writer (WIN_PAD_ZERO off).
Pass: every output and every live row of the state, window, snapshots and history is bitwise equal to the clean run;
with gdp_step.WIN_PAD_ZERO (default) the window padding a step writes is all zero.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/win_pad_check.py --out x.json
"""

import argparse
import json
import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R

# bf16 bit patterns planted in padding rows: +inf, -inf, qNaN, all ones (NaN), sNaN, +max, -max finite
PLANT = [0x7F80, 0xFF80, 0x7FC0, 0xFFFF, 0x7F81, 0x7F7F, 0xFF7F]


def plant_rows(x: torch.Tensor, live: int) -> torch.Tensor:
    """x (bf16 [..., live, C]) -> bf16 [..., 32, C]: rows < live = x, rows >= live cycle through PLANT"""
    *lead, _, C = x.shape
    full = torch.zeros(*lead, 32, C, dtype=torch.int16)
    n = (32 - live) * C
    pat = torch.tensor([p - 65536 if p >= 32768 else p for p in PLANT], dtype=torch.int16)
    full[..., live:, :] = pat[torch.arange(n) % len(pat)].reshape(32 - live, C)
    full[..., :live, :] = x.contiguous().view(torch.int16)
    return full.view(torch.bfloat16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=["prefill", "step"])
    ap.add_argument("--prefill-heads", type=int, default=2)
    ap.add_argument("--fronts", type=int, nargs="*", default=[0, 5, 31])
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--step-heads", type=int, default=12)
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--dirty", type=int, default=1, help="before each step: l1_fill (NaN / +inf in every core's CB region)")
    ap.add_argument("--dirty-kb", type=int, default=1024)
    ap.add_argument("--no-pad-zero", action="store_true", help="gdp_step.WIN_PAD_ZERO = False (the form before the fix)")
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import gdp_prefill, gdp_step, l1_fill

    if a.no_pad_zero:
        gdp_step.WIN_PAD_ZERO = False
    g = torch.Generator().manual_seed(a.seed)
    rnd = lambda *s, scale=1.0: torch.randn(*s, generator=g) * scale  # noqa: E731
    dk, dv, nh = 128, 64, 3

    def dev(x, dtype, layout=None):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout or ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def dev_padded(x, live, planted):
        """bf16 [1, 1, live, C] on device, its tile padding rows planted (or zero)"""
        if not planted:
            return dev(x, ttnn.bfloat16)
        t = dev(plant_rows(x, live), ttnn.bfloat16)
        C = int(x.shape[-1])
        t = ttnn.reshape(t, ttnn.Shape([1, 1, live, C]), ttnn.Shape([1, 1, 32, C]))
        return t

    def raw(t):
        x = ttnn.get_device_tensors(t)[0].cpu().to_torch_with_padded_shape()
        return x.view(torch.int32) if x.dtype == torch.float32 else x.view(torch.int16)

    def consts(H):
        C = H * (dk + nh * dk + nh * dv)
        taps_h = rnd(4, C, scale=0.4).bfloat16()
        gc = torch.zeros(1, 1, 32, 64)
        gc[0, 0, :, :H] = rnd(H, scale=0.5).bfloat16().float()
        gc[0, 0, :, 32 : 32 + H] = -torch.exp(rnd(H, scale=0.5))
        onw = (1 + rnd(H * dv, scale=0.1)).bfloat16().float()
        return (C, [dev(taps_h[j].reshape(1, 1, 1, C), ttnn.bfloat16) for j in range(4)], dev(gc, ttnn.float32),
                dev(onw.reshape(1, 1, 1, H * dv), ttnn.float32))

    res, ok_all = {"plant": [hex(p) for p in PLANT], "cases": []}, True

    def report(r):
        nonlocal ok_all
        ok_all &= r["ok"]
        res["cases"].append(r)
        print("CASE", json.dumps(r), flush=True)

    try:
        if "prefill" in a.parts:
            H = a.prefill_heads
            C, taps, gc_d, onw_d = consts(H)
            T = a.tokens
            for front in a.fronts:
                S_h = rnd(1, H, dk, dv, scale=0.05)
                win_h = rnd(1, 1, 3, C).bfloat16()
                P_h = rnd(1, 1, T, C + H * dv).bfloat16()
                db_h = torch.zeros(1, 1, T, 64)
                db_h[..., : H + nh * H] = rnd(T, H + nh * H)
                db_h = db_h.bfloat16()
                got = {}
                for planted in (False, True):
                    S = dev(S_h, ttnn.float32)
                    win = dev_padded(win_h, 3, planted)
                    pre_pad = raw(win)[..., 3:, :]
                    out = gdp_prefill.run(dev(P_h, ttnn.bfloat16), dev(db_h, ttnn.bfloat16), win, taps, gc_d, onw_d, S,
                                          heads=H, span=T, real=T if front else None, front=front)
                    ttnn.synchronize_device(mesh)
                    got[planted] = {"out": raw(out)[..., :T, :], "S": raw(S), "win": raw(win)[..., :3, :],
                                    "win_pad_after": raw(win)[..., 3:, :], "planted_before": pre_pad}
                c, p = got[False], got[True]
                r = {"part": "prefill", "front": front, "tokens": T, "heads": H,
                     "planted_nonfinite_rows": int((~torch.isfinite(p["planted_before"].view(torch.bfloat16).float()))
                                                   .any(-1).sum()),
                     **{f"{k}_bitwise": bool(torch.equal(c[k], p[k])) for k in ("out", "S", "win")},
                     "out_finite": bool(torch.isfinite(p["out"].view(torch.bfloat16).float()).all()),
                     "win_pad_after_finite": bool(torch.isfinite(p["win_pad_after"].view(torch.bfloat16).float()).all())}
                r["ok"] = r["out_bitwise"] and r["S_bitwise"] and r["win_bitwise"] and r["planted_nonfinite_rows"] > 0
                report(r)
        if "step" in a.parts:
            H, rows = a.step_heads, a.rows
            C, taps, gc_d, onw_d = consts(H)
            S0 = rnd(1, H, dk, dv, scale=0.05)
            W0 = rnd(1, 1, 3, C).bfloat16()
            P1 = rnd(1, 1, rows, C + H * dv).bfloat16()
            P2 = rnd(1, 1, rows, C + H * dv).bfloat16()
            db = torch.zeros(1, 1, rows, 64)
            db[..., : H + nh * H] = rnd(rows, H + nh * H)
            db = db.bfloat16()
            for acc in range(rows):
                got = {}
                for planted in (False, True):
                    if a.dirty:  # every core's CB region: NaN | +inf leftovers for the step's scratch tiles
                        l1_fill.fill(mesh, a.dirty_kb << 10)
                        ttnn.synchronize_device(mesh)
                    st = {"S": dev(S0, ttnn.float32), "win": dev_padded(W0, 3, planted),
                          "snap": dev(torch.zeros(rows, H, dk, dv), ttnn.float32),
                          "hist": dev_padded(torch.zeros(1, 1, rows + 3, C).bfloat16(), rows + 3, planted)}
                    ab = torch.full((1, 1, 1, 32), rows - 1, dtype=torch.int32)
                    ab[0, 0, 0, 0] = acc
                    abuf = dev(ab, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                    o1 = gdp_step.run(dev(P1, ttnn.bfloat16), dev(db, ttnn.bfloat16), st["win"], taps, gc_d,
                                      onw_d, st["S"], heads=H, rows=rows, snap=st["snap"], hist=st["hist"])
                    o1r = raw(o1)[..., :rows, :]
                    ttnn.synchronize_device(mesh)
                    pad1 = raw(st["win"])[..., 3:, :]  # the window padding the step wrote
                    # the window / history written by the step carry scratch rows: rebuild both from their
                    # live rows, planted again (or zero), so the folded verify reads known padding
                    wl = raw(st["win"])[..., :3, :].view(torch.bfloat16)
                    hl = raw(st["hist"])[..., : rows + 3, :].view(torch.bfloat16)
                    st["win"] = dev_padded(wl, 3, planted)
                    st["hist"] = dev_padded(hl, rows + 3, planted)
                    o2 = gdp_step.run(dev(P2, ttnn.bfloat16), dev(db, ttnn.bfloat16), st["win"], taps, gc_d,
                                      onw_d, st["S"], heads=H, rows=rows, snap=st["snap"], hist=st["hist"],
                                      fold=(abuf, [0]))
                    ttnn.synchronize_device(mesh)
                    got[planted] = {"out1": o1r, "out2": raw(o2)[..., :rows, :], "S": raw(st["S"]),
                                    "snap": raw(st["snap"]), "win": raw(st["win"])[..., :3, :],
                                    "hist": raw(st["hist"])[..., : rows + 3, :], "pad1": pad1}
                c, p = got[False], got[True]
                r = {"part": "step", "acc": acc, "rows": rows, "heads": H,
                     "win_pad_zero": gdp_step.WIN_PAD_ZERO,
                     **{f"{k}_bitwise": bool(torch.equal(c[k], p[k])) for k in c if k != "pad1"},
                     "step_win_pad_all_zero": bool((p["pad1"] == 0).all()) and bool((c["pad1"] == 0).all()),
                     "step_win_pad_nonfinite": int((~torch.isfinite(p["pad1"].view(torch.bfloat16).float())).sum())}
                r["ok"] = all(v for k, v in r.items() if k.endswith("_bitwise")) and (
                    r["step_win_pad_all_zero"] or not gdp_step.WIN_PAD_ZERO)
                report(r)
    finally:
        R.close_mesh(mesh)
    res["ok"] = ok_all
    print("ALL OK" if ok_all else "FAIL", sum(c["ok"] for c in res["cases"]), "/", len(res["cases"]), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
