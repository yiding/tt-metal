# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N41 check: tt/fused/resid and tt/fused/ln with the live-rows SFPU (NC95_RESID_LIVE_ROWS, kernels/live_rows.h)
against the same programs with whole-tile SFPU ops (the int kernels), one device (simulator or card).

Per form and row count, inputs carry tile padding rows (finite junk, or non-finite: nan / inf / 3e38):
  live     rows < R of S' and of every read: bitwise equal (int view) live vs whole
  group    rows R..4*ceil(R/4)-1 (computed by the row-limited op too): equal live vs whole where the inputs are finite
  spad     live: S' rows >= 4*ceil(R/4) are S's rows (exact bytes): the padding passes through the write
  opad     live: a read's rows >= 4*ceil(R/4) are the first mixed term's rows rounded to bf16 by the packer
           (compared with the same call's own bytes across runs, and finite when the inputs' padding is finite)
  RM forms (suffix r, N39 AR rows): y parts / S parts as row-major fp32 [2, 1, rows, D] (the reader zero-fills their
           tile padding rows); the tile inputs (S streams, z) still carry poisoned padding
  repeat   the live call twice with another program (whole tiles, other data, non-finite padding) in between:
           every byte of every output tile (padding included) equal, i.e. no dependence on DST / L1 history

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n41_live_rows_check.py --out f.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as R

D = 3072
JUNK = torch.tensor([float("nan"), float("inf"), float("-inf"), 3.0e38, -3.0e38])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 2, 3, 4, 5, 6, 8, 13, 16])
    ap.add_argument("--forms", nargs="*", default=["w2", "w1", "r2", "w2p", "w2z", "n1", "n1p", "ln", "lnf"],
                    help="w2/w1: write + 2/1 reads, r2: 2 reads, suffix p: y as 2 gathered parts, z: ZParts; "
                         "n1: resid.norm (one stream), n1p: norm of 2 gathered parts; ln: fused LayerNorm bf16 x, lnf fp32 x; "
                         "w2pr / w2zr / n1pr: the p / z / n1p forms with the parts row-major (N39 AR rows)")
    ap.add_argument("--pads", nargs="*", default=["finite", "nonfinite"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import ln, resid

    g = torch.Generator().manual_seed(41)
    res = []

    def dev_rows(x, pad, dtype=ttnn.float32):
        """x [a, b, rows, w] -> device [a, b, rows, w] whose tile padding rows hold `pad` junk"""
        a_, b_, rows, w = x.shape
        full = torch.empty(a_, b_, 32, w)
        if pad == "finite":
            full.normal_(generator=g)
            full *= 50.0
        else:
            full[:] = JUNK[torch.arange(a_ * b_ * 32 * w) % len(JUNK)].reshape(a_, b_, 32, w)
        full[:, :, :rows] = x
        t = ttnn.from_torch(full.to(torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32), dtype=dtype,
                            layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        return ttnn.reshape(t, ttnn.Shape([a_, b_, rows, w]), ttnn.Shape([a_, b_, 32, w]))

    def dev_rm(x):
        """x [a, b, rows, w] fp32 -> device row-major (N39 AR rows parts: no tile padding)"""
        return ttnn.from_torch(x.float(), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def padded(t):
        """every byte of the tile rows as an int tensor [.., 32, w]"""
        x = ttnn.get_device_tensors(t)[0].cpu().to_torch_with_padded_shape()
        return x.view(torch.int32) if x.dtype == torch.float32 else x.view(torch.int16)

    def call(form, ins, live):
        resid.LIVE_ROWS = live
        try:
            if form.startswith("ln"):
                x, w_r, b_r = ins
                return None, [ln.run(x, w_r, b_r, 1e-6)]
            if form.startswith("n1"):
                S, nw = ins
                return None, [resid.norm(S, nw)]
            S, y, reads = ins
            if y is None:
                return resid.run(S, reads=reads)
            return resid.run(S, y=y, ret=[0.9, 1.1, 0.7], wr=[0.3, 0.5, 1.2], reads=reads)
        finally:
            resid.LIVE_ROWS = True

    def inputs(form, rows, pad):
        nw = [resid.replicate_rows(1 + 0.1 * torch.randn(D, generator=g), mesh),
              resid.replicate_rows(0.5 + 0.2 * torch.randn(D, generator=g), mesh)]
        if form.startswith("ln"):
            dt = ttnn.float32 if form == "lnf" else ttnn.bfloat16
            x = dev_rows(torch.randn(1, 1, rows, D, generator=g) * 2 + 0.3, pad, dt)
            return (x, nw[0], nw[1]), x, 1
        if form.startswith("n1"):
            parts = 2 if form.endswith(("p", "pr")) else 1
            x = torch.randn(parts, 1, rows, D, generator=g) * 1.5
            S = dev_rm(x) if form.endswith("r") else dev_rows(x, pad)
            return (S, nw[0]), S, 1
        S = dev_rows(torch.randn(1, 3, rows, D, generator=g) * torch.tensor([1.0, 3.0, 0.3]).view(1, 3, 1, 1), pad)
        write = form.startswith("w")
        nr = int(form[1])
        fs = [[0.2, 0.5, 0.9], [0.6, 0.1, 0.33]]
        reads = [(fs[r], nw[r]) for r in range(nr)]
        y = None
        rm = form.endswith("r")
        parts = (lambda x: dev_rm(x)) if rm else (lambda x: dev_rows(x, pad))
        if write:
            if form.endswith(("p", "pr")):
                y = parts(torch.randn(2, 1, rows, D, generator=g) * 2)
            elif form.endswith(("z", "zr")):
                y = resid.ZParts(parts(torch.randn(2, 1, rows, D, generator=g) * 2),
                                 dev_rows(torch.randn(1, 1, rows, D, generator=g), pad), 0.5)
            else:
                y = dev_rows(torch.randn(1, 1, rows, D, generator=g) * 2, pad)
        return (S, y, reads), S, nr

    try:
        for form in a.forms:
            for rows in a.rows:
                for pad in a.pads:
                    ins, S, nr = inputs(form, rows, pad)
                    G4 = 4 * ((rows + 3) // 4)
                    Sw, ow = call(form, ins, False)
                    Sl, ol = call(form, ins, True)
                    # another program in between (whole tiles, fresh non-finite padding), then the live call again
                    ins2, _, _ = inputs(form, rows, "nonfinite")
                    call(form, ins2, False)
                    Sl2, ol2 = call(form, ins, True)
                    r_ = {"form": form, "rows": rows, "pad": pad}
                    pairs = ([("S", Sw, Sl, Sl2)] if Sw is not None else []) + [(f"r{i}", ow[i], ol[i], ol2[i]) for i in range(len(ow))]
                    ok = True
                    for nm, tw, tl, tl2 in pairs:
                        pw, pl, pl2 = padded(tw), padded(tl), padded(tl2)
                        live = bool(torch.equal(pw[..., :rows, :], pl[..., :rows, :]))
                        grp = bool(torch.equal(pw[..., rows:G4, :], pl[..., rows:G4, :])) if pad == "finite" else None
                        rep = bool(torch.equal(pl, pl2))
                        r_[f"{nm}_live"], r_[f"{nm}_repeat"] = live, rep
                        # the define is live: rows >= 4*ceil(R/4) differ between the arms (the live arm left them)
                        r_[f"{nm}_pad_differs"] = not bool(torch.equal(pw[..., G4:, :], pl[..., G4:, :]))
                        if grp is not None:
                            r_[f"{nm}_group"] = grp
                        ok &= live and rep and grp is not False
                        if pad == "finite":
                            fin = bool(torch.isfinite(ttnn.get_device_tensors(tl)[0].cpu().to_torch_with_padded_shape().float()).all())
                            r_[f"{nm}_pad_finite"] = fin
                            ok &= fin
                    if Sw is not None:
                        sp = bool(torch.equal(padded(Sl)[..., G4:, :], padded(S)[..., G4:, :]))
                        r_["spad"] = sp
                        # the define is live: the whole-tile write changes the padding rows (S ret + y w), the live one not
                        r_["spad_whole_differs"] = not bool(torch.equal(padded(Sw)[..., G4:, :], padded(S)[..., G4:, :]))
                        ok &= sp
                    r_["ok"] = bool(ok)
                    print(json.dumps(r_), flush=True)
                    res.append(r_)
    finally:
        R.close_mesh(mesh)
    summ = {"cases": len(res), "ok": sum(r["ok"] for r in res)}
    print(json.dumps(summ), flush=True)
    json.dump({"summary": summ, "cases": res}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
