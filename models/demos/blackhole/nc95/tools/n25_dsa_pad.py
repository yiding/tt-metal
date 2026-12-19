# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N25: non-finite padding into the DSA layers (--pad-garbage style). Every DSA call of the measured forward gets its
input's tile padding rows set to NaN (ttnn.fill_implicit_tile_padding) in the injected run; the clean run is the same
forward without. Per DSA call and stage (project q/k/v/qi/ki/wts, the attention output, the layer output) the real
rows (chip 0) are compared: any difference = a padding leak; the first differing stage names the consumer.
Cases: prefill tails (prefix:tail rows at a tile-aligned start) and eager decode steps of 1 and 3 rows (DevPos path).

    .../hwguard.sh 1200 python models/demos/blackhole/nc95/tools/n25_dsa_pad.py --out x.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--id", default="merge_code")
    ap.add_argument("--prefill", nargs="*", default=["32:12", "32:9", "64:16", "32:25", "64:1"], help="prefix:tail")
    ap.add_argument("--decode-rows", type=int, nargs="*", default=[1, 3])
    ap.add_argument("--decode-at", type=int, default=40)
    ap.add_argument("--max-ctx", type=int, default=4096)
    a = ap.parse_args()
    corpus = {c["id"]: c for c in json.load(open(CORPUS))}
    toks = corpus[a.id]["tokens"]
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import decode as D
    from models.demos.blackhole.nc95.tt import dsa as DS
    from models.demos.blackhole.nc95.tt.model import NC95Device

    ctl = {"inject": False, "on": False, "call": 0, "rec": {}}

    def real(t, n):
        x = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()
        return x.reshape(-1, x.shape[-1])[:n].clone()

    def stash(name, t, n):
        if ctl["on"]:
            ctl["rec"][(ctl["call"], name)] = real(t, n)

    o_call, o_proj = DS.DSALayer.__call__, DS.DSALayer.project
    o_att = {nm: getattr(DS.DSALayer, nm) for nm in ("attend", "attend_selected", "prefill_select")}

    def call(self, x, *args, **kw):
        n = int(tuple(x.shape)[-2])
        if ctl["on"]:
            ctl["n"] = n
            if ctl["inject"]:
                ttnn.fill_implicit_tile_padding(x, float("nan"))
        out = o_call(self, x, *args, **kw)
        if ctl["on"]:
            o = out if not isinstance(out, (tuple, list)) else out[0]
            stash("out", o if int(tuple(o.shape)[0]) == 1 else ttnn.slice(o, [0, 0, 0, 0], [1] + list(tuple(o.shape)[1:])), n)
            ctl["call"] += 1
        return out

    def proj(self, x):
        outs = o_proj(self, x)
        for nm, t in zip(("q", "k", "v", "qi", "ki", "wts"), outs):
            stash(nm, t, ctl.get("n", 1))
        return outs

    def wrap(nm):
        def f(self, *args, **kw):
            o = o_att[nm](self, *args, **kw)
            stash(nm, o, ctl.get("n", 1))
            return o
        return f

    DS.DSALayer.__call__, DS.DSALayer.project = call, proj
    for nm in o_att:
        setattr(DS.DSALayer, nm, wrap(nm))
    res = {"cases": {}}
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, load_mtp=False)

        def compare(name, run):
            recs = {}
            for inj in (False, True):
                st = m.new_state(mtp=False)
                ctl.update(inject=False, on=False, call=0, rec={})
                run(st, inj)
                recs[inj] = dict(ctl["rec"])
                ctl["on"] = False
                m.masks.clear()
                del st
            rows = []
            for k in recs[False]:
                x, y = recs[True].get(k), recs[False][k]
                d = float("inf") if x is None else float((x - y).abs().nan_to_num(1e30).max())
                rows.append([k[0], k[1], d, int((~torch.isfinite(x)).sum()) if x is not None else -1])
            bad = [r for r in rows if r[2] != 0]
            res["cases"][name] = {"stages": rows, "leak": bool(bad), "first": bad[0] if bad else None}
            print(name, "LEAK" if bad else "clean", bad[:4], flush=True)

        for spec in a.prefill:
            pre, r = (int(v) for v in spec.split(":"))

            def run(st, inj, pre=pre, r=r):
                if pre:
                    ttnn.deallocate(m.forward(toks[:pre], st))
                ctl.update(on=True, inject=inj)
                ttnn.deallocate(m.forward(toks[pre:pre + r], st))
            compare(f"prefill {pre}+{r}", run)
        for rows_ in a.decode_rows:
            def run(st, inj, rows_=rows_):
                ttnn.deallocate(m.forward(toks[:a.decode_at], st))
                dec = D.Decoder(m, st, rows=rows_, use_trace=False)
                ctl.update(on=True, inject=inj)
                dec.step(toks[a.decode_at:a.decode_at + rows_], a.decode_at)
                ctl["on"] = False
                m.decoders.remove(dec)
            compare(f"decode rows {rows_}", run)
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
