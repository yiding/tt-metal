# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N25: which layer kind lets input tile padding reach real rows. One injection point per run: the first call of the
target class (GDPLayer / DSALayer mixer, MoELayer / DenseFFN ffn) gets NaN in the padding rows of its inputs; that
call's own output real rows (chip 0; gathered parts: part 0) are compared with a clean run. Cases: prefill tails
(prefix:tail) and eager decode steps.

    .../hwguard.sh 1500 python models/demos/blackhole/nc95/tools/n25_pad_probe.py --out x.json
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
    ap.add_argument("--prefill", nargs="*", default=["32:12", "64:16", "32:25", "32:9"])
    ap.add_argument("--decode-rows", type=int, nargs="*", default=[1, 3])
    ap.add_argument("--decode-at", type=int, default=40)
    ap.add_argument("--targets", nargs="*", default=["GDPLayer", "DSALayer", "MoELayer", "DenseFFN"])
    ap.add_argument("--nth", type=int, nargs="*", default=[0, 1], help="which call of the target class")
    ap.add_argument("--max-ctx", type=int, default=4096)
    a = ap.parse_args()
    toks = {c["id"]: c for c in json.load(open(CORPUS))}[a.id]["tokens"]
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import decode as D
    from models.demos.blackhole.nc95.tt import dsa as DS
    from models.demos.blackhole.nc95.tt import gdp as GD
    from models.demos.blackhole.nc95.tt import moe as M
    from models.demos.blackhole.nc95.tt.model import NC95Device

    classes = {"GDPLayer": GD.GDPLayer, "DSALayer": DS.DSALayer, "MoELayer": M.MoELayer, "DenseFFN": M.DenseFFN}
    ctl = {"on": False, "target": None, "nth": 0, "count": {}, "got": None}

    def real(t, n):
        if hasattr(t, "g"):  # resid.ZParts
            t = t.g
        if isinstance(t, (tuple, list)):
            t = t[0]
        if int(tuple(t.shape)[0]) > 1:
            t = ttnn.slice(t, [0, 0, 0, 0], [1] + list(tuple(t.shape)[1:]))
        x = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()
        return x.reshape(-1, x.shape[-1])[:n].clone()

    def wrap(name, orig):
        def f(self, x, *args, **kw):
            hit = False
            if ctl["on"]:
                i = ctl["count"].get(name, 0)
                ctl["count"][name] = i + 1
                hit = name == ctl["target"] and i == ctl["nth"]
                if hit and ctl["inject"]:
                    ttnn.fill_implicit_tile_padding(x, float("nan"))
                    for v in args[:1]:  # MoE: (xs, xf): both reads
                        if hasattr(v, "shape") and tuple(v.shape)[-1] == tuple(x.shape)[-1]:
                            ttnn.fill_implicit_tile_padding(v, float("nan"))
            out = orig(self, x, *args, **kw)
            if hit:
                ctl["got"] = real(out, int(tuple(x.shape)[-2]))
            return out
        return f

    for nm, cls in classes.items():
        cls.__call__ = wrap(nm, cls.__call__)
    res = {"cases": []}
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, load_mtp=False)
        cases = [("prefill", s) for s in a.prefill] + [("decode", r) for r in a.decode_rows]
        for kind, spec in cases:
            for tgt in a.targets:
                for nth in a.nth:
                    outs = {}
                    for inj in (False, True):
                        st = m.new_state(mtp=False)
                        ctl.update(on=False, target=tgt, nth=nth, count={}, got=None, inject=inj)
                        if kind == "prefill":
                            pre, r = (int(v) for v in spec.split(":"))
                            if pre:
                                ttnn.deallocate(m.forward(toks[:pre], st))
                            ctl["on"] = True
                            ttnn.deallocate(m.forward(toks[pre:pre + r], st))
                        else:
                            ttnn.deallocate(m.forward(toks[:a.decode_at], st))
                            dec = D.Decoder(m, st, rows=spec, use_trace=False)
                            ctl["on"] = True
                            dec.step(toks[a.decode_at:a.decode_at + spec], a.decode_at)
                            m.decoders.remove(dec)
                        ctl["on"] = False
                        outs[inj] = ctl["got"]
                        m.masks.clear()
                        del st
                    if outs[False] is None:
                        continue
                    d = float((outs[True] - outs[False]).abs().nan_to_num(1e30).max())
                    row = {"case": f"{kind} {spec}", "target": tgt, "nth": nth, "max_abs": d,
                           "nonfinite": int((~torch.isfinite(outs[True])).sum()), "ref_max": float(outs[False].abs().max())}
                    res["cases"].append(row)
                    print(row, "LEAK" if d else "clean", flush=True)
    finally:
        R.close_mesh(mesh)
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
