# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_route's Rust kernels against the C++ kernels on the model's own logits and biases (tools/route_capture.py), one
card: 3 rows as captured, and 12 rows, which are the same layer and step of four texts, as in a call for four streams.
Judged as by route_rust_check: experts, slots and record the same as C++; weights against float64; plain form, and remap
with three rows of the table. The C++ kernel at 3 rows has to give the slots and weights that the model got.

Also counted: rows where more than ten experts tie at the tenth place (by the C++ kernel's own dense weights), rows with
equal keys among the best eleven, and the smallest gap between the tenth and eleventh key, by float32 keys of the host,
whose sigmoid isn't the cards'.

    ... route_rust_real.py --cap x.pt --rows 3 12 --out y.json
"""

import argparse
import json
import os
import sys
import time

import torch

from models.demos.blackhole.nc95.tools import route_rust_check as C
from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R


def calls(cap, rows, every):
    """(name, layer, logits [rows, 512], the model's (ids, ws) or None)"""
    texts, steps, layers = cap["logits"].shape[:3]
    for s in range(0, steps, every):
        for l in range(layers):
            if rows == 3:
                for t in range(texts):
                    yield f"{cap['texts'][t]} step {s} layer {l}", l, cap["logits"][t, s, l], (cap["ids"][t, s, l], cap["ws"][t, s, l])
            else:
                yield f"step {s} layer {l}", l, cap["logits"][:4, s, l].reshape(12, C.EA), None


def host_keys(logits, bias):
    """of [.., 512] logits: rows with equal keys among the best eleven, rows with the tenth equal to the eleventh, smallest gap of these two"""
    top = torch.sort(torch.sigmoid(logits.float()) + bias, dim=-1, descending=True).values[..., :11]
    gap = top[..., 9] - top[..., 10]
    return {"rows": gap.numel(), "equal among the best eleven": int((top[..., :-1] == top[..., 1:]).any(-1).sum()),
            "tenth equal to the eleventh": int((gap == 0).sum()), "smallest gap at the tenth place": float(gap.min())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", required=True)
    ap.add_argument("--rows", type=int, nargs="+", default=[3, 12], choices=(3, 12))
    ap.add_argument("--every", type=int, default=1, help="each how many steps")
    ap.add_argument("--limit", type=int, default=0, help="calls of each number of rows (all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cap = torch.load(a.cap, mmap=True)
    assert 12 not in a.rows or cap["logits"].shape[0] >= 4, "12 rows need four texts"
    R.set_tp(1)
    from models.demos.blackhole.nc95.tt.fused.moe_route import rust

    rust.helper()
    mesh = R.open_mesh(1)
    res = {"args": vars(a), "load_start": load_avg(), "host_keys": host_keys(cap["logits"], cap["bias"][None, None, :, None]), "runs": {}, "ok": False}
    print("host keys", json.dumps(res["host_keys"]), flush=True)
    try:
        b = C.Bench(mesh, 1, a.seed)
        for rows in a.rows:
            t0, cases, bad, n, tied_rows, not_model, keep = time.time(), [], {}, 0, 0, [], None
            for name, l, x, model in calls(cap, rows, a.every):
                if a.limit and n >= a.limit:
                    break
                x, bias, card = x.contiguous(), cap["bias"][l].contiguous(), n % 2
                lat = torch.randn(rows, C.L, generator=b.g).bfloat16()
                i = b.inputs(x, bias, lat)
                cpp, new = ({f: b.outs(arm, i, card, f)[0] for f in (None, 0, 1, 2)} for arm in ("cpp", "rust"))
                w = b.call("cpp", i, card, dense=True)
                tied = (b.ttnn.to_torch(w[0]).float()[0, 0] != 0).sum(1) > C.K
                for y in (*w, i["logits"], i["bias"], i["lat"]):
                    b.ttnn.deallocate(y)
                r = C.judge(b, x, lat, card, 0, cpp, new, tied)
                if r["bad"]:
                    bad[name] = r["bad"]
                if model is not None:
                    ids, ws = model
                    S = rows * C.K
                    if not (torch.equal(cpp[None]["ids"], ids[card].long()) and torch.equal(cpp[None]["ws"][:S, 0], ws[card].contiguous().view(torch.int32))):
                        not_model.append(name)
                tied_rows, n = tied_rows + int(tied.sum()), n + 1
                cases.append(r)
                if new[None]["ids"].any() and new[0]["ids"].any():  # the controls damage a slot and a weight
                    keep = {"form": (x, lat, card, {f: [o] for f, o in cpp.items()}, {f: [o] for f, o in new.items()}, tied)}
            w = C.weights(cases)
            damaged = C.controls(b, keep)
            if w.get("rms"):
                damaged["weights: an error of 1e-7 more in all"] = not C.weights(cases, 1e-7)["ok"]
            r = {"calls": n, "rows": n * rows, "rows with more than ten": tied_rows, "calls that differ": len(bad), "first": dict(list(bad.items())[:5]),
                 "C++ is not the model's": not_model[:5], "weights": w, "controls": damaged, "seconds": round(time.time() - t0, 1)}
            r["ok"] = n > 0 and not bad and not not_model and w["ok"] and all(damaged.values())
            res["runs"][str(rows)] = r
            print("ROWS", rows, json.dumps(r), flush=True)
        res["ran"] = rust.RAN
    finally:
        os.environ.pop("NC95_ROUTE_RUST", None)
        R.close_mesh(mesh)
    good = [r["ok"] for r in res["runs"].values()]
    res |= {"ok": len(good) == len(a.rows) and all(good), "load_end": load_avg()}
    json.dump(res, open(a.out, "w"), indent=1)
    print("ok", res["ok"], flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
