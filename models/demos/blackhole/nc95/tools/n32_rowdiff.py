# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N32 card diagnostic: one-pass prefill of L tokens (L <= seg) on the fixed row form vs the dynamic shape; per block
(mixer / ffn outputs, forward_x trace) and per drafter stage, are rows 0..L-1 bitwise equal? Reports the first
differing stage and the max abs difference per stage.

    run_py.sh n32_rowdiff --prompts .../bench_prompts.json --id ctx32k --max-ctx 33792 --seg 8192 \
        --lengths 150,777,4500,500 --out rowdiff.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--id", default="ctx32k")
    ap.add_argument("--max-ctx", type=int, default=33792)
    ap.add_argument("--seg", type=int, default=8192)
    ap.add_argument("--lengths", default="150,777,4500,500")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = {p["id"]: p for p in json.load(open(a.prompts))}
    src = [int(t) for t in P[a.id]["tokens"]]
    out = {"args": vars(a), "load_start": load_avg(), "items": []}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt.model import NC95Device

    def host(t, L):
        x = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()
        return x.reshape(-1, x.shape[-2], x.shape[-1])[:, :L].clone()

    def drafter(m, e, hidden, st, pos, L):
        """mtp_x's composed path, stage by stage (rows > MTP_NORM_MAX_ROWS)"""
        ops, mt = m.ops, m.mtp
        s = {}
        e = ops.bf16(ops.rms(e, mt["norm_e"]))
        hh = ops.bf16(ops.rms(hidden, mt["norm_h"]))
        x = ops.linear(ttnn.concat([e, hh], dim=-1), m.W["mtp.linear"], dtype=ttnn.float32)
        s["x"] = host(x, L)
        a_ = ops.bf16(ops.rms(x, mt["attn_norm"]))
        short = ops.bf16(ops.rms(x, mt["short_norm"]))
        att = mt["dsa"](a_, st["mtp"], pos, m.masks)
        s["att"] = host(att, L)
        res = ttnn.add(att, x)
        f = ops.bf16(ops.rms(res, mt["ffn_norm"]))
        y = mt["moe"](short, f, real=getattr(pos, "nreal", None))
        s["moe"] = host(y, L)
        g = ops.bf16(ops.rms(ttnn.add(y, res), mt["norm"]))
        s["g"] = host(g, L)
        m.masks.clear()
        return s

    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx)
        st = m.new_state()
        for L in [int(v) for v in a.lengths.split(",")]:
            assert L <= a.seg
            toks = src[:L]
            nxt = src[1 : L + 1]
            res = {}
            for mode in ("dyn", "fix"):
                m.reset_state(st)
                class _Host(dict):  # block outputs to the host as they are produced (device memory stays flat)
                    def __setitem__(self, k, v, _L=L):
                        super().__setitem__(k, host(v, _L))

                tr = _Host()
                if mode == "dyn":
                    pos, x, e = 0, m.embed(toks), m.embed(nxt)
                else:
                    F = M.plan_prefill(L, a.seg, m.cache_rows())[0][2]
                    pos = m.pass_pos(0, L, F, a.seg)
                    x, e = m.embed(toks + [M.PAD_TOKEN] * (F - L)), m.embed(nxt + [M.PAD_TOKEN] * (F - L))
                h = m.forward_x(x, st, pos, trace=tr)
                m.masks.clear()
                stg = {f"{bi:02d}.{'a' if k == 'mixer' else 'b'}.{k}": v for (bi, k), v in sorted(tr.items())}
                stg["h"] = host(h, L)
                for k, v in drafter(m, e, h, st, pos, L).items():
                    stg["mtp." + k] = v
                res[mode] = stg
            rows = []
            first = None
            for k in res["dyn"]:
                d, f = res["dyn"][k], res["fix"][k]
                eq = torch.equal(d, f)
                bad = (d != f).any(-1).reshape(-1) if not eq else None
                r = {"stage": k, "equal": eq, "maxabs": float((d - f).abs().max()) if not eq else 0.0,
                     "bad_rows": int(bad.sum()) if bad is not None else 0,
                     "first_bad_row": int(bad.nonzero()[0]) if bad is not None and bad.any() else None}
                rows.append(r)
                if not eq and first is None:
                    first = r
            it = {"L": L, "first_diff": first, "stages": rows, "n_diff": sum(not r["equal"] for r in rows)}
            out["items"].append(it)
            print(json.dumps({"L": L, "first_diff": first, "n_diff": it["n_diff"]}), flush=True)
            json.dump(out, open(a.out, "w"), indent=1)
    except Exception as ex:
        out["error"] = repr(ex)[:600]
        print("ERROR", out["error"], flush=True)
        raise
    finally:
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
