# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N33 card diagnostic: the same prompt prefilled with two segment sizes (fixed row forms, e.g. 2048 vs 8192). Which
block output (mixer / ffn per block, final h, drafter output) first differs, and in which rows? Per stage and row a
64-bit hash of the bf16 bits (host memory stays small); also the max abs difference of the first differing stage's
pass when it is re-run (not stored).

    run_py.sh n33_segdiff --prompts .../bench_prompts.json --id ctx32k --len 16384 --max-ctx 16896 --segs 2048 8192 \
        --out segdiff.json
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
    ap.add_argument("--len", type=int, default=16384)
    ap.add_argument("--max-ctx", type=int, default=16896)
    ap.add_argument("--segs", type=int, nargs=2, default=[2048, 8192])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = {p["id"]: p for p in json.load(open(a.prompts))}
    src = [int(t) for t in P[a.id]["tokens"]]
    L = a.len
    assert L + 1 <= len(src)
    out = {"args": vars(a), "load_start": load_avg()}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt.model import NC95Device

    W = torch.randint(1, 1 << 30, (8192,), generator=torch.Generator().manual_seed(5), dtype=torch.int64)

    def rowhash(t, n):
        x = ttnn.to_torch(ttnn.get_device_tensors(t)[0])
        x = x.reshape(-1, x.shape[-1])[:n]
        b = x.to(torch.bfloat16).contiguous().view(torch.int16).to(torch.int64)
        return (b * W[: b.shape[-1]]).sum(-1)

    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx)
        st = m.new_state()
        res = {}
        for seg in a.segs:
            m.reset_state(st)
            stages = {}
            for a0, n, F in M.plan_prefill(L, seg, m.cache_rows()):
                b0 = a0 + n

                class _Host(dict):  # block outputs hashed as they are produced
                    def __setitem__(self, k, v, _n=n):
                        super().__setitem__(k, rowhash(v, _n))

                tr = _Host()
                pos = m.pass_pos(a0, n, F, seg)
                h = m.forward_x(m.embed(src[a0:b0] + [M.PAD_TOKEN] * (F - n)), st, pos, trace=tr)
                st["pos"] = b0
                m.masks.clear()
                tr_ = {f"{bi:02d}.{'a' if k == 'mixer' else 'b'}.{k}": v for (bi, k), v in sorted(tr.items())}
                tr_["h"] = rowhash(h, n)
                g = m.mtp_x(m.embed(src[a0 + 1 : b0 + 1] + [M.PAD_TOKEN] * (F - n)), h, st, pos, own_e=True)
                m.masks.clear()
                tr_["mtp.g"] = rowhash(g, n)
                ttnn.deallocate(g)
                ttnn.deallocate(h)
                for k, v in tr_.items():
                    stages.setdefault(k, []).append(v)
            res[seg] = {k: torch.cat(v) for k, v in stages.items()}
            print("seg", seg, "stages", len(res[seg]), flush=True)
        s0, s1 = a.segs
        rows, first = [], None
        for k in res[s0]:
            x, y = res[s0][k], res[s1].get(k)
            if y is None:
                continue
            bad = (x != y)
            r = {"stage": k, "equal": not bool(bad.any()), "bad_rows": int(bad.sum()),
                 "first_bad_row": int(bad.nonzero()[0]) if bad.any() else None}
            rows.append(r)
            if first is None and not r["equal"]:
                first = r
        out.update({"first_diff": first, "stages": rows, "n_diff": sum(not r["equal"] for r in rows)})
        print(json.dumps({"first_diff": first, "n_diff": out["n_diff"]}), flush=True)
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
