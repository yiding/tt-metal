# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N6b: where does the speculative (MTP on) trajectory first leave the plain greedy one?

Two target states on one model: `off` advanced by 1-row Decoder steps, `on` by SpecDecoder steps (eager, depth 3).
After every spec step, the off state is advanced to the same position and the two states are compared: DSA K / V /
IK cache rows [0, q) of every DSA layer and every GDP state tensor (except the verify snapshots); plus the emitted
tokens. Stops at the first difference and reports which tensors / rows differ and the spec step's acceptance history.

    run_py.sh n6b_hist_check --prompts long_prompts.json --id code_24k --steps 20 --out hist.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--id", default="code_24k")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--continue-after", type=int, default=0, help="keep going this many steps after the first diff")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    toks = next(c for c in json.load(open(a.prompts)) if c["id"] == a.id)["tokens"]
    P = len(toks)
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.model import NC95Device

    host = lambda t: R.card_tensors(t)[0]  # noqa: E731
    from models.demos.blackhole.nc95.tt.fused import dsa_select as DS

    calls = {}  # (state id, rows, pos0) -> {"sites": {site: row tensors}, "idx": [index rows per DSA layer]}
    cur = {}
    orig_topk = DS.topk

    def topk_hook(scores, bound):
        i = orig_topk(scores, bound)
        if cur:
            cur["idx"].append(host(i).to(torch.int64).reshape(-1, DS.TOPK).clone())
            cur["scores"].append(host(scores).float().reshape(int(tuple(scores.shape)[-2]), -1).clone())
            cur["bound"].append(int(host(bound).reshape(-1)[0]))
        return i

    DS.topk = topk_hook
    out = {"args": vars(a), "load_start": load_avg(), "steps": []}
    try:
        m = NC95Device(mesh, max_ctx=(P + 4 * a.steps + 64 + 1023) // 1024 * 1024, load_mtp=True)
        orig_fx = m.forward_x

        def fx(x, st, pos, trace=None):
            tr = {}
            rows = int(tuple(x.shape)[-2])
            p0 = int(host(pos.pos_f).reshape(-1)[0]) if hasattr(pos, "pos_f") and pos.pos_f is not None else -1
            cur.clear()
            cur.update(idx=[], scores=[], bound=[])
            h = orig_fx(x, st, pos, trace=tr)
            calls[(id(st), rows, p0)] = {"sites": {k: host(v).float().reshape(rows, -1).clone() for k, v in tr.items()},
                                         "idx": list(cur["idx"]), "scores": list(cur["scores"]), "bound": list(cur["bound"])}
            cur.clear()
            return h

        m.forward_x = fx
        st_off, st_on = m.new_state(mtp=False), m.new_state(mtp=True)
        dec = Decoder(m, st_off, use_trace=False)
        spec = SpecDecoder(m, st_on, use_trace=False)
        t0, _ = m.prefill(toks, st_off)
        t0b, g_last = m.prefill(toks, st_on, mtp=True)
        assert t0 == t0b
        gen_off, gen_on = [t0], [t0]
        drafts = spec.start(g_last, P)
        nd = 0
        for s in range(a.steps):
            emitted, drafts_next = spec.step(gen_on[-1], drafts, P + len(gen_on) - 1)
            gen_on += emitted
            while len(gen_off) < len(gen_on):
                gen_off.append(int(dec.step([gen_off[-1]], P + len(gen_off) - 1)[0]))
            q = P + len(gen_on) - 1  # rows [0, q) are final in both states
            rec = {"step": s, "accepted": len(emitted) - 1, "drafts": drafts, "emitted": emitted, "q": q,
                   "tokens_equal": gen_on == gen_off, "diff": []}
            for bi, L in m.layers.items():
                so, sn = st_off["layers"][bi], st_on["layers"][bi]
                for k, v in so.items():
                    if k == "snap" or not hasattr(v, "shape"):
                        continue
                    x, y = host(v), host(sn[k])
                    if L["kind"] == "dsa":
                        x, y = x.reshape(-1, x.shape[-1])[:q], y.reshape(-1, y.shape[-1])[:q]
                    if not torch.equal(x, y):
                        d = {"layer": bi, "kind": L["kind"], "key": k, "maxdiff": float((x.float() - y.float()).abs().max())}
                        if L["kind"] == "dsa":
                            rows = (x != y).any(-1).nonzero().reshape(-1)
                            d["rows"] = [int(rows.min()), int(rows.max()), int(rows.numel())]
                        rec["diff"].append(d)
            if rec["diff"] and not out.get("site"):  # first divergence: compare this step's verify with the decodes
                p = q - len(emitted)  # verify row 0 position
                ver = calls.get((id(st_on), 4, p))
                for r in range(4):
                    dcall = calls.get((id(st_off), 1, p + r))
                    if ver is None or dcall is None:
                        continue
                    difs = [(str(k), m.layers[k[0]]["kind"], float((ver["sites"][k][r] - dcall["sites"][k][0]).abs().max()))
                            for k in sorted(ver["sites"], key=lambda t: (t[0], t[1] != "mixer"))
                            if not torch.equal(ver["sites"][k][r], dcall["sites"][k][0])]
                    first = difs[0][0] if difs else None
                    sd = {"row": r, "pos": p + r, "first_site": str(first), "first_sites": difs[:4],
                          "kinds": {bi: (L["kind"], L["ffn"]) for bi, L in m.layers.items() if bi < 6}}
                    if ver["idx"]:
                        sd["idx_diff"] = [2048 - len(set(x[r].tolist()) & set(y[0].tolist())) for x, y in zip(ver["idx"], dcall["idx"])]
                        sd["bound"] = [ver["bound"], dcall["bound"]]
                        sd["idx_order_eq"] = [bool(torch.equal(x[r], y[0])) for x, y in zip(ver["idx"], dcall["idx"])]
                        x, y = ver["idx"][0][r], dcall["idx"][0][0]
                        ne = (x != y).nonzero().reshape(-1)
                        sd["order_ne_first"] = [int(ne[0]), int(ne.numel())] if ne.numel() else None
                        sd["order_ne_vals"] = [[int(v) for v in x[ne[:6]]], [int(v) for v in y[ne[:6]]]] if ne.numel() else None
                        sc_v, sc_d = ver["scores"][0][r], dcall["scores"][0][0]
                        sd["ne_scores"] = [[float(sc_v[int(v)]) for v in x[ne[:6]]], [float(sc_d[int(v)]) for v in y[ne[:6]]]] if ne.numel() else None
                        sd["score_rows_equal"] = [bool(torch.equal(x[r, : p + r + 1], y[0, : p + r + 1])) for x, y in zip(ver["scores"], dcall["scores"])]
                        sd["score_tail_ver"] = [[float(v) for v in x[r, p + r + 1 : p + r + 5]] for x in ver["scores"][:2]]
                    rec.setdefault("site", []).append(sd)
                    print("site", json.dumps(sd), flush=True)
                out["site"] = rec.get("site")
            out["steps"].append(rec)
            print(json.dumps({k: v for k, v in rec.items() if k != "diff"}), "ndiff", len(rec["diff"]), rec["diff"][:4], flush=True)
            json.dump(out, open(a.out, "w"))
            drafts = drafts_next
            if rec["diff"] or not rec["tokens_equal"]:
                nd += 1
                if nd > a.continue_after:
                    break
    finally:
        R.close_mesh(mesh)
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
