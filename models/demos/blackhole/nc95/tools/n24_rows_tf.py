# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N24: is a committed position's final hidden independent of the pass shape (verify rows R, the row's place in the
pass, the key bucket Sp)? Teacher-forced decode of a bench prompt's MTP-off greedy generation, one arm per pass shape:

    arm = R[:rule..]  R rows per pass (R > 1: the verify form, GDP snapshots allocated for R rows, as SpecDecoder);
                      Sp = bucket(p + R) (the decoder's) unless min<N> (Sp = max(that, N), capped at smax);
                      off<k>: passes start at P + k (shifts which row a position lands on; positions before are R=1)

Every arm resets the state, prefills the prompt and steps through `--n` positions; per position its final hidden
(bf16, as the head reads it) is compared bitwise with arm 0's. With --trace, the per-block mixer / ffn outputs of every
pass are kept, and for each arm's first differing position the first block whose output row differs is reported.

    cd $WS && /data/tools/tt-hw -n nc95-n24 python models/demos/blackhole/nc95/tools/n24_rows_tf.py \
        --prompts bench_prompts.json --bench bench.json --id ctx1k --arms 1 1:min2048 3 4 4:min2048 --out x.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R


def row_probe(rs, i):
    """the first DSA layer's select intermediates of stepped position i (row j of its pass)"""
    k = 0
    for pr, (j, r) in zip(rs["probes"], [rs["rowpos"][x] for x in range(len(rs["rowpos"])) if rs["rowpos"][x][0] == 0]):
        if i < k + r:
            j = i - k
            o = {}
            for name, v in pr.items():
                if name == "bound":
                    o[name] = v.flatten()[:1].clone()
                elif name in ("kg", "vg", "kmask"):
                    o[name] = v[:, j].clone()
                else:
                    o[name] = v[..., j, :].clone()
            return o
        k += r
    return None


def probe_cmp(rx, rb, P, n):
    """per position: which select intermediates equal arm 0's (idx: same set / same order)"""
    out = []
    for i in range(n):
        x, b = row_probe(rx, i), row_probe(rb, i)
        if not x or not b:
            continue
        e = {"pos": P + i}
        for name in x:
            if name not in b:
                continue
            u, v = x[name], b[name]
            if name == "idx":
                e["idx_order"] = bool(torch.equal(u, v))
                e["idx_set"] = bool(torch.equal(u.flatten().sort().values, v.flatten().sort().values))
                e["idx_npos_diff"] = int((u.flatten() != v.flatten()).sum())
            elif u.shape == v.shape:
                e[name] = bool(torch.equal(u, v))
            else:
                e[name] = f"shape {tuple(u.shape)} vs {tuple(v.shape)}"
        out.append(e)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--bench", required=True, help="n4_bench JSON: the MTP-off generation is the teacher")
    ap.add_argument("--id", default="ctx1k")
    ap.add_argument("--arms", nargs="+", default=["1", "3", "4"])
    ap.add_argument("--n", type=int, default=48)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--max-ctx", type=int, default=0)
    ap.add_argument("--dsa-probe", action="store_true",
                    help="record the first DSA layer's select intermediates (scores, idx, kg, vg, mask, out) of every "
                         "pass and compare each arm's rows with arm 0's at the same positions")
    ap.add_argument("--save-h", help="save each arm's final hidden rows (torch file) for cross-run bitwise compares")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    q = {p["id"]: p for p in json.load(open(a.prompts))}[a.id]
    gen = next(i["gen"] for i in json.load(open(a.bench))["items"] if i["id"] == a.id and i["mode"] == "off")
    toks = q["tokens"] + gen
    P = len(q["tokens"])
    max_ctx = a.max_ctx or ((P + a.n + 8 + 1023) // 1024 * 1024)
    out = {"args": vars(a), "P": P, "load_start": load_avg(), "arms": {}}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import StepInputs, bucket
    from models.demos.blackhole.nc95.tt.model import NC95Device

    def rows_of(t, n):
        """bf16 [1, 1, T, D] (replicated) -> torch [n, D] of card 0"""
        return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).reshape(-1, t.shape[-1])[:n].clone()

    try:
        m = NC95Device(mesh, max_ctx=max_ctx)
        st = m.new_state()
        from models.demos.blackhole.nc95.tt.dsa import DSALayer
        smax = DSALayer.smax(st["mtp"])
        key_ar = m.key_arange(smax)
        print("loaded", m.load_s, "smax", smax, flush=True)
        probe = {"on": False, "rec": None}
        if a.dsa_probe:
            from models.demos.blackhole.nc95.tt import dsa as DSA
            from models.demos.blackhole.nc95.tt.fused import dsa_select as DS

            orig_score, orig_topk, orig_gather = DS.score, DS.topk, DS.gather
            orig_attend = DSA.DSALayer.attend_selected

            def host(t):
                return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).clone()

            def rec(name, v):
                if probe["on"] and probe["rec"] is not None and name not in probe["rec"]:
                    probe["rec"][name] = host(v)

            def p_score(*args_, **kw):
                sc_, b_ = orig_score(*args_, **kw)
                rec("scores", sc_)
                rec("bound", b_)
                return sc_, b_

            def p_topk(*args_, **kw):
                i_ = orig_topk(*args_, **kw)
                rec("idx", i_)
                return i_

            def p_gather(*args_, **kw):
                kg_, vg_, km_ = orig_gather(*args_, **kw)
                rec("kg", kg_)
                rec("vg", vg_)
                rec("kmask", km_)
                return kg_, vg_, km_

            def p_attend(self_, *args_, **kw):
                o_ = orig_attend(self_, *args_, **kw)
                rec("o", o_)
                probe["on"] = False  # the first DSA layer of the pass only
                return o_

            DS.score, DS.topk, DS.gather = p_score, p_topk, p_gather
            DSA.DSALayer.attend_selected = p_attend
        res = {}
        for arm in a.arms:
            parts = arm.split(":")
            Rw, rules = int(parts[0]), parts[1:]
            off = next((int(x[3:]) for x in rules if x.startswith("off")), 0)
            spmin = next((int(x[3:]) for x in rules if x.startswith("min")), 0)
            for bi, L in m.layers.items():
                if L["kind"] == "gdp":
                    L["mixer"].alloc_verify(st["layers"][bi], Rw)
            m.reset_state(st)
            m.prefill(toks[:P], st, mtp=False)
            inps = {r: StepInputs(m, r) for r in {1, Rw}}
            hs, sps, rowpos, traces, probes = [], [], [], [], []
            p = P
            t0 = time.time()
            while p < P + a.n:
                r = 1 if p < P + off else min(Rw, P + a.n - p)
                if r not in inps:
                    inps[r] = StepInputs(m, r)
                inp = inps[r]
                inp.set(m.emb[torch.tensor(toks[p : p + r])].float(), p)
                Sp = bucket(p + r, smax)
                if spmin:
                    Sp = min(max(Sp, spmin), smax)
                tr = {} if a.trace else None
                probe["on"], probe["rec"] = True, {}
                h = m.forward_x(inp.x, st, inp.devpos(key_ar, Sp), trace=tr)
                probes.append(probe["rec"])
                hs.append(rows_of(h, r))
                for j in range(r):
                    sps.append(Sp)
                    rowpos.append((j, r))
                if a.trace:
                    traces.append({k: [ttnn.to_torch(x).float()[..., :r, :].clone() for x in ttnn.get_device_tensors(v)]
                                   for k, v in tr.items()})
                p += r
            H = torch.cat(hs)
            res[arm] = dict(H=H, Sp=sps, rowpos=rowpos, traces=traces, probes=probes, s=time.time() - t0)
            print("arm", arm, f"{time.time() - t0:.1f} s", flush=True)
        base = a.arms[0]
        H0 = res[base]["H"]
        if a.save_h:
            torch.save({arm: res[arm]["H"] for arm in a.arms}, a.save_h)
        for arm in a.arms:
            Hx = res[arm]["H"]
            eq = (Hx.view(torch.int16) == H0.view(torch.int16)).all(-1)
            diff = [int(i) for i in (~eq).nonzero().flatten()]
            r_ = {"equal": int(eq.sum()), "n": int(eq.numel()), "first_diff_pos": (P + diff[0]) if diff else None,
                  "diff_pos": [P + i for i in diff[:40]], "s": res[arm]["s"],
                  "sp_at_diff": [res[arm]["Sp"][i] for i in diff[:8]], "sp_base_at_diff": [res[base]["Sp"][i] for i in diff[:8]],
                  "rowpos_at_diff": res[arm]["rowpos"][: 0] + [res[arm]["rowpos"][i] for i in diff[:8]],
                  "maxabs": float((Hx.float() - H0.float()).abs().max())}
            if diff and a.trace:  # first block whose output differs at the first differing position
                i0 = diff[0]

                def locate(rs, i):
                    k = 0
                    for si, tr in enumerate(rs["traces"]):
                        n_ = next(iter(tr.values()))[0].shape[-2]
                        if i < k + n_:
                            return tr, i - k
                        k += n_
                tx, jx = locate(res[arm], i0)
                tb, jb = locate(res[base], i0)
                first = None
                for key in sorted(tx, key=lambda k_: (k_[0], k_[1] != "mixer")):
                    u = torch.stack([c[..., jx, :] for c in tx[key]])
                    v = torch.stack([c[..., jb, :] for c in tb[key]])
                    if not torch.equal(u, v):
                        first = {"block": key[0], "part": key[1], "maxabs": float((u - v).abs().max())}
                        break
                r_["first_block"] = first
            if a.dsa_probe:
                r_["dsa_probe"] = probe_cmp(res[arm], res[base], P, a.n)
            out["arms"][arm] = r_
            print(arm, json.dumps(r_), flush=True)
    finally:
        R.close_mesh(mesh)
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
