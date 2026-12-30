# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N23 statistical gate: the device sampler's token law against the CPU oracle's exact filtered distribution
(sampling.exact_probs, float64, vLLM order) on fixed contexts.

Per context c (prompt tokens, greedy first token t0 so that every arm conditions on the same prefix):
  first   N draws of the prefill's sampled first token (NC95Device.sample_first) on the read-back last-row logits of c:
          the first --exact draws must equal the bit-exact host mirror; all N vs exact_probs(logits(c)).
  arms    per trial: restore the state after prefill (GDP recurrent state saved once; KV rows past P are masked), then
          sampled decode with a fresh seed until 3 tokens x1 x2 x3 follow t0:
            off     Decoder (one sampled token per step)
            d<k>    SpecDecoder depth k (device rejection sampling)
            l2off / l2d<k>  the B=2 lanes decoders, both lanes on c, independent seeds (2 samples per trial)
          position 1: x1 vs p(. | c t0); position 2: x2 | x1 for the --cond most frequent x1; position 3: x3 | x1 x2 for
          the most frequent (x1, x2) when it has >= --min-cond samples. Oracle conditionals from eager prefill logits.
Statistics per test: chi-square (expected < 5 pooled into one bin) p-value, total variation with its null
distribution (multinomial draws from the oracle at the same N): null mean / q95 and the TV p-value.
Gate: every p-value >= 0.01 / (number of tests) (Bonferroni at 1 %), restore-determinism check (a repeated seed gives
the same tokens), first-token mirror equality.

    /data/tools/tt-hw -n nc95-n23-stat .../paged/hwguard.sh 5400 python models/demos/blackhole/nc95/tools/n23_stat_gate.py \
        --out stat.json
"""

import argparse
import json
import math
import time
from collections import Counter

import numpy as np
import torch
from scipy import stats as sst

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S

BENCH = "/data/q38fn-ws/validation/nc95-n22/bench_prompts.json"
CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def contexts(spec):
    """'bench:<id>[:<n>]' / 'corpus:<id>:<n>' -> (name, tokens)"""
    out = []
    bench = {p["id"]: p for p in json.load(open(BENCH))}
    corpus = None
    for s in spec:
        kind, cid, *n = s.split(":")
        if kind == "bench":
            toks = bench[cid]["tokens"]
        else:
            corpus = corpus or {c["id"]: c for c in json.load(open(CORPUS))}
            toks = corpus[cid]["tokens"]
        if n:
            toks = toks[: int(n[0])]
        out.append((s, [int(t) for t in toks]))
    return out


def test_counts(counts: Counter, p: torch.Tensor, n_null=400, rng=None):
    """counts over token ids vs the oracle law p (float64 [V])"""
    N = sum(counts.values())
    pn = p.numpy()
    sup = np.nonzero(pn > 0)[0]
    obs = np.array([counts.get(int(t), 0) for t in sup], dtype=np.float64)
    outside = N - int(obs.sum())  # draws of tokens the oracle excludes
    exp = pn[sup] * N
    big = exp >= 5
    o_b, e_b = list(obs[big]), list(exp[big])
    if (~big).any():
        o_b.append(obs[~big].sum() + outside)
        e_b.append(exp[~big].sum())
    elif outside:
        o_b.append(outside)
        e_b.append(1e-9)
    o_b, e_b = np.array(o_b), np.array(e_b)
    chi = float(((o_b - e_b) ** 2 / e_b).sum())
    dof = max(1, len(o_b) - 1)
    p_chi = float(sst.chi2.sf(chi, dof))
    tv = 0.5 * (float(np.abs(obs / N - pn[sup]).sum()) + outside / N)
    rng = rng or np.random.default_rng(0)
    draws = [rng.multinomial(N, pn[sup] / pn[sup].sum()) for _ in range(n_null)]
    null = np.array([0.5 * np.abs(d / N - pn[sup]).sum() for d in draws])

    def pooled_chi(o):  # the same pooled statistic as `chi` for a null draw (no outside draws under the null)
        ob = list(o[big]) + ([o[~big].sum()] if (~big).any() else [])
        eb = list(exp[big]) + ([exp[~big].sum()] if (~big).any() else [])
        ob, eb = np.array(ob, dtype=np.float64), np.array(eb)
        return float(((ob - eb) ** 2 / eb).sum())

    # diagnostics only (pass rule unchanged): the exact null of the pooled statistic by Monte Carlo (same draws as
    # the TV null), the raw cells (every big cell, plus each small cell that was drawn) and the pooled cells
    chi_null = np.array([pooled_chi(d) for d in draws])
    order = np.argsort(-exp)
    cells = [[int(sup[i]), int(obs[i]), float(exp[i])] for i in order if big[i] or obs[i] > 0]
    small = {"cells": int((~big).sum()), "obs": int(obs[~big].sum()), "exp": float(exp[~big].sum())}
    pooled = [[float(o), float(e), float((o - e) ** 2 / e)] for o, e in zip(o_b, e_b)]
    top = int(sup[np.argmax(pn[sup])])
    return {"n": N, "support": int(len(sup)), "outside": outside, "chi2": chi, "dof": dof, "p_chi2": p_chi, "tv": tv,
            "tv_null_mean": float(null.mean()), "tv_null_q95": float(np.quantile(null, 0.95)),
            "p_tv": float((1 + (null >= tv).sum()) / (1 + n_null)),
            "top": {"token": top, "p": float(pn[top]), "freq": counts.get(top, 0) / N},
            "p_chi2_mc": float((1 + (chi_null >= chi).sum()) / (1 + n_null)),
            "chi2_null_mean": float(chi_null.mean()), "chi2_null_q99": float(np.quantile(chi_null, 0.99)),
            "cells": cells, "small_pool": small, "pooled": pooled}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--contexts", nargs="*", default=[],
                    help="fixed contexts 'bench:<id>[:<n>]' / 'corpus:<id>:<n>' (in addition to --auto)")
    ap.add_argument("--auto", nargs="*", default=["flat", "mid"],
                    help="contexts picked from --auto-src by the law of the row after the context's greedy t0 (t0 = "
                         "the source's next token): flat = most kept tokens, mid = entropy closest to --mid-bits")
    ap.add_argument("--auto-src", default="corpus:long:2048")
    ap.add_argument("--mid-bits", type=float, default=2.5)
    ap.add_argument("--arms", nargs="*", default=["off", "d2", "d3", "l2d3"])
    ap.add_argument("--trials", type=int, default=800)
    ap.add_argument("--first-n", type=int, default=3000)
    ap.add_argument("--exact", type=int, default=64, help="first-token draws checked against the bit-exact mirror")
    ap.add_argument("--cond", type=int, default=3)
    ap.add_argument("--min-cond", type=int, default=150)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--min-p", type=float, default=0.005)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--blocks", type=int, nargs="*", default=None, help="block subset (simulator smoke)")
    ap.add_argument("--max-ctx", type=int, default=0)
    ap.add_argument("--trace-mb", type=int, default=384)
    ap.add_argument("--oracle", choices=["decode", "prefill"], default="decode",
                    help="oracle logits for positions 1-3: an eager one-row decode step after the context's prefill "
                         "(the arms' own numerics) or a prefill of the whole sequence (both are recorded)")
    ap.add_argument("--compare-only", action="store_true",
                    help="only the decode-vs-prefill reference comparison (positions 0, 1, 2 | top x1, 3 | top x1 x2)")
    ap.add_argument("--save-rows", help="--compare-only: save the decode / prefill logit rows (torch file) for the CPU "
                                         "oracle comparison (tools/n23_ref_rows.py)")
    ap.add_argument("--dump-trials", action="store_true", help="save every trial's seeds and tokens per context / arm")
    ap.add_argument("--pure-max", type=int, default=400, help="--save-rows: pure-decode rows for contexts up to this length")
    a = ap.parse_args()
    ctxs = contexts(a.contexts)
    src = contexts([a.auto_src])[0][1] if a.auto else []
    max_ctx = a.max_ctx or (max([len(t) for _, t in ctxs] + [len(src)]) + 64 + 1023) // 1024 * 1024
    lanes = 2 if any(x.startswith("l2") for x in a.arms) else 1

    def prm(seed):
        return S.SamplingParams(temperature=a.temperature, min_p=a.min_p, seed=seed)

    out = {"args": vars(a), "load_start": load_avg(), "contexts": {}}
    t_all = time.time()
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt import draft_head
    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder, bucket
    from models.demos.blackhole.nc95.tt.lanes import LaneDriver
    from models.demos.blackhole.nc95.tt.model import NC95Device

    tests = []
    try:
        kw = {"blocks": a.blocks} if a.blocks is not None else {}
        m = NC95Device(mesh, max_ctx=max_ctx, lanes=lanes, load_mtp=True, load_head=True, **kw)
        states = [m.new_state(mtp=True) for _ in range(lanes)]
        st = states[0]
        rng = np.random.default_rng(a.seed)

        def forward(toks):
            """m.forward of a context of any length. The kernels take whole tiles of rows: tokens 0 behind it, which no row before them sees (the state is reset before each use)"""
            m.reset_state(st)
            return m.forward(list(toks) + [0] * (-len(toks) % 32), st)

        def last_logits(toks):
            h = forward(toks)
            P = len(toks)
            hl = ttnn.slice(h, [0, 0, P - 1, 0], [1, 1, P, m.d.dim])
            lg = m.logits(hl).reshape(-1).double()
            return h, hl, lg

        od = Decoder(m, st, use_trace=False)  # eager one-row steps: the decode-path oracle
        if any(not arm.endswith("off") for arm in a.arms):
            out["draft_head"] = draft_head.place(m)  # as open_serving does: the laws of what the server's draft passes read

        def dec_logits(toks, seq):
            """logits after decoding seq (t0, x1, ..) one row at a time on top of the prefill of toks"""
            m.release_traces()
            m.reset_state(st)
            m.prefill(toks, st, mtp=False)
            P = len(toks)
            for j, t in enumerate(seq):
                od.inp.set(m.emb[torch.tensor([t])].float(), P + j)
                o, _ = od._run(bucket(P + j + 1, od.smax), "h")
                if j < len(seq) - 1:
                    ttnn.deallocate(o)
            lg = R.to_host(o, m.mesh, dim=-1).reshape(-1).double()
            ttnn.deallocate(o)
            return lg

        saved_rows = {}

        def pure_rows(toks, seq, split=32):
            """eager one-row decode of toks[split:] + seq on top of a prefill of toks[:split] (no long-prefill handoff):
            the logit rows after toks[-1] and after each seq token (positions 0..len(seq))"""
            m.release_traces()
            m.reset_state(st)
            m.prefill(toks[:split], st, mtp=False)
            rest = list(toks[split:]) + list(seq)
            rows = []
            for j, t in enumerate(rest):
                od.inp.set(m.emb[torch.tensor([t])].float(), split + j)
                o, _ = od._run(bucket(split + j + 1, od.smax), "h")
                if j >= len(toks) - split - 1:
                    rows.append(R.to_host(o, m.mesh, dim=-1).reshape(-1).float())
                ttnn.deallocate(o)
            return rows

        def oracle(toks, seq):
            """(gate law, the other law, comparison)"""
            ld, lp = dec_logits(toks, seq), last_logits(toks + list(seq))[2]
            if a.save_rows:
                saved_rows.setdefault("rows", []).append({"toks": list(toks), "seq": list(seq), "dec": ld.float(),
                                                         "pre": lp.float(), "bucket": bucket(len(toks) + len(seq), od.smax)})
            pd, pp = S.exact_probs(ld, prm(0)), S.exact_probs(lp, prm(0))
            g, o = (pd, pp) if a.oracle == "decode" else (pp, pd)
            qd, qp = torch.log_softmax(ld, -1), torch.log_softmax(lp, -1)  # the raw rows (T = 1, no filter)
            cmp = {"tv_filtered": 0.5 * float((pd - pp).abs().sum()),
                   "kl_raw_dec_pre": float((qd.exp() * (qd - qp)).sum()), "kl_raw_pre_dec": float((qp.exp() * (qp - qd)).sum()),
                   "kept_dec": int((pd > 0).sum()), "kept_pre": int((pp > 0).sum()),
                   "argmax_same": int(ld.argmax()) == int(lp.argmax()), "max_abs_logit_diff": float((ld - lp).abs().max()),
                   "rms_logit_diff": float((ld - lp).pow(2).mean().sqrt())}
            return g, o, cmp

        def gdp_tensors(s):
            ts = []
            for bi, L in m.layers.items():
                if L["kind"] == "gdp":
                    ls = s["layers"][bi]
                    ts += [ls["S"]] + list(ls["conv"] if "conv" in ls else [ls["win"]])
            return ts

        if a.auto:  # one forward over the source; per row: greedy token, kept count and entropy under the law
            h = forward(src)
            T = len(src)
            am, kept, ent = [], [], []
            for c0 in range(0, T, 128):
                lg = m.logits(ttnn.slice(h, [0, 0, c0, 0], [1, 1, min(T, c0 + 128), m.d.dim])).double()
                for row in lg:
                    pr = S.exact_probs(row, prm(0))
                    nz = pr[pr > 0]
                    am.append(int(row.argmax()))
                    kept.append(int(nz.numel()))
                    ent.append(float(-(nz * torch.log2(nz)).sum()))
            ttnn.deallocate(h)
            # context = src[:i+1] (P = i+1); its greedy t0 = am[i] must be src[i+1], so x1's law is row i+1
            ok_i = [i for i in range(16, T - 2) if am[i] == src[i + 1]]
            pick = {}
            for kind in a.auto:
                if kind == "flat":
                    i = max(ok_i, key=lambda j: (kept[j + 1], ent[j + 1]))
                else:
                    i = min(ok_i, key=lambda j: abs(ent[j + 1] - a.mid_bits))
                pick[kind] = {"P": i + 1, "x0_kept": kept[i], "x0_entropy_bits": ent[i], "x1_kept": kept[i + 1],
                              "x1_entropy_bits": ent[i + 1]}
                ctxs.append((f"auto:{kind}@{i + 1}", [int(t) for t in src[: i + 1]]))
            out["auto"] = pick
            print("auto", json.dumps(pick), flush=True)

        for cname, toks in ctxs:
            P = len(toks)
            res = {"P": P}
            if a.compare_only:
                m.reset_state(st)
                t0, _ = m.prefill(toks, st, mtp=False)
                cmp, seq = {}, [t0]
                _, _, cmp["pos0"] = oracle(toks[:-1], [toks[-1]])
                for j in (1, 2, 3):
                    pg, _, cmp[f"pos{j}"] = oracle(toks, seq)
                    seq = seq + [int(pg.argmax())]
                res["oracle_decode_vs_prefill"], res["seq"] = cmp, seq
                if a.save_rows:
                    saved_rows.setdefault("ctx", {})[cname] = {"toks": toks, "seq": seq}
                    if len(toks) <= a.pure_max:
                        tp0 = time.time()
                        saved_rows["ctx"][cname]["pure"] = pure_rows(toks, seq[:3])
                        print(cname, "pure decode rows", time.time() - tp0, flush=True)
                out["contexts"][cname] = res
                print(cname, "oracle_decode_vs_prefill", json.dumps(cmp), flush=True)
                continue
            # ---------------------------------------------------------------- first token (sampler only)
            h, hl, lg = last_logits(toks)
            p0 = S.exact_probs(lg, prm(0))
            res["kept"] = int((p0 > 0).sum())
            res["entropy_bits"] = float(-(p0[p0 > 0] * torch.log2(p0[p0 > 0])).sum())
            res["law_tv_device_vs_exact"] = S.law_check(lg.float(), prm(0))["tv"]
            mb = int(S.f32_bits(lg.float().max().reshape(1).numpy())[0])
            W = S.weights(S.f32_bits(lg.float().numpy()), mb, prm(0))
            cnt, mism = Counter(), 0
            for i in range(a.first_n):
                sd = int(rng.integers(1, 1 << 62))
                t = m.sample_first(hl, prm(sd), P)
                cnt[t] += 1
                if i < a.exact:
                    mism += t != S.sample_mirror(W, sd, P, 0, m.tp, 64, "tgt")[0]
            r = test_counts(cnt, p0, rng=rng)
            r["mirror_mismatch"] = mism
            r["mirror_checked"] = min(a.exact, a.first_n)
            res["first"] = r
            tests.append((cname, "first", r))
            print(cname, "first", json.dumps(r), flush=True)
            ttnn.deallocate(h)
            # ---------------------------------------------------------------- oracle t0 (greedy), p(. | c t0)
            m.reset_state(st)
            t0, _ = m.prefill(toks, st, mtp=False)
            res["t0"] = t0
            p1, _, tv1 = oracle(toks, [t0])
            _, _, tv0 = oracle(toks[:-1], [toks[-1]])  # position 0 (the first token's row) as well
            res["oracle_decode_vs_prefill"] = {"pos0": tv0, "pos1": tv1}
            print(cname, "oracle_decode_vs_prefill", json.dumps(res["oracle_decode_vs_prefill"]), flush=True)
            # ---------------------------------------------------------------- arms
            samples = {}
            for arm in a.arms:
                lanes_arm = arm.startswith("l2")
                k = None if arm.endswith("off") else int(arm.split("d")[-1])
                drv, dec = None, None
                if lanes_arm:
                    drv = LaneDriver(m, spec=k is not None, depth=k, states=states)
                else:
                    dec = Decoder(m, st) if k is None else SpecDecoder(m, st, depth=k)
                ss = states if lanes_arm else [st]
                g_lasts, saved = [], []
                for s in ss:
                    m.reset_state(s)
                    _, g = m.prefill(toks, s, mtp=k is not None)  # greedy: t0 again
                    g_lasts.append(g)
                    saved.append([ttnn.clone(t) for t in gdp_tensors(s)])

                def restore():
                    from models.demos.blackhole.nc95.tt import gdp
                    from models.demos.blackhole.nc95.tt.decode import gdp_states

                    # N29: a folded commit pending from the last trial is materialized (and its abuf reset) first,
                    # else the next verify would fold the old snapshot over the restored state
                    gdp.settle([x for s in ss for x in gdp_states(m, s)])
                    for s, sv in zip(ss, saved):
                        for t, b in zip(gdp_tensors(s), sv):
                            ttnn.copy(b, t)
                        s["pos"] = P

                def trial(seeds):
                    restore()
                    pv = [prm(x) for x in seeds]
                    gens = [[t0] for _ in ss]
                    if lanes_arm:
                        if k is not None:
                            drv.multi._dev_next = None
                            drafts = [drv.one[l].start(g_lasts[l], P) for l in range(len(ss))]
                        while min(len(g) for g in gens) < 4:
                            ps = [P + len(g) - 1 for g in gens]
                            if k is None:
                                nt = drv.multi.step([g[-1] for g in gens], ps, params=pv)
                                for l in range(len(ss)):
                                    gens[l].append(int(nt[l]))
                            else:
                                em, drafts = drv.multi.step([g[-1] for g in gens], drafts, ps, params=pv)
                                for l in range(len(ss)):
                                    gens[l] += em[l]
                    else:
                        g = gens[0]
                        drafts = dec.start(g_lasts[0], P) if k is not None else None
                        while len(g) < 4:
                            if k is None:
                                g.append(int(dec.step([g[-1]], P + len(g) - 1, params=pv[0])[0]))
                            else:
                                em, drafts = dec.step(g[-1], drafts, P + len(g) - 1, params=pv[0])
                                g += em
                    return [tuple(g[1:4]) for g in gens]

                ta = time.time()
                xs, det_seeds, det_first = [], None, None
                for i in range(a.trials):
                    seeds = [int(rng.integers(1, 1 << 62)) for _ in ss]
                    got = trial(seeds)
                    if a.dump_trials:
                        out.setdefault("dump", {}).setdefault(cname, {}).setdefault(arm, []).append([seeds, got])
                    if i == 0:
                        det_seeds, det_first = seeds, got
                    xs += got
                det = trial(det_seeds) == det_first
                samples[arm] = xs
                res.setdefault("arms", {})[arm] = {"trials": a.trials, "samples": len(xs), "restore_deterministic": det,
                                                   "s_per_trial": (time.time() - ta) / (a.trials + 1)}
                print(cname, arm, json.dumps(res["arms"][arm]), flush=True)
                for g in g_lasts:
                    if g is not None:
                        ttnn.deallocate(g)
                for sv in saved:
                    for b in sv:
                        ttnn.deallocate(b)
                if drv is not None:
                    drv.release()
                    for d in [*drv.one, drv.multi]:
                        m.decoders.remove(d)
                else:
                    dec.release()
                    m.decoders.remove(dec)
                m.release_traces()
            # ---------------------------------------------------------------- per-position tests
            allx = [x for v in samples.values() for x in v]
            c1 = Counter(x[0] for x in allx).most_common(a.cond)
            oracle2 = {}
            for x1, _ in c1:
                oracle2[x1], _, tv = oracle(toks, [t0, x1])
                res["oracle_decode_vs_prefill"][f"pos2|{x1}"] = tv
            c12 = Counter(x[:2] for x in allx).most_common(1)[0][0]
            oracle3, _, tv = oracle(toks, [t0, *c12])
            res["oracle_decode_vs_prefill"]["pos3"] = tv
            print(cname, "oracle_decode_vs_prefill", json.dumps(res["oracle_decode_vs_prefill"]), flush=True)
            res["cond_x1"], res["cond_x12"] = [x for x, _ in c1], list(c12)
            for arm, xs in samples.items():
                r = test_counts(Counter(x[0] for x in xs), p1, rng=rng)
                res["arms"][arm]["pos1"] = r
                tests.append((cname, f"{arm}/pos1", r))
                print(cname, arm, "pos1", json.dumps(r), flush=True)
                for x1 in oracle2:
                    sub = Counter(x[1] for x in xs if x[0] == x1)
                    if sum(sub.values()) >= a.min_cond:
                        r = test_counts(sub, oracle2[x1], rng=rng)
                        res["arms"][arm][f"pos2|{x1}"] = r
                        tests.append((cname, f"{arm}/pos2|{x1}", r))
                        print(cname, arm, f"pos2|{x1}", json.dumps(r), flush=True)
                sub = Counter(x[2] for x in xs if x[:2] == c12)
                if sum(sub.values()) >= a.min_cond:
                    r = test_counts(sub, oracle3, rng=rng)
                    res["arms"][arm]["pos3|x12"] = r
                    tests.append((cname, f"{arm}/pos3|x12", r))
                    print(cname, arm, "pos3", json.dumps(r), flush=True)
            out["contexts"][cname] = res
    finally:
        R.close_mesh(mesh)
    if a.save_rows:
        torch.save(saved_rows, a.save_rows)
    thr = 0.01 / max(1, 2 * len(tests))  # two p-values per test
    fails = [(c, n) for c, n, r in tests if min(r["p_chi2"], r["p_tv"]) < thr]
    mirror_bad = sum(r.get("first", {}).get("mirror_mismatch", 0) for r in out["contexts"].values())
    nondet = [(c, arm) for c, r in out["contexts"].items() for arm, v in r.get("arms", {}).items()
              if not v["restore_deterministic"]]
    out["gate"] = {"tests": len(tests), "p_threshold": thr, "fails": fails, "mirror_mismatch": mirror_bad,
                   "nondeterministic": nondet, "min_p": min(min(r["p_chi2"], r["p_tv"]) for _, _, r in tests) if tests else None,
                   "ok": not fails and not mirror_bad and not nondet}
    out["wall_s"], out["load_end"] = time.time() - t_all, load_avg()
    json.dump(out, open(a.out, "w"), indent=1)
    print("gate", json.dumps(out["gate"]), flush=True)
    raise SystemExit(0 if out["gate"]["ok"] else 1)


if __name__ == "__main__":
    main()
