# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N52 mode 2 paired drafts check: did NC95_DSA_RT_WIDTH=2 (the select path at every length) move the drafter's
expected acceptance below 2048 keys, and on which side (the target's law p, or the drafter's law q)?

Teacher forcing on fixed token sequences (an n43_oracle corpus whose reply rows end below 2048 keys; the same tokens
and positions in every arm). Per sequence: prefill up to the first reply row (mtp=True; the drafter row before it is
rewritten with the teacher token, model.mtp_row), then steps of the production depth-2 units, all rows "accepted":
  V  verify rows toks[p..p+2] at p..p+2 (forward_x, the 3-row programs; Hv <- h)      -> p laws for tokens p+1..p+3
  D  draft rows emb(toks[p+1..p+3]) with Hv at p..p+2 (mtp_x; row 2 -> Hc as _draft) -> q1 laws for tokens p+2..p+4
  C  chain emb(toks[p+4]) with Hc at p+3, bucket base = the verify's (as _chain_from)  -> q2 law for token p+5
(the next step's D rewrites the drafter row p+3 the chain wrote, as after a fully accepted production step).
Logits = the production head (ops.linear(h, head) fp32, head_pair's); law = sampling.exact_probs at T 1.0 / top_p 1.0 /
min_p 0.005 (the support: logits >= max + ln(min_p)), stored sparse.

Arms (one process, D.RT_WIDTH set per unit; keys differ: dense buckets <= 2048 vs smax): "vd" = the verify's and the
drafter's width, 00 (rt0), 22 (rt2), 02 (drafter only rt2), 20 (target only rt2). p of 00 and 02 must be bitwise
equal (same programs), and of 20 and 22.

Scores (host, --score after the card run): alpha_k[x] = sum min(p[x], q_k[x]) for the token at x (the expected
acceptance of draft k given the drafts before it were accepted), per key count bin (1-256, 257-512, 513-1024,
1025-2048: keys of the drafter row = its position + 1), paired differences with 95% block-bootstrap CIs (blocks of 32
positions of one sequence):
  total   alpha(p22, q22) - alpha(p00, q00)
  q-side  alpha(p00, q22) - alpha(p00, q00)   (p fixed at rt0, q from rt2)
  p-side  alpha(p22, q00) - alpha(p00, q00)   (q fixed at rt0, p from rt2)
  q split alpha(p00, q02) - alpha(p00, q00)   (the drafter's own attention only)
          alpha(p00, q20) - alpha(p00, q00)   (through the target hidden Hv only)
and the implied tokens/step 1 + a1 + a1*a2 (both drafts) per arm.

Traces go through the model's tracer (tt/segments.tracer: with the cache off exactly begin / end_trace_capture,
execute_trace(blocking=False) and release_trace on cq 0, as before; with NC95_EXPERT_CACHE on, segmented captures
whose cuts the cache path services: N38's paired off / on acceptance check, one process per arm, scored on the host
by joining the two --laws files).

Arm proof (card part, exit 1): per arm and unit, the select path ran (sparse_attend.attend / dsa_select.gather_packed
calls at eager / capture) iff that unit's width is 2, and the unit's key class is smax (rt2) or a dense bucket (rt0).

    run_py.sh n52_draft_pairs --dir <val>/oracle_short --seqs ifb195 ifb93 ifb204 --max-ctx 4096 --out x.json --laws x.pt
    python n52_draft_pairs.py --score --out x.json --laws x.pt          # after it, no cards
"""

import argparse
import json
import math
import os
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg

ARMS = ("00", "22", "02", "20")
BINS = ((1, 256), (257, 512), (513, 1024), (1025, 2048))
BLOCK = 32
MIN_P = 0.005
R = 3  # depth 2


# ------------------------------------------------------------------------------------------- laws (host)
def support(lg: torch.Tensor, min_p: float = MIN_P):
    """lg fp32 [n, V] -> per row (token ids int32, logits fp32) of the min_p support (T 1.0, top_p 1.0)"""
    out = []
    mx = lg.max(-1, keepdim=True).values
    keep = lg >= mx + math.log(min_p)
    for i in range(lg.shape[0]):
        ix = keep[i].nonzero()[:, 0]
        out.append((ix.to(torch.int32), lg[i, ix].float().clone()))
    return out


def law(sup) -> dict:
    """(ids, logits) -> {token: prob} float64 (sampling.exact_probs at T 1 / min_p / top_p 1: softmax over the support)"""
    ix, l = sup
    p = torch.softmax(l.double(), -1)
    return dict(zip(ix.tolist(), p.tolist()))


def overlap(p: dict, q: dict) -> float:
    """sum_x min(p(x), q(x)): the expected acceptance of a draft drawn from q under rejection sampling against p"""
    return float(sum(min(v, q[k]) for k, v in p.items() if k in q))


def plan(rows, n_tok: int):
    """the step starts p of a reply span [r0, r1): p = r0, r0+3, .. while the chain's target token p+5 exists and the
    drafter rows stay inside the span (p+3 < r1)"""
    out = []
    for r0, r1 in rows:
        p = r0
        while p + 3 < r1 and p + 5 < n_tok:
            out.append(p)
            p += R
    return out


def tables(steps):
    """steps [(p, P [3 supports], Q1 [3 supports], Q2 support)] of one arm -> {"p" / "q1" / "q2": {token x: law}}"""
    t = {"p": {}, "q1": {}, "q2": {}}
    for p, P, Q1, Q2 in steps:
        for i in range(R):
            t["p"][p + 1 + i] = law(P[i])
            t["q1"][p + 2 + i] = law(Q1[i])
        t["q2"][p + 5] = law(Q2)
    return t


def paired_diff(x, y, blk, reps=4000):
    """mean(y - x) with a 95% block-bootstrap CI (blocks blk int64 [n])"""
    n = int(blk.max()) + 1
    z = lambda v: torch.zeros(n, dtype=torch.float64).index_add_(0, blk, v)  # noqa: E731
    bx, by, bn = z(x), z(y), z(torch.ones_like(x))
    i = torch.randint(0, n, (reps, n), generator=torch.Generator().manual_seed(0))
    d = (by[i].sum(1) - bx[i].sum(1)) / bn[i].sum(1)
    return {"n": len(x), "base": float(x.mean()), "diff": float((y - x).mean()),
            "ci95": [float(d.quantile(0.025)), float(d.quantile(0.975))]}


COMBOS = {  # name: ((p arm, q arm), (p arm, q arm)) -> alpha(second) - alpha(first)
    "total": (("00", "00"), ("22", "22")),
    "q_side": (("00", "00"), ("00", "22")),
    "p_side": (("00", "00"), ("22", "00")),
    "q_drafter_attn": (("00", "00"), ("00", "02")),
    "q_target_hidden": (("00", "00"), ("00", "20")),
}


def score(runs):
    """runs {seq: {arm: tables}} -> the result dict"""
    res = {"bitwise_p": {}, "drafts": {}}
    for seq, arms in runs.items():
        res["bitwise_p"][seq] = {f"{a}={b}": all(arms[a]["p"][x] == arms[b]["p"][x] for x in arms[a]["p"])
                                 for a, b in (("00", "02"), ("22", "20")) if a in arms and b in arms}
    for k in ("q1", "q2"):
        rows = {name: ([], []) for name in COMBOS}
        alpha = {a: [] for a in ARMS}
        pos, blk, off = [], [], 0
        for seq, arms in runs.items():
            xs = sorted(x for x in arms["00"][k] if x in arms["00"]["p"])
            for a in ARMS:
                if a in arms:
                    alpha[a] += [overlap(arms[a]["p"][x], arms[a][k][x]) for x in xs]
            for name, ((pa, qa), (pb, qb)) in COMBOS.items():
                if all(v in arms for v in (pa, qa, pb, qb)):
                    rows[name][0].extend(overlap(arms[pa]["p"][x], arms[qa][k][x]) for x in xs)
                    rows[name][1].extend(overlap(arms[pb]["p"][x], arms[qb][k][x]) for x in xs)
            pos += [x - 2 for x in xs]  # the drafter row of token x: x - 2 (draft row p+i -> p+2+i; chain p+3 -> p+5)
            b = torch.tensor([i // BLOCK for i in range(len(xs))], dtype=torch.int64)
            blk.append(b + off)
            off += int(b.max()) + 1 if len(xs) else 0
        blk = torch.cat(blk)
        keys = torch.tensor(pos) + 1
        out = {"positions": len(pos), "alpha": {a: float(torch.tensor(v).double().mean()) for a, v in alpha.items() if v}}
        for name, (x, y) in rows.items():
            if not x:
                continue
            x, y = torch.tensor(x, dtype=torch.float64), torch.tensor(y, dtype=torch.float64)
            ent = {"all": paired_diff(x, y, blk)}
            for lo, hi in BINS:
                sel = (keys >= lo) & (keys <= hi)
                if int(sel.sum()) >= 2 * BLOCK:
                    _, bb = torch.unique(blk[sel], return_inverse=True)
                    ent[f"{lo}-{hi}"] = paired_diff(x[sel], y[sel], bb)
            out[name] = ent
        res["drafts"][k] = out
    a1, a2 = res["drafts"]["q1"]["alpha"], res["drafts"]["q2"]["alpha"]
    res["implied_tokens_per_step"] = {a: 1 + a1[a] + a1[a] * a2[a] for a in a1 if a in a2}
    if "00" in res["implied_tokens_per_step"] and "22" in res["implied_tokens_per_step"]:
        t = res["implied_tokens_per_step"]
        res["implied_change_pct"] = 100 * (t["22"] / t["00"] - 1)
    return res


# ------------------------------------------------------------------------------------------- card part
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", help="n43_oracle.py's output directory (corpus.json: tokens, reply rows)")
    ap.add_argument("--seqs", nargs="+", default=["ifb195", "ifb93", "ifb204"])
    ap.add_argument("--arms", nargs="+", default=list(ARMS))
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--max-steps", type=int, default=0, help="steps per sequence (0: all; simulator check of the tool)")
    ap.add_argument("--blocks", type=int, nargs="*", help="block subset (simulator check of the tool only)")
    ap.add_argument("--trace-mb", type=int, default=64)
    ap.add_argument("--out", required=True)
    ap.add_argument("--laws", required=True, help="the arms' sparse laws (card run writes, --score reads)")
    ap.add_argument("--score", action="store_true", help="only score --laws into --out (host only)")
    a = ap.parse_args()
    if a.score:
        out = json.load(open(a.out)) if os.path.exists(a.out) else {}
        raw = torch.load(a.laws)
        runs = {s: {arm: tables(st) for arm, st in v.items()} for s, v in raw.items()}
        out.update(score(runs))
        out["load_score_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        print(json.dumps({k: out[k] for k in ("bitwise_p", "implied_tokens_per_step", "implied_change_pct") if k in out}))
        for k, v in out["drafts"].items():
            for name, ent in v.items():
                print(k, name, json.dumps(ent))
        return 0
    assert a.max_ctx > 2048, "mode 2 needs smax > 2048 (step_bucket keeps the dense buckets otherwise)"
    C = {c["id"]: c for c in json.load(open(f"{a.dir}/corpus.json"))}
    out = {"args": vars(a), "load_start": load_avg(), "wall": {}, "ok": False}
    t_all = time.time()
    from models.demos.blackhole.nc95.tt import runtime as RT

    mesh = RT.open_mesh(2, trace_region_size=a.trace_mb << 20)
    import ttnn

    from models.demos.blackhole.nc95.tools.n43_tf_rows import sim_topk
    from models.demos.blackhole.nc95.tt import dsa as D
    from models.demos.blackhole.nc95.tt.decode import DRAM, StepInputs, step_bucket
    from models.demos.blackhole.nc95.tt.fused import dsa_select, sparse_attend
    from models.demos.blackhole.nc95.tt import segments as SG
    from models.demos.blackhole.nc95.tt.model import NC95Device

    n = {"select": 0}

    def count(mod, name):
        fn = getattr(mod, name)

        def f(*args, **kw):
            n["select"] += 1
            return fn(*args, **kw)

        setattr(mod, name, f)

    count(sparse_attend, "attend")
    count(dsa_select, "gather_packed")
    raw, proof = {}, {}
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, load_mtp=True, blocks=a.blocks, load_head=True)
        st = m.new_state(mtp=True)
        for bi, L in m.layers.items():
            if L["kind"] == "gdp":
                L["mixer"].alloc_verify(st["layers"][bi], R)
        rep = ttnn.ReplicateTensorToMesh(mesh)
        vin, din, cin = StepInputs(m, R), StepInputs(m, R), StepInputs(m, 1)
        din.share_pos(vin)  # the draft rows sit at the verify's positions (SpecDecoder, device accept)
        z = lambda shape: ttnn.from_torch(torch.zeros(shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,  # noqa: E731
                                          device=mesh, mesh_mapper=rep, memory_config=DRAM)
        Hv, Hc = z((1, 1, R, m.d.dim)), z((1, 1, 1, m.d.dim))
        oh = torch.zeros(1, 1, R, 1)
        oh[0, 0, R - 1, 0] = 1.0  # row a = R - 1 (all accepted) -> Hc
        onehot = ttnn.from_torch(oh, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=rep,
                                 memory_config=DRAM)
        smax = m.mtp["dsa"].smax(st["mtp"])  # (N54: a paged state's lane rows)
        key_ar = m.key_arange(smax)
        head = lambda h: m.ops.linear(h, m.W["head"], dtype=ttnn.float32)  # noqa: E731

        def unit_v(Sp):
            h = m.forward_x(vin.x, st, vin.devpos(key_ar, Sp))
            ttnn.copy(h, Hv)
            return head(h)

        def unit_d(Sp):
            g = m.mtp_x(din.x, Hv, st, din.devpos(key_ar, Sp))
            sel = ttnn.sum(ttnn.multiply(ttnn.typecast(g, ttnn.float32), onehot), dim=2, keepdim=True)
            ttnn.copy(ttnn.typecast(sel, ttnn.bfloat16), Hc)
            return head(g)

        def unit_c(Sp):
            g = m.mtp_x(cin.x, Hc, st, cin.devpos(key_ar, Sp, base=(vin.pos_f, R)))
            return head(g)

        traces, warm = {}, [False]  # warm: every unit ran eagerly since the last release (SpecDecoder.warm)
        set_pos = [None]
        if mesh.nc95_mode == "sim":
            set_pos[0] = sim_topk(ttnn, RT, mesh, dsa_select, (R, 1))

        def run(name, fn, Sp, w, arm_stats):
            """one unit at width w: eager the first time (counting select calls), then captured; returns logits"""
            D.RT_WIDTH = w
            key = (name, w, Sp)
            if key in traces:
                tid, o = traces[key]
                SG.tracer(m).replay(tid)
                return RT.to_host(o, mesh, dim=-1).reshape(-1, m.d.vocab)  # read before any other unit replays
            n["select"] = 0
            o = fn(Sp)
            lg = RT.to_host(o, mesh, dim=-1).reshape(-1, m.d.vocab)
            ttnn.deallocate(o)
            arm_stats.setdefault(name, []).append({"Sp": Sp, "select_calls": n["select"]})
            if not warm[0]:  # the first step after a release runs every unit eagerly; captures start with the next
                return lg
            traces[key] = SG.tracer(m).capture(lambda: fn(Sp), label=str(key))  # N38: segmented with the cache on
            return lg

        def release():
            for tid, _ in traces.values():
                SG.tracer(m).release(tid)
            traces.clear()
            warm[0] = False

        out["open_s"] = round(time.time() - t_all, 1)
        print("open", out["open_s"], flush=True)
        for seq in a.seqs:
            toks = [int(t) for t in C[seq]["tokens"]]
            starts = plan(C[seq]["rows"], len(toks))
            assert starts and starts[-1] + 5 < a.max_ctx
            if a.max_steps:
                starts = starts[: a.max_steps]
            raw[seq] = {}
            for arm in a.arms:
                wv, wd = int(arm[0]), int(arm[1])
                tb, pre = time.time(), time.time()
                release()
                D.RT_WIDTH = 0
                m.reset_state(st)
                P0 = starts[0]
                _, g_last = m.prefill(toks[:P0], st, mtp=True)
                ttnn.deallocate(m.mtp_row(st, P0 - 1, toks[P0], st["h_last"]))  # the drafter row P0-1 with the teacher token
                if g_last is not None:
                    ttnn.deallocate(g_last)
                pre = time.time() - pre
                stats, steps, cur = {}, [], None
                for i, p in enumerate(starts):
                    if i and p != starts[i - 1] + R:  # a new span: prefill the rows between (the user turn)
                        release()
                        D.RT_WIDTH = 0
                        st["pos"] = starts[i - 1] + R
                        _, g_last = m.prefill(toks[:p], st, mtp=True)
                        ttnn.deallocate(m.mtp_row(st, p - 1, toks[p], st["h_last"]))
                        if g_last is not None:
                            ttnn.deallocate(g_last)
                        cur = None
                    D.RT_WIDTH = wv
                    Spv = step_bucket(p + R, smax)
                    D.RT_WIDTH = wd
                    Spd = step_bucket(p + R, smax)
                    if (Spv, Spd) != cur:  # a new key class: no trace alive at the units' first (eager) runs
                        release()
                        cur = (Spv, Spd)
                    vin.set(m.emb[torch.tensor(toks[p:p + R])].float(), p)
                    din.set_x(m.emb[torch.tensor(toks[p + 1:p + 1 + R])].float())
                    cin.set(m.emb[torch.tensor([toks[p + 4]])].float(), p + R)
                    if set_pos[0]:
                        set_pos[0](R, p)
                    lv = run("V", unit_v, Spv, wv, stats)
                    ld = run("D", unit_d, Spd, wd, stats)
                    if set_pos[0]:
                        set_pos[0](1, p + R)
                    lc = run("C", unit_c, Spd, wd, stats)
                    assert bool(torch.isfinite(lv).all() and torch.isfinite(ld).all() and torch.isfinite(lc).all()), \
                        (seq, arm, p)
                    steps.append((p, support(lv[:R]), support(ld[:R]), support(lc[:1])[0]))
                    warm[0] = True
                st["pos"] = starts[-1] + R
                raw[seq][arm] = steps
                D.RT_WIDTH = 0
                pv = [s for u in ("V",) for s in stats.get(u, [])]
                pd = [s for u in ("D", "C") for s in stats.get(u, [])]
                ok_w = lambda ss, w: bool(ss) and all(  # noqa: E731
                    (s["select_calls"] > 0 and s["Sp"] == smax) if w == 2 else (s["select_calls"] == 0 and s["Sp"] <= 2048)
                    for s in ss)
                proof[f"{seq} {arm}"] = {"verify_width": ok_w(pv, wv), "drafter_width": ok_w(pd, wd)}
                out["wall"][f"{seq} {arm}"] = {"s": round(time.time() - tb, 1), "prefill_s": round(pre, 1),
                                               "steps": len(steps), "units": stats}
                print(seq, arm, json.dumps({k: v for k, v in out["wall"][f"{seq} {arm}"].items() if k != "units"}),
                      json.dumps(proof[f"{seq} {arm}"]), flush=True)
        release()
    finally:
        RT.close_mesh(mesh)
    out["card_s"] = round(time.time() - t_all, 1)
    out["load_cards_end"] = load_avg()
    torch.save(raw, a.laws)
    out["proof"] = proof
    out["ok"] = all(all(v.values()) for v in proof.values())
    json.dump(out, open(a.out, "w"), indent=1)
    print("card part done", out["card_s"], "s ok", out["ok"], flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
