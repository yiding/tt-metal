# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N43 accuracy on ASSISTANT rows past 2048 keys, scored against the CPU oracle (tools/n43_oracle.py's corpus and
hiddens): teacher-forced traced decode with the DSA attention arms `chain` (NC95_DSA_FUSED_ATTN=0) and `fused` (1).
N52 (--switch rt): the arms are instead NC95_DSA_RT_WIDTH 0 (`chain`: the dense path at <= 2048 keys) and 2 (`fused`:
the select path at every length), for reply rows below 2048 keys (an oracle dir whose corpus rows end below 2048).

A pass is R:seq[@n]: every assistant span of the sequence (only its last n rows with @n) decoded R teacher tokens per
step (1 = the plain step's programs, 3 = the depth-2 verify's). The tokens before a span are prefilled (the user turns
between two replies too, as a continuation), so prefill is the same code in both arms and only reply rows are decoded.
A span's last (n mod R) rows are left out. The logits are the production head's (fp32 readback).

Scores (on the host, after the cards are released), per pass, per R and by depth: KL(oracle || arm), its paired ratio
fused / chain with a 95% block-bootstrap CI (blocks of 32 consecutive rows, never across sequences), reply NLL, top-1
agreement with the oracle, KL(chain || fused).

    run_py.sh n43_tf_rows --dir <val>/oracle --passes 3:long 3:ifb93@3456 1:long --out x.json --logits x_logits.pt
    python n43_tf_rows.py --score --dir <val>/oracle --out x.json --logits x_logits.pt      # after it, no cards
"""

import argparse
import json
import os
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg

ARMS = ("chain", "fused")
BLOCK = 32


def plan(spans, R, tail=0):
    """[(prefill_to, [step start positions])] for the assistant spans [(r0, r1)): rows r0..r1-1, R per step"""
    spans = [tuple(s) for s in spans]
    if tail:
        out, left = [], tail
        for a, b in reversed(spans):
            if left <= 0:
                break
            a = max(a, b - left)
            left -= b - a
            out.append((a, b))
        spans = out[::-1]
    return [(a, list(range(a, b - R + 1, R))) for a, b in spans if b - a >= R]


def parse_pass(s):
    r, q = s.split(":")
    q, _, n = q.partition("@")
    return int(r), q, int(n or 0)


def blocks_of(rows):
    """block index per row: runs of BLOCK rows of one pass"""
    return [i // BLOCK for i in range(rows)]


def paired(x, y, blk, reps=4000):
    """x, y float64 [n]; blk int64 [n]: sum(y) / sum(x) and mean(y - x) with 95% block-bootstrap CIs"""
    n = int(blk.max()) + 1
    z = lambda v: torch.zeros(n, dtype=torch.float64).index_add_(0, blk, v)  # noqa: E731
    bx, by, bn = z(x), z(y), z(torch.ones_like(x))
    i = torch.randint(0, n, (reps, n), generator=torch.Generator().manual_seed(0))
    sx, sy, sn = bx[i].sum(1), by[i].sum(1), bn[i].sum(1)
    q = lambda t: [float(t.quantile(0.025)), float(t.quantile(0.975))]  # noqa: E731
    return {"ratio": float(y.sum() / x.sum()), "ratio_ci95": q(sy / sx), "diff": float((y - x).mean()),
            "diff_ci95": q((sy - sx) / sn)}


def score_rows(ref_h, head, lg, tgt):
    """per-row metrics of one arm's logits lg [n, V] against the oracle hidden ref_h [n, D]"""
    out = {k: [] for k in ("kl", "nll", "top1", "ref_nll")}
    for i in range(0, lg.shape[0], 256):
        ref = (ref_h[i:i + 256].float() @ head.t()).log_softmax(-1)
        lp, t = lg[i:i + 256].float().log_softmax(-1), tgt[i:i + 256, None]
        out["kl"].append((ref.exp() * (ref - lp)).sum(-1))
        out["nll"].append(-lp.gather(1, t)[:, 0])
        out["ref_nll"].append(-ref.gather(1, t)[:, 0])
        out["top1"].append((lp.argmax(-1) == ref.argmax(-1)).float())
    return {k: torch.cat(v).double() for k, v in out.items()}


def cross_kl(a, b):
    return torch.cat([(p.exp() * (p - q)).sum(-1) for p, q in
                      ((a[i:i + 256].float().log_softmax(-1), b[i:i + 256].float().log_softmax(-1))
                       for i in range(0, a.shape[0], 256))]).double()


def summary(parts):
    """parts: [{"pos", "chain": metrics, "fused": metrics, "cross"}] of passes pooled row by row"""
    off, blk = 0, []
    for p in parts:
        b = torch.tensor(blocks_of(len(p["pos"])))
        blk.append(b + off)
        off += int(b.max()) + 1
    blk = torch.cat(blk)
    m = {a: {k: torch.cat([p[a][k] for p in parts]) for k in ("kl", "nll", "top1", "ref_nll")} for a in ARMS}
    cross = torch.cat([p["cross"] for p in parts])
    out = {"rows": len(blk), "oracle_nll": float(m["chain"]["ref_nll"].mean()), "kl_chain_fused": float(cross.mean()),
           "kl_chain_fused_max": float(cross.max())}
    for k in ("kl", "nll", "top1"):
        r = paired(m["chain"][k], m["fused"][k], blk)
        out[k] = {"chain": float(m["chain"][k].mean()), "fused": float(m["fused"][k].mean()), "diff": r["diff"],
                  "diff_ci95": r["diff_ci95"]}
        if k == "kl":
            out[k].update({"ratio": r["ratio"], "ratio_ci95": r["ratio_ci95"],
                           "max": [float(m[a]["kl"].max()) for a in ARMS]})
    return out


def switch_checks(runs, stats, again, switch="fused"):
    """Did the arm switch do what it says? runs {(pass, arm): (pos, logits)}, arms chain, fused and `again` (the chain
    after the fused arm, passes `again`); stats {arm: {"fused_calls", "chain_calls", "new_programs", "replays"}}.
    - only the chain's gather runs in the chain arms, only the fused attention in the fused arm, each arm replays traces;
    - the fused arm compiles new programs, the repeated chain none;
    - no row of the fused arm is bitwise the chain's; every row of the repeated chain is."""
    c, f = stats["chain"], stats["fused"]
    if switch == "rt":  # N52: arm chain = RT_WIDTH 0 (dense only below 2048 keys), fused = RT_WIDTH 2 (the select path)
        out = {"chain_dense_only": c["chain_calls"] == 0 and c["fused_calls"] == 0,
               "fused_select": f["fused_calls"] > 0 or f["chain_calls"] > 0}
    else:
        out = {"chain_only_chain": c["chain_calls"] > 0 and c["fused_calls"] == 0,
               "fused_only_fused": f["fused_calls"] > 0 and f["chain_calls"] == 0}
    out.update({
           "fused_new_programs": f["new_programs"] > 0,
           "replayed": all(v["replays"] > 0 for v in stats.values())})
    same = {p: int((runs[(p, "chain")][1] == runs[(p, "fused")][1]).all(-1).sum()) for p, a in runs if a == "chain"}
    out["fused_differs"] = not any(same.values())
    if again:
        g = stats["again"]
        out["again_only_chain"] = (g["chain_calls"] == 0 if switch == "rt" else g["chain_calls"] > 0) and g["fused_calls"] == 0
        out["again_no_new_programs"] = g["new_programs"] == 0
        out["again_bitwise"] = all(runs[(p, "again")][0] == runs[(p, "chain")][0]
                                   and torch.equal(runs[(p, "again")][1], runs[(p, "chain")][1]) for p in again)
    return {"ok": all(out.values()), **out, "rows_equal_chain_fused": same}


def sim_topk(ttnn, RT, mesh, DS, rows):
    """Simulator only: topk_large_indices does not run on ttsim. With at most 2048 causal keys (this check's positions)
    the selection is every causal key, so the stand-in returns a copy of a device buffer that `set_pos` fills before each
    step (a device op, so it can sit in a trace). Returns set_pos(R, pos0)."""
    k = DS.TOPK
    buf = {r: RT.upload(mesh, torch.zeros(1, 1, r, k, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT)
           for r in rows}
    DS.topk = lambda scores, bound: ttnn.clone(buf[int(tuple(scores.shape)[-2])])

    def set_pos(r, pos0):
        n = torch.arange(pos0 + 1, pos0 + 1 + r).view(-1, 1)
        assert int(n.max()) <= k
        i = torch.arange(k).view(1, -1).expand(r, k)
        i = torch.where(i < n, i, torch.tensor(-1)).to(torch.int32).view(1, 1, r, k).contiguous()  # -1: the sentinel
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(i, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                                                        mesh_mapper=ttnn.ReplicateTensorToMesh(mesh)), buf[r])

    return set_pos


def score(runs, C, hdir, head):
    """runs {(pass, arm): (positions, logits [n, V])} -> the result tables"""
    res, parts = {"passes": {}}, {}
    for ps in dict.fromkeys(p for p, _ in runs):
        R, seq, _ = parse_pass(ps)
        pos, L = runs[(ps, "chain")]
        assert pos == runs[(ps, "fused")][0]
        i = torch.tensor(pos)
        h = torch.load(os.path.join(hdir, f"{seq}.pt"), mmap=True)[i]
        tgt = torch.tensor(C[seq]["tokens"])[i + 1]
        p = {a: score_rows(h, head, runs[(ps, a)][1], tgt) for a in ARMS}
        p.update({"pos": pos, "cross": cross_kl(L, runs[(ps, "fused")][1])})
        parts[ps] = p
        res["passes"][ps] = summary([p])
        res["passes"][ps]["depth"] = [pos[0], pos[-1]]
    for R in sorted({parse_pass(p)[0] for p in parts}):
        ks = [p for p in parts if parse_pass(p)[0] == R]
        res[f"rows{R}"] = summary([parts[p] for p in ks])
    both = {}
    for p in parts:  # the same rows in both row forms: how far the row form alone moves the chain
        R, seq, _ = parse_pass(p)
        both.setdefault(seq, {})[R] = parts[p]
    for seq, d in both.items():
        if 1 in d and len(d) > 1:
            R = max(d)
            a, b = ({q: j for j, q in enumerate(d[r]["pos"])} for r in (1, R))
            c = sorted(set(a) & set(b))
            ia, ib = torch.tensor([a[q] for q in c]), torch.tensor([b[q] for q in c])
            res.setdefault("row_form", {})[seq] = {
                "rows": len(c), **{f"{arm}_rows{R}_over_rows1": paired(d[1][arm]["kl"][ia], d[R][arm]["kl"][ib],
                                                                       torch.tensor(blocks_of(len(c)))) for arm in ARMS}}
    rows = {p: {"pos": v["pos"], "cross": v["cross"].tolist(),
                **{a: {k: t.tolist() for k, t in v[a].items()} for a in ARMS}} for p, v in parts.items()}
    return res, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="n43_oracle.py's output directory")
    ap.add_argument("--passes", nargs="+", default=[])
    ap.add_argument("--again", nargs="*", default=[], help="passes repeated on the chain after the fused arm (bitwise)")
    ap.add_argument("--max-ctx", type=int, default=0)
    ap.add_argument("--switch", choices=["fused", "rt"], default="fused",
                    help="the arms: NC95_DSA_FUSED_ATTN 0 / 1 (N43), or NC95_DSA_RT_WIDTH 0 / 2 (N52, rows < 2048 keys)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--blocks", type=int, nargs="*", help="block subset (simulator check of the tool only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--logits", required=True, help="the arms' fp32 logits (0.5 MB per row): written by the card run")
    ap.add_argument("--score", action="store_true", help="only score --logits into --out (host only, after the card run)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    C = {c["id"]: c for c in json.load(open(f"{a.dir}/corpus.json"))}
    if a.score:
        return finish(a, C)
    assert set(a.again) <= set(a.passes)
    P = [parse_pass(p) for p in a.passes]
    for _, seq, _ in P:
        assert os.path.exists(f"{a.dir}/{seq}.pt"), f"no oracle hidden for {seq}"
    max_ctx = a.max_ctx or (max(len(C[s]["tokens"]) for _, s, _ in P) + 1023) // 1024 * 1024
    out = {"args": vars(a), "max_ctx": max_ctx, "load_start": load_avg(), "wall": {}, "ok": False}
    t_all = time.time()
    from models.demos.blackhole.nc95.tt import runtime as RT

    mesh = RT.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt import dsa as D
    from models.demos.blackhole.nc95.tt.decode import Decoder, step_bucket
    from models.demos.blackhole.nc95.tt.fused import dsa_select, sparse_attend
    from models.demos.blackhole.nc95.tt.model import NC95Device
    from models.demos.blackhole.nc95.tt.sampling import SamplingParams

    set_pos = [None]

    class TFDecoder(Decoder):
        """Decoder whose step returns the fp32 head logits of its rows (the host-draw kind, without the draw)"""

        def _token(self, o, kind, params, pos0):
            return RT.to_host(o, self.m.mesh, dim=-1).reshape(-1, self.m.d.vocab)[: self.rows].float().clone()

        def step(self, tokens, pos0, params=None):
            if set_pos[0]:
                set_pos[0](self.rows, pos0)
            n["replays"] += any(k[0] == step_bucket(pos0 + self.rows, self.smax) for k in self.traces)  # keys (Sp, "h")
            return super().step(tokens, pos0, params)

    HOST = SamplingParams(temperature=1.0, top_p=0.5, seed=0)  # top_p < 1: kind "h"
    n = {"fused_calls": 0, "chain_calls": 0, "replays": 0}

    def count(mod, name, key):
        fn = getattr(mod, name)

        def f(*args, **kw):
            n[key] += 1
            return fn(*args, **kw)

        setattr(mod, name, f)

    count(sparse_attend, "attend", "fused_calls")
    count(dsa_select, "gather_packed", "chain_calls")
    stats = {}
    runs = {}
    try:
        m = NC95Device(mesh, max_ctx=max_ctx, load_mtp=False, blocks=a.blocks, load_head=True)
        st = m.new_state(mtp=False)
        rmax = max(r for r, _, _ in P)
        if rmax > 1:
            for bi, L in m.layers.items():
                if L["kind"] == "gdp":
                    L["mixer"].alloc_verify(st["layers"][bi], rmax)
        dec = {r: TFDecoder(m, st, rows=r) for r in sorted({r for r, _, _ in P})}
        assert set(dec) <= {1, rmax}, "one verify row count per run (the GDP snapshot buffers)"
        out["open_s"] = round(time.time() - t_all, 1)
        print("open", out["open_s"], flush=True)
        if mesh.nc95_mode == "sim":
            set_pos[0] = sim_topk(ttnn, RT, mesh, dsa_select, dec)
        for arm in (*ARMS, "again") if a.again else ARMS:
            m.release_traces()
            if a.switch == "rt":
                D.RT_WIDTH = 2 if arm == "fused" else 0
            else:
                D.FUSED_ATTN = arm == "fused"
            n.update(dict.fromkeys(n, 0))
            e0 = int(mesh.num_program_cache_entries())
            for ps, (r, seq, tail) in zip(a.passes, P):
                if arm == "again" and ps not in a.again:
                    continue
                tb, toks, pos, lg, pre = time.time(), C[seq]["tokens"], [], [], 0.0
                m.reset_state(st)
                for a0, steps in plan(C[seq]["rows"], r, tail):
                    tp = time.time()
                    m.prefill(toks[:a0], st)
                    pre += time.time() - tp
                    for p in steps:
                        lg.append(dec[r].step(toks[p:p + r], p, params=HOST))
                        pos += range(p, p + r)
                    st["pos"] = steps[-1] + r
                lg = torch.cat(lg)
                assert lg.shape[0] == len(pos) and bool(torch.isfinite(lg).all()), (ps, arm, "non-finite logits")
                runs[(ps, arm)] = (pos, lg)
                out["wall"][f"{ps} {arm}"] = {"s": round(time.time() - tb, 1), "prefill_s": round(pre, 1),
                                              "steps": len(pos) // r}
                print(ps, arm, json.dumps(out["wall"][f"{ps} {arm}"]), flush=True)
            stats[arm] = {**n, "new_programs": int(mesh.num_program_cache_entries()) - e0}
            print(arm, json.dumps(stats[arm]), flush=True)
    finally:
        RT.close_mesh(mesh)
    out["card_s"] = round(time.time() - t_all, 1)
    out["load_cards_end"] = load_avg()
    torch.save(runs, a.logits)
    out["arms"], out["switch"] = stats, switch_checks(runs, stats, a.again, a.switch)
    out["ok"] = out["switch"]["ok"]
    print("switch", json.dumps(out["switch"]), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)
    print("card part done", out["card_s"], "s", flush=True)
    return 0 if out["ok"] else 1


def finish(a, C):
    """--score: the host half (no cards), so the card lock is not held while scoring"""
    from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint

    out = json.load(open(a.out))
    res, rows = score(torch.load(a.logits, mmap=True), C, a.dir, Checkpoint().f32("output.weight"))
    out.update(res)
    out["load_score_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)
    json.dump(rows, open(a.out.replace(".json", "_rows.json"), "w"))
    for k in [k for k in out if k.startswith("rows")]:
        print(k, json.dumps(out[k]), flush=True)
    for k, v in out["passes"].items():
        print(k, json.dumps(v), flush=True)
    print("row_form", json.dumps(out.get("row_form")), flush=True)


if __name__ == "__main__":
    sys.exit(main())
