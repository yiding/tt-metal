# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N13 B=2 gates on the card (one model load):

- tf:    per-lane teacher-forced decode at B=2 vs the same sequence at B=1 (eager forward_x on the lane states, rows 1
         (plain) and R = depth+1 (verify rows, snapshots on)); compares every final hidden row bitwise (bf16).
- smoke: two prompts through tt/lanes.LaneDriver (traced), MTP off and on, vs each prompt alone through the lane's
         B=1 decoder (traced); tokens per lane and per-lane acceptance.
- mem:   per-card DRAM after allocating the lane states (and at the end).

N54 S3b (3-4 packed lanes on the shared paged pool; NC95_KV_PAGED=1 with arm_run_s2.py's shared arm), --lanes 3 / 4
with --pair naming one prompt per lane:
- tf arms bK (K = 3, 4): the first K prompts as lanes 0..K-1 vs each alone at B=1, bitwise (as b2).
- smoke (MTP on only: a spec-off driver would hold 4 more lane states): the prompts through the packed LaneDriver with
  --max-new-each staggering the ends, so a live lane above the hole moves down (model.swap_lane_states) mid-reply;
  each prompt's tokens vs its B=1 run alone; every swap timed (synchronized) and listed.
- swap: the device swap itself on known contents: every lane prefilled with its prompt, the lane tensors read back,
  then a full swap (both lanes' tensors exchanged, the others untouched, table rows and positions exchanged), the swap
  back (all as before), and a one-way move onto an emptied lane (its tensors = the source's, the source's table row
  moved with it); compared bitwise on every card.
New arguments are left out of the output's args at their defaults (the R2 lanes.json comparison is unchanged).

    /data/tools/tt-hw -n nc95-n13 .../paged/hwguard.sh 3600 python models/demos/blackhole/nc95/tools/n13_lanes_gate.py \
        --prompts .../bench_prompts.json --out gate.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R


NEW_DEFAULTS = {"lanes": 2, "max_new_each": None, "smoke_off": None}


def arm_lanes(arm):
    """N54 S3b: the lanes of tf arm bK (K >= 3), else None"""
    if arm.startswith("b") and arm[1:].isdigit() and int(arm[1:]) >= 3:
        return int(arm[1:])
    return None


def out_args(a):
    """the run's args as before S3b at the new arguments' defaults (cmp.py compares every key against R2)"""
    return {k: v for k, v in vars(a).items() if k not in NEW_DEFAULTS or v != NEW_DEFAULTS[k]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pair", nargs="+", default=["long", "code"], help="one prompt per lane (2 at the default lanes)")
    ap.add_argument("--parts", nargs="*", default=["tf", "smoke"])
    ap.add_argument("--tf-steps", type=int, default=300, help="teacher-forced tokens per lane (per rows setting)")
    ap.add_argument("--tf-rows", type=int, nargs="*", default=[1, 3])
    ap.add_argument("--bisect-rows", type=int, default=1)
    ap.add_argument("--kl", type=int, default=1, help="paired KL / top-1 of non-bitwise TF rows (device head)")
    ap.add_argument("--tf-arms", nargs="*", default=["b1again", "lanes1", "b2", "b2same"])
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--trace-mb", type=int, default=R.TRACE_MB)
    # N54 S3b (left out of the output's args at these defaults: NEW_DEFAULTS)
    ap.add_argument("--lanes", type=int, default=2, help="lane states (3-4: packed lanes on the shared paged pool)")
    ap.add_argument("--max-new-each", type=int, nargs="+", default=None,
                    help="smoke: max_new per prompt (staggered ends make the packed driver move lanes)")
    ap.add_argument("--smoke-off", type=int, default=None, choices=[0, 1],
                    help="smoke with MTP off too (default: at 2 lanes only)")
    a = ap.parse_args()
    if a.lanes < 2 or len(a.pair) != a.lanes:
        ap.error(f"--pair names one prompt per lane: {len(a.pair)} prompts for --lanes {a.lanes}")
    for arm in a.tf_arms:
        k = arm_lanes(arm)
        if k is not None and k > a.lanes:
            ap.error(f"tf arm {arm} needs {k} lanes (--lanes {a.lanes})")
    if a.smoke_off is None:
        a.smoke_off = None if a.lanes == 2 else 0
    if a.lanes > 2 and "smoke" in a.parts and a.smoke_off:
        ap.error("--smoke-off: the spec-off driver's states do not fit beside 3-4 lanes on the pool")
    if a.max_new_each is not None and len(a.max_new_each) != a.lanes:
        ap.error(f"--max-new-each: one value per lane ({a.lanes})")
    if "swap" in a.parts and a.lanes < 3:
        ap.error("the swap part needs 3-4 lanes (packed lanes; a one-way move needs an emptied third lane)")
    P = {p["id"]: p for p in json.load(open(a.prompts))}
    reqs = [P[i] for i in a.pair]
    out = {"args": out_args(a), "load_start": load_avg()}
    t_all = time.time()
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import StepInputs, bucket
    from models.demos.blackhole.nc95.tt.lanes import LaneDriver, LaneInputs
    from models.demos.blackhole.nc95.tt.model import NC95Device

    def h_rows(h, T):
        return ttnn.to_torch(ttnn.get_device_tensors(h)[0]).reshape(-1, h.shape[-1])[:T].clone()

    try:
        from models.demos.blackhole.nc95.tt import paged

        if paged.PAGED and "smoke" in a.parts and a.lanes == 2:  # N54: the smoke's spec-off driver holds 2 more lane states
            NC95Device.paged_lanes = 4
        m = NC95Device(mesh, max_ctx=a.max_ctx, lanes=a.lanes)
        out["model_load_s"] = m.load_s
        drv = LaneDriver(m, spec=True)
        drv_off = None
        out["dram_after_alloc"] = R.dram_view(mesh)
        print("loaded", m.load_s, out["dram_after_alloc"], flush=True)
        st = drv.states
        smax = drv.smax
        key_ar = m.key_arange(smax)

        def tf_b1(seq, l, rows, n):
            """seq alone (B=1 StepInputs path) on lane l's state"""
            toks, Pl = seq
            m.reset_state(st[l])
            m.prefill(toks[:Pl], st[l], mtp=False)
            inp = StepInputs(m, rows)
            hs = []
            for p in range(Pl, Pl + n, rows):
                inp.set(m.emb[torch.tensor(toks[p : p + rows])].float(), p)
                h = m.forward_x(inp.x, st[l], inp.devpos(key_ar, bucket(p + rows, smax)))
                hs.append(h_rows(h, rows))
            return torch.cat(hs)

        def tf_lanes(seqs, rows, n):
            """seqs as lanes 0.. (len(seqs) lanes; 1 = the lanes code path without batching)"""
            B = len(seqs)
            for l, (toks, Pl) in enumerate(seqs):
                m.reset_state(st[l])
                m.prefill(toks[:Pl], st[l], mtp=False)
            li = LaneInputs(m, B, rows)
            got = [[] for _ in range(B)]
            for j in range(0, n, rows):
                ps = [s[1] + j for s in seqs]
                x = torch.cat([m.emb[torch.tensor(s[0][p : p + rows])].float() for s, p in zip(seqs, ps)])
                li.set(x, ps)
                h = m.forward_x(li.x, st[:B], li.lanepos(key_ar, tuple(bucket(p + rows, smax) for p in ps)))
                hh = h_rows(h, B * rows)
                for l in range(B):
                    got[l].append(hh[l * rows : (l + 1) * rows])
            return [torch.cat(g) for g in got]

        def logp(hrows):
            """host bf16 hidden rows -> fp32 log-softmax over the vocabulary (the device head)"""
            out_ = []
            for c0 in range(0, hrows.shape[0], 32):
                hc = hrows[c0 : c0 + 32]
                hd = ttnn.from_torch(hc.reshape(1, 1, -1, hc.shape[-1]), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                     device=mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh))
                out_.append(torch.log_softmax(m.logits(hd), dim=-1))
            return torch.cat(out_)

        def cmp(g, ref, **kw):
            eq = (g.view(torch.int16) == ref.view(torch.int16)).all(dim=-1)
            d = (g.float() - ref.float()).abs()
            if not bool(eq.all()) and a.kl:
                lr, lg = logp(ref), logp(g)
                kl = (lr.exp() * (lr - lg)).sum(-1)
                kw.update(top1_agree=float((lr.argmax(-1) == lg.argmax(-1)).float().mean()), kl_mean=float(kl.mean()),
                          kl_max=float(kl.max()))
            return dict(kw, rows_bitwise=int(eq.sum()), rows_total=int(eq.numel()),
                        first_diff_row=None if bool(eq.all()) else int((~eq).nonzero()[0, 0]),
                        max_abs=float(d.max()), max_abs_row0=float(d[0].max()),
                        top_ref=float(ref.float().abs().max()))

        if "tf" in a.parts:
            res = []
            for rows in a.tf_rows:
                seqs, ns = [], []
                for q in reqs:
                    toks = q["tokens"] + q.get("oracle_gen", [])
                    Pl = len(q["tokens"]) if q.get("oracle_gen") else len(q["tokens"]) - a.tf_steps  # else: the prompt tail
                    seqs.append((toks, Pl))
                    ns.append(min(a.tf_steps, len(toks) - Pl) // rows * rows)
                n = min(ns)
                nref = max([2] + [arm_lanes(x) or 0 for x in a.tf_arms])
                ref = [tf_b1(seqs[l], l, rows, n) for l in range(nref)]
                arms = {}
                for arm in a.tf_arms:
                    if arm == "b1again":  # B=1 again (other lane slot): run-to-run / history floor
                        arms[arm] = [tf_b1(seqs[1], 0, rows, n), tf_b1(seqs[0], 1, rows, n)][::-1]
                    elif arm == "lanes1":  # each seq alone through the lanes path (B=1 list)
                        arms[arm] = [tf_lanes([seqs[0]], rows, n)[0], None]
                    elif arm == "b2":
                        arms[arm] = tf_lanes(seqs[:2], rows, n)
                    elif arm == "b2same":  # seq 0 in both lanes
                        arms[arm] = tf_lanes([seqs[0], seqs[0]], rows, n)
                    elif arm_lanes(arm):  # N54 S3b: bK, the first K prompts as lanes 0..K-1
                        arms[arm] = tf_lanes(seqs[: arm_lanes(arm)], rows, n)
                for arm, gs in arms.items():
                    for l, g in enumerate(gs):
                        if g is None:
                            continue
                        rl = 0 if arm == "b2same" else l
                        r = cmp(g, ref[rl], arm=arm, rows=rows, lane=l, id=a.pair[rl], P=seqs[rl][1], tokens=n)
                        res.append(r)
                        print("tf", r, flush=True)
            out["tf"] = res

        if "bisect" in a.parts:  # first decode step (bisect_rows rows): per-block outputs, B=1 per seq vs B=2 [seq0, seq1]
            R_ = a.bisect_rows
            seqs = [(q["tokens"] + q.get("oracle_gen", []), len(q["tokens"])) for q in reqs]
            caps = {}
            from models.demos.blackhole.nc95.tt import gdp as G

            rec, orig_call = {}, G.GDPLayer.__call__
            orig_run = G.gdp_step.run

            def h2t(t):
                return ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float().reshape(-1, t.shape[-1]).clone()

            def rec_call(self, x, st_, *args, **kw):
                rec.setdefault("x", []).append(h2t(x))
                return orig_call(self, x, st_, *args, **kw)

            def rec_run(P_, db_, *args, **kw):
                rec.setdefault("P", []).append(h2t(P_))
                rec.setdefault("db", []).append(h2t(db_))
                o = orig_run(P_, db_, *args, **kw)
                rec.setdefault("on", []).append(h2t(o))
                return o

            from models.demos.blackhole.nc95.tt.fused import resid as RS
            from models.demos.blackhole.nc95.tt import model as MM

            orig_resid = RS.run

            def h3(t):  # [.., rows, D] -> per stream/partial rows [n, rows, D]
                x = ttnn.to_torch(ttnn.get_device_tensors(t)[0]).float()
                return x.reshape(-1, x.shape[-2], x.shape[-1]).clone()

            def rec_resid(S_, **kw):
                i = len(rec.get("rS", []))
                rec.setdefault("rS", []).append(h3(S_))
                rec.setdefault("ry", []).append(h3(kw["y"]) if kw.get("y") is not None else None)
                Sn, outs = orig_resid(S_, **kw)
                rec.setdefault("rSn", []).append(h3(Sn) if Sn is not None else None)
                rec.setdefault("rout", []).append([h3(o) for o in outs])
                return Sn, outs

            G.GDPLayer.__call__ = rec_call
            G.gdp_step.run = rec_run
            RS.run = rec_resid
            recs = {}
            for arm in ("b1_0", "b1_1", "b2"):
                lanes_ = [0, 1] if arm == "b2" else [int(arm[-1])]
                for l in lanes_:
                    m.reset_state(st[l])
                    m.prefill(seqs[l][0][: seqs[l][1]], st[l], mtp=False)
                tr = {}
                rec.clear()
                if arm != "b2":
                    l = lanes_[0]
                    toks, Pl = seqs[l]
                    inp = StepInputs(m, R_)
                    inp.set(m.emb[torch.tensor(toks[Pl : Pl + R_])].float(), Pl)
                    h = m.forward_x(inp.x, st[l], inp.devpos(key_ar, bucket(Pl + R_, smax)), trace=tr)
                else:
                    li = LaneInputs(m, 2, R_)
                    li.set(torch.cat([m.emb[torch.tensor(t[P_ : P_ + R_])].float() for t, P_ in seqs]), [P_ for _, P_ in seqs])
                    h = m.forward_x(li.x, st[:2], li.lanepos(key_ar, tuple(bucket(P_ + R_, smax) for _, P_ in seqs)), trace=tr)
                n = len(lanes_) * R_
                caps[arm] = {k: ttnn.to_torch(ttnn.get_device_tensors(v)[0]).float().reshape(-1, v.shape[-1])[:n].clone()
                             for k, v in tr.items()}
                caps[arm]["h"] = h_rows(h, n).float()
                recs[arm] = {k: [t[:n] for t in v] for k, v in rec.items() if k in ("x", "P", "db", "on")}
                recs[arm]["resid"] = [(rec["rS"][i], rec["ry"][i], rec["rSn"][i], rec["rout"][i]) for i in range(len(rec["rS"]))]
            G.GDPLayer.__call__ = orig_call
            G.gdp_step.run = orig_run
            RS.run = orig_resid
            nshow = 0
            for i in range(len(recs["b2"]["resid"])):
                for l in range(2):
                    a1, a2 = recs[f"b1_{l}"]["resid"][i], recs["b2"]["resid"][i]
                    sl = slice(l * R_, (l + 1) * R_)
                    def eqr(u, v):
                        return None if u is None else [bool(torch.equal(u[..., t, :], v[..., l * R_ + t, :])) for t in range(R_)]
                    st_ = {"S_in": eqr(a1[0], a2[0]), "y": eqr(a1[1], a2[1]), "S_out": eqr(a1[2], a2[2]),
                           "reads": [eqr(u, v) for u, v in zip(a1[3], a2[3])]}
                    bad = any(x is not None and not all(x) for x in [st_["S_in"], st_["y"], st_["S_out"]] + st_["reads"])
                    if bad and nshow < 12:
                        nshow += 1
                        print("residcall", i, "lane", l, st_, flush=True)
            for k in ("x", "P", "db", "on"):
                for i in range(len(recs["b2"].get(k, []))):
                    for l in range(2):
                        x1, x2 = recs[f"b1_{l}"][k][i], recs["b2"][k][i][l * R_ : (l + 1) * R_]
                        eq = [bool(torch.equal(x1[t], x2[t])) for t in range(R_)]
                        if not all(eq):
                            print("gdpcall", k, i, "lane", l, eq, float((x1 - x2).abs().max()), flush=True)
            bis = []
            for k in sorted(caps["b2"], key=lambda k: (k[0], k[1]) if isinstance(k, tuple) else (99, k)):
                r = {"k": str(k)}
                for l in range(2):
                    x1, x2 = caps[f"b1_{l}"][k], caps["b2"][k][l * R_ : (l + 1) * R_]
                    r[f"lane{l}_rows_eq"] = [bool(torch.equal(x1[t], x2[t])) for t in range(R_)]
                    r[f"lane{l}_max_abs"] = float((x1 - x2).abs().max())
                bis.append(r)
            out["bisect"] = bis
            for b in bis:
                print("bisect", b, flush=True)

        swap_t = []  # N54 S3b: every model.swap_lane_states call, synchronized and timed
        if a.lanes > 2:
            swap_orig = m.swap_lane_states

            def swap_timed(sa, sb, one_way=False):
                ttnn.synchronize_device(mesh)
                t0_ = time.time()
                c_ = swap_orig(sa, sb, one_way=one_way)
                ttnn.synchronize_device(mesh)
                swap_t.append({"lanes": [sa["lane"], sb["lane"]], "one_way": bool(one_way), "copies": c_,
                               "s": round(time.time() - t0_, 4)})
                return c_

            m.swap_lane_states = swap_timed
        mn = a.max_new_each or [a.max_new] * len(reqs)
        sx = "b2" if a.lanes == 2 else "lanes"  # (the 2-lane keys as before)

        if "smoke" in a.parts:
            sm = {}
            for mode in (("off", "on") if a.smoke_off is None or a.smoke_off else ("on",)):
                if mode == "off" and drv_off is None:
                    m.release_traces()  # no allocation while a captured trace is alive (tt/decode.py)
                    drv_off = LaneDriver(m, spec=False)
                d = drv if mode == "on" else drv_off
                b1 = {}
                for l, q in enumerate(reqs):  # B=1 alone on lane l's state (the lane's B=1 decoder)
                    req = {"id": q["id"], "tokens": q["tokens"], "max_new": mn[l]}
                    seq = d._admit(l, req)
                    while not d._done(seq):
                        p = seq["P"] + len(seq["gen"]) - 1
                        if d.spec:
                            e, seq["drafts"] = d.one[l].step(seq["gen"][-1], seq["drafts"], p)
                        else:
                            e = [int(d.one[l].step([seq["gen"][-1]], p)[0])]
                        seq["steps"].append({"emitted": len(e)})
                        d._emit(seq, e)
                    b1[q["id"]] = seq
                t0 = time.time()
                n_sw, n_log = len(d.swaps), len(d.log)
                swap_t.clear()
                res2 = {s["id"]: s for s in d.run([{"id": q["id"], "tokens": q["tokens"], "max_new": mn[i]}
                                                    for i, q in enumerate(reqs)])}
                wall = time.time() - t0
                r = {}
                for q in reqs:
                    g1, g2 = b1[q["id"]]["gen"], res2[q["id"]]["gen"]
                    r[q["id"]] = {"n_b1": len(g1), f"n_{sx}": len(g2), "same": g1 == g2,
                                  "first_div": next((j for j, (x, y) in enumerate(zip(g1, g2)) if x != y), None),
                                  "steps_b1": len(b1[q["id"]]["steps"]), f"steps_{sx}": len(res2[q["id"]]["steps"]),
                                  f"{sx}_steps_paired": sum(s["mode"] == "B" for s in res2[q["id"]]["steps"])}
                    if a.lanes > 2:  # the slots it moved to (packed lanes) and the live counts it stepped with
                        r[q["id"]]["moves"] = res2[q["id"]].get("moves", [])
                        r[q["id"]]["final_lane"] = res2[q["id"]]["lane"]
                    if mode == "on":
                        e1 = [s["emitted"] for s in b1[q["id"]]["steps"]]
                        e2 = [s["emitted"] for s in res2[q["id"]]["steps"]]
                        r[q["id"]].update({"acc_b1": sum(e1) / len(e1) - 1, f"acc_{sx}": sum(e2) / len(e2) - 1,
                                           "emitted_same": e1 == e2})
                r[f"wall_s_{sx}"] = wall
                if a.lanes > 2:
                    lc = {}
                    for rec_ in d.log[n_log:]:
                        lc[str(len(rec_["lanes"]))] = lc.get(str(len(rec_["lanes"])), 0) + 1
                    r["live_count_steps"] = lc
                    r["swaps"] = [list(x) for x in d.swaps[n_sw:]]
                    r["swap_times"] = list(swap_t)
                sm[mode] = r
                print("smoke", mode, json.dumps(r), flush=True)
            out["smoke"] = sm

        if "swap" in a.parts:  # N54 S3b: the device swap on known contents (module docstring)
            out["swap"] = swap_check(m, drv, reqs, ttnn, swap_t)
            print("swap", json.dumps({k: v for k, v in out["swap"].items() if k != "steps"}), flush=True)
        out["dram_end"] = R.dram_view(mesh)
        m.release_traces()
    finally:
        R.close_mesh(mesh)
    out["wall_s"] = time.time() - t_all
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)


def lane_host(m, st, ttnn):
    """every lane tensor of `st` (model.lane_tensors), every card's shard, on the host"""
    return [[ttnn.to_torch(t).clone() for t in ttnn.get_device_tensors(x)] for x in m.lane_tensors(st)]


def _bits(t):
    if not t.is_floating_point():
        return t
    return t.contiguous().view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def same_host(x, y):
    """bitwise (NaN patterns included): every tensor, every card"""
    return len(x) == len(y) and all(len(u) == len(v) and all(
        a_.dtype == b_.dtype and a_.shape == b_.shape and torch.equal(_bits(a_), _bits(b_)) for a_, b_ in zip(u, v))
        for u, v in zip(x, y))


def swap_check(m, drv, reqs, ttnn, swap_t):
    """N54 S3b: lanes 0..B-1 prefilled with their prompts (distinct contents), read back; then
      full   swap(0, 2): lane 0 = old 2, lane 2 = old 0, lanes 1 / 3 untouched; table rows and positions exchanged
      back   swap(0, 2) again: every lane as read back
      oneway lane 3 emptied (reset: its blocks back to the pool), move 1 -> 3 one way: lane 3 = old 1, lane 0 / 2
             untouched, lane 3's table row = old lane 1's, lane 1 holds no blocks
    Each step: ok + timings (the swap_t records). Pass: every ok."""
    st, B = drv.states, drv.B
    pool = m._pools.pool if getattr(m, "_pools", None) is not None else None
    if pool is None or not getattr(m, "paged_shared_blocks", None):
        return {"ok": False, "error": "the swap needs the shared paged pool (NC95_KV_PAGED=1, arm_run_s2.py shared)"}
    for l in range(B):
        m.reset_state(st[l])
        m.prefill([int(t) for t in reqs[l]["tokens"]], st[l], mtp=drv.spec)
    ttnn.synchronize_device(m.mesh)
    h0 = [lane_host(m, st[l], ttnn) for l in range(B)]
    tbl0 = {l: list(pool.lanes.get(l, [])) for l in range(B)}
    pos0 = [st[l]["pos"] for l in range(B)]
    distinct = all(not same_host(h0[i], h0[j]) for i in range(B) for j in range(i + 1, B))
    steps = []

    def rec(name, ok, **kw):
        steps.append(dict(kw, step=name, ok=bool(ok), swap=swap_t[-1] if swap_t else None))

    m.swap_lane_states(st[0], st[2])
    h1 = [lane_host(m, st[l], ttnn) for l in range(B)]
    rec("full", same_host(h1[0], h0[2]) and same_host(h1[2], h0[0]) and same_host(h1[1], h0[1])
        and same_host(h1[3 % B], h0[3 % B]),
        tables=pool.lanes.get(0) == tbl0[2] and pool.lanes.get(2) == tbl0[0] and pool.lanes.get(1) == tbl0[1],
        pos=[st[l]["pos"] for l in range(B)] == [pos0[2], pos0[1], pos0[0]] + pos0[3:])
    del h1
    m.swap_lane_states(st[0], st[2])
    h2 = [lane_host(m, st[l], ttnn) for l in range(B)]
    rec("back", all(same_host(h2[l], h0[l]) for l in range(B)),
        tables=all(pool.lanes.get(l, []) == tbl0[l] for l in range(B)), pos=[st[l]["pos"] for l in range(B)] == pos0)
    del h2
    dst = B - 1
    m.reset_state(st[dst])
    emptied = not pool.lanes.get(dst)
    m.swap_lane_states(st[dst], st[1], one_way=True)
    h3 = [lane_host(m, st[l], ttnn) for l in range(B)]
    rec("oneway", same_host(h3[dst], h0[1]) and all(same_host(h3[l], h0[l]) for l in range(B) if l not in (1, dst)),
        tables=pool.lanes.get(dst) == tbl0[1] and not pool.lanes.get(1), emptied=emptied,
        pos=st[dst]["pos"] == pos0[1])
    for x in steps:
        x["ok"] = x["ok"] and x.get("tables", True) and x.get("pos", True) and x.get("emptied", True)
    for l in range(B):
        m.reset_state(st[l])
    mb = sum(t.numel() * t.element_size() for t in (x[0] for x in h0[0])) / 1e6
    return {"ok": distinct and all(x["ok"] for x in steps), "distinct": distinct, "tensors": len(h0[0]),
            "mb_per_card": round(mb, 2), "pos": pos0, "steps": steps}


if __name__ == "__main__":
    main()
