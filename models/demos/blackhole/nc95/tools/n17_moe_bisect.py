# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N17: where lane 1's verify rows leave B=1 (the N13 bisect, MoE stages added). First decode step with R rows of the
pair's sequences: lane 1 alone (B=1 StepInputs on lane 1's state) vs both lanes (LaneInputs, B=2), eager forward_x.
Hooks every MoE call (MoELayer.route_slots outputs, experts_slots inputs lat / ids / ws and output, the all-reduced
acc via resid.norm's input) and reports per MoE call the first stage whose lane-1 rows differ. Then replays the
first differing call's captured inputs through experts_idx alone (host upload, R vs 2R rows) to see whether the kernel
reproduces it.

    run_py.sh n17_moe_bisect --prompts bench_prompts.json --pair long code --rows 3 --out x.json
"""

import argparse
import json

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--pair", nargs=2, default=["long", "code"])
    ap.add_argument("--rows", type=int, default=3)
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = {p["id"]: p for p in json.load(open(a.prompts))}
    reqs = [P[i] for i in a.pair]
    out = {"args": vars(a), "load_start": load_avg()}
    mesh = R.open_mesh(2, trace_region_size=64 << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt import moe as MOE
    from models.demos.blackhole.nc95.tt.decode import StepInputs, bucket
    from models.demos.blackhole.nc95.tt.fused import experts_idx
    from models.demos.blackhole.nc95.tt.fused import resid as RS
    from models.demos.blackhole.nc95.tt.lanes import LaneInputs
    from models.demos.blackhole.nc95.tt.model import NC95Device

    def cards(t):
        return [ttnn.to_torch(x).float().clone() for x in ttnn.get_device_tensors(t)]

    def cards_raw(t):
        return [ttnn.to_torch(x).clone() for x in ttnn.get_device_tensors(t)]

    rec = {"calls": [], "logits": None}
    from models.demos.blackhole.nc95.tt.fused import moe_route as MR

    o_mr = MR.run

    def h_mr(logits, *args_, **kw_):
        rec["logits"] = cards(logits)
        return o_mr(logits, *args_, **kw_)
    o_route, o_slots, o_norm = MOE.MoELayer.route_slots, MOE.MoELayer.experts_slots, RS.norm

    def h_route(self, xs, dense=True):  # dense weights always (recorded)
        r_ = o_route(self, xs)
        rec["calls"].append({"xs": cards(xs), "logits": rec["logits"], "routing": cards(r_[0]), "ids": cards_raw(r_[1]), "ws": cards(r_[2])})
        return r_

    def h_slots(self, lat, ids, w):
        o = o_slots(self, lat, ids, w)
        c = rec["calls"][-1]
        c["lat"] = cards_raw(lat)
        c["experts"] = cards(o)
        return o

    def h_norm(x, nw, cores=None):
        o = o_norm(x, nw, cores)
        if rec["calls"] and "acc" not in rec["calls"][-1]:
            rec["calls"][-1]["acc"] = cards(x)
            rec["calls"][-1]["norm"] = cards(o)
        return o

    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, lanes=2)
        from models.demos.blackhole.nc95.tt.lanes import LaneDriver

        drv = LaneDriver(m, spec=True)
        st = drv.states
        smax = drv.smax
        key_ar = m.key_arange(smax)
        R_ = a.rows
        seqs = [(q["tokens"] + q.get("oracle_gen", []), len(q["tokens"])) for q in reqs]
        MOE.MoELayer.route_slots, MOE.MoELayer.experts_slots = h_route, h_slots
        RS.norm = h_norm
        MR.run = h_mr
        caps = {}
        for arm in ("b1_1", "b2"):
            lanes_ = [0, 1] if arm == "b2" else [1]
            for l in lanes_:
                m.reset_state(st[l])
                m.prefill(seqs[l][0][: seqs[l][1]], st[l], mtp=False)
            rec["calls"] = []
            if arm != "b2":
                toks, Pl = seqs[1]
                inp = StepInputs(m, R_)
                inp.set(m.emb[torch.tensor(toks[Pl : Pl + R_])].float(), Pl)
                m.forward_x(inp.x, st[1], inp.devpos(key_ar, bucket(Pl + R_, smax)))
            else:
                li = LaneInputs(m, 2, R_)
                li.set(torch.cat([m.emb[torch.tensor(t[P_ : P_ + R_])].float() for t, P_ in seqs]), [P_ for _, P_ in seqs])
                m.forward_x(li.x, st[:2], li.lanepos(key_ar, tuple(bucket(P_ + R_, smax) for _, P_ in seqs)))
            caps[arm] = rec["calls"]
        MOE.MoELayer.route_slots, MOE.MoELayer.experts_slots = o_route, o_slots
        RS.norm = o_norm
        MR.run = o_mr
        k = 10
        res, first = [], None
        for i, (c1, c2) in enumerate(zip(caps["b1_1"], caps["b2"])):
            r = {"call": i}
            for key in ("xs", "logits", "routing", "lat", "ids", "ws", "experts", "acc", "norm"):
                if key not in c1:
                    continue
                eqs = []
                for cd in range(len(c1[key])):
                    x, y = c1[key][cd], c2[key][cd]
                    if key in ("ids", "ws"):
                        S = R_ * k
                        xf, yf = x.flatten()[:S], y.flatten()[S : 2 * S]
                        eqs.append([bool(torch.equal(xf, yf))])
                    else:
                        x2, y2 = x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1])
                        eqs.append([bool(torch.equal(x2[t], y2[R_ + t])) for t in range(R_)])
                r[key] = eqs
            res.append(r)
            bad = [kk for kk in r if kk != "call" and not all(all(e) for e in r[kk])]
            print("moecall", i, "differs:", bad, {kk: r[kk] for kk in bad}, flush=True)
            if bad and first is None:
                first = i
        out["calls"] = res
        out["first"] = first
        if first is not None:
            torch.save({arm: {kk: caps[arm][first][kk] for kk in ("xs", "logits", "routing", "ids", "ws", "lat", "experts")}
                        for arm in ("b1_1", "b2")}, a.out + ".pt")
            # replay the first differing call's experts_idx inputs (card 0 and 1 each) from host copies
            rp = []
            moe_layers = [L["ffn_mod"] for L in m.layers.values() if hasattr(L.get("ffn_mod"), "route_slots")]
            lay = moe_layers[first]
            for arm in ("b1_1", "b2"):
                c = caps[arm][first]
                n = R_ if arm == "b1_1" else 2 * R_
                lat = ttnn.from_torch(torch.stack([x.reshape(1, n, -1) for x in c["lat"]]), dtype=ttnn.bfloat16,
                                      layout=ttnn.TILE_LAYOUT, device=mesh,
                                      mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
                ids = ttnn.from_torch(torch.stack([x.reshape(1, 1, -1).to(torch.int32) for x in c["ids"]]),
                                      dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh,
                                      mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
                ws = ttnn.from_torch(torch.stack([x.reshape(1, -1, 1) for x in c["ws"]]), dtype=ttnn.float32,
                                     layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
                o = experts_idx.run(lat, ids, ws, lay.w1, lay.w2, k, lay.d.relu2_clamp)
                rp.append([x.reshape(-1, x.shape[-1]) for x in cards(o)])
            rr = []
            for arm in ("b1_1", "b2"):
                c = caps[arm][first]
                n = R_ if arm == "b1_1" else 2 * R_
                lg = ttnn.from_torch(torch.stack([x.reshape(1, n, -1) for x in c["logits"]]), dtype=ttnn.float32,
                                     layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))
                w_, i_, s_ = MR.run(lg, lay.bias_rep, lay.card_off_u, k=k, e_local=lay.E, scale=lay.scale)
                rr.append(([x.reshape(-1, x.shape[-1]) for x in cards(w_)], [x.flatten() for x in cards(s_)]))
            out["route_replay"] = {
                "w": [[bool(torch.equal(rr[0][0][cd][t], rr[1][0][cd][R_ + t])) for t in range(R_)] for cd in range(2)],
                "ws": [bool(torch.equal(rr[0][1][cd][: R_ * k], rr[1][1][cd][R_ * k : 2 * R_ * k])) for cd in range(2)],
                "b2_w_eq_model": [bool(torch.equal(rr[1][0][cd], caps["b2"][first]["routing"][cd].reshape(-1, rr[1][0][cd].shape[-1]))) for cd in range(2)]}
            print("route_replay", out["route_replay"], flush=True)
            out["replay"] = [[bool(torch.equal(rp[0][cd][t], rp[1][cd][R_ + t])) for t in range(R_)] for cd in range(2)]
            out["replay_vs_model"] = [[bool(torch.equal(rp[1][cd], caps["b2"][first]["experts"][cd].reshape(-1, rp[1][cd].shape[-1])))]
                                      for cd in range(2)]
            print("replay", out["replay"], "replay b2 == model b2", out["replay_vs_model"], flush=True)
    finally:
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
