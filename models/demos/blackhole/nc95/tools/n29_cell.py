# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N29 cell check: one stat-gate context (default auto:mid@186 = corpus:long:186), many sampled trials per arm with
the step structure recorded, plus eager replays that capture every sampled row's logits (verify / draft / chain).

Per trial (n23_stat_gate's trial: restore the post-prefill state, decode until 3 tokens follow the greedy t0) the
record holds the emitted tokens per step, the accepted count per step and the drafts each step verified. The
oracle laws (eager one-row decode logits, and prefill logits) for [t0] and [t0, x1] for the --x1 tokens are saved
with the logits rows, so the CPU side (tools/n29_cell_cpu.py) can test the counts against the oracle and against
the logits each draw actually came from.

    python models/demos/blackhole/nc95/tools/n29_cell.py --seed 1001 --out cell_1001.json --rows cell_1001.pt
"""

import argparse
import json
import time

import numpy as np
import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.n23_stat_gate import contexts
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--context", default="corpus:long:186")
    ap.add_argument("--arms", nargs="*", default=["d2", "off", "d3"])
    ap.add_argument("--trials", type=int, nargs="*", default=[3000, 2000, 2000], help="per arm")
    ap.add_argument("--x1", type=int, nargs="*", default=[45017, 132067], help="pos-1 tokens whose pos-2 laws are saved")
    ap.add_argument("--replays", type=int, default=3, help="eager logit-capturing replays per (spec arm, x2 path)")
    ap.add_argument("--min-p", type=float, default=0.005)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=1001)
    ap.add_argument("--seeds-from", help="n23_stat_gate --dump-trials output: replay its trial seeds for --seeds-ctx "
                                         "(one seed per trial; single-lane arms) instead of drawing new ones")
    ap.add_argument("--seeds-ctx", default="auto:mid@186")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", required=True, help="torch file for the logits rows")
    a = ap.parse_args()
    cname, toks = contexts([a.context])[0]
    P = len(toks)
    max_ctx = (P + 64 + 1023) // 1024 * 1024
    mesh = R.open_mesh(2, trace_region_size=384 << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder, bucket, gdp_states
    from models.demos.blackhole.nc95.tt.gdp import settle
    from models.demos.blackhole.nc95.tt.model import NC95Device

    def prm(seed):
        return S.SamplingParams(temperature=a.temperature, min_p=a.min_p, seed=seed)

    out = {"args": vars(a), "context": cname, "P": P, "load_start": load_avg(), "arms": {}}
    rows = {"oracle": {}, "replays": []}
    t_all = time.time()
    try:
        m = NC95Device(mesh, max_ctx=max_ctx, load_mtp=True, load_head=True)
        st = m.new_state(mtp=True)
        rng = np.random.default_rng(a.seed)
        od = Decoder(m, st, use_trace=False)

        def dec_logits(seq):
            m.release_traces()
            m.reset_state(st)
            m.prefill(toks, st, mtp=False)
            for j, t in enumerate(seq):
                od.inp.set(m.emb[torch.tensor([t])].float(), P + j)
                o, _ = od._run(bucket(P + j + 1, od.smax), "h")
                if j < len(seq) - 1:
                    ttnn.deallocate(o)
            lg = R.to_host(o, m.mesh, dim=-1).reshape(-1)
            ttnn.deallocate(o)
            return lg

        def pre_logits(seq):
            m.reset_state(st)
            x = list(toks) + list(seq)
            h = m.forward(x, st)
            hl = ttnn.slice(h, [0, 0, len(x) - 1, 0], [1, 1, len(x), m.d.dim])
            lg = m.logits(hl).reshape(-1).float().cpu()
            ttnn.deallocate(h)
            return lg

        m.reset_state(st)
        t0, _ = m.prefill(toks, st, mtp=False)
        out["t0"] = t0
        for seq in [[t0]] + [[t0, x1] for x1 in a.x1]:
            rows["oracle"][tuple(seq)] = {"dec": dec_logits(seq), "pre": pre_logits(seq)}
        print("oracle rows", list(rows["oracle"]), flush=True)

        def gdp_tensors(s):
            ts = []
            for bi, L in m.layers.items():
                if L["kind"] == "gdp":
                    ls = s["layers"][bi]
                    ts += [ls["S"]] + list(ls["conv"] if "conv" in ls else [ls["win"]])
            return ts

        cap = {"on": False, "rows": []}
        orig_sample_rows = m.sample_rows

        def sample_rows_cap(h, sp, drafts, pos, B, R_, K, draft=False, probe=False, qc=None):
            lg, pair, stt = orig_sample_rows(h, sp, drafts, pos, B, R_, K, draft=draft, probe=probe, qc=qc)
            if cap["on"]:
                cap["rows"].append({"draft": draft, "R": R_, "lg": R.to_host(lg, m.mesh, dim=-1).reshape(R_, -1)
                                    if int(tuple(lg.shape)[-2]) == R_ else R.to_host(lg, m.mesh, dim=-1)[0, 0, :R_]})
            return lg, pair, stt

        m.sample_rows = sample_rows_cap

        for arm, n_tr in zip(a.arms, a.trials):
            k = None if arm == "off" else int(arm[1:])

            def run_arm(dec, seeds_list, record):
                m.reset_state(st)
                _, g = m.prefill(toks, st, mtp=k is not None)
                saved = [ttnn.clone(t) for t in gdp_tensors(st)]
                res = []
                for sd in seeds_list:
                    settle(gdp_states(m, st))  # a folded commit pending from the last trial: materialize it first
                    for t, b in zip(gdp_tensors(st), saved):
                        ttnn.copy(b, t)
                    st["pos"] = P
                    pv = prm(sd)
                    gen, steps = [t0], []
                    if k is None:
                        while len(gen) < 4:
                            gen.append(int(dec.step([gen[-1]], P + len(gen) - 1, params=pv)[0]))
                    else:
                        drafts = dec.start(g, P)
                        while len(gen) < 4:
                            d_in = [int(x) for x in drafts]
                            em, drafts = dec.step(gen[-1], drafts, P + len(gen) - 1, params=pv)
                            steps.append([d_in, [int(x) for x in em]])
                            gen += em
                    res.append({"seed": sd, "x": gen[1:4], "steps": steps})
                if g is not None:
                    ttnn.deallocate(g)
                for b in saved:
                    ttnn.deallocate(b)
                return res

            dec = Decoder(m, st) if k is None else SpecDecoder(m, st, depth=k)
            ta = time.time()
            if a.seeds_from:
                dump = json.load(open(a.seeds_from))["dump"][a.seeds_ctx][arm]
                seeds = [int(sv[0]) for sv, _ in dump]
                out.setdefault("gate_x", {})[arm] = [list(g[0]) for _, g in dump]
            else:
                seeds = [int(rng.integers(1, 1 << 62)) for _ in range(n_tr)]
            res = run_arm(dec, seeds, True)
            det = run_arm(dec, seeds[:20], True)
            out["arms"][arm] = {"trials": res, "s_per_trial": (time.time() - ta) / (n_tr + 20),
                                "restore_deterministic": [r["x"] for r in det] == [r["x"] for r in res[:20]] and
                                [r["steps"] for r in det] == [r["steps"] for r in res[:20]]}
            if a.seeds_from:
                gx = out["gate_x"][arm]
                diff = [i for i, (r, g) in enumerate(zip(res, gx)) if r["x"] != g]
                out["arms"][arm]["match_gate"] = {"trials": len(gx), "differ": len(diff), "first_diffs": diff[:20]}
                print(arm, "replay of the gate seeds: trials", len(gx), "differ", len(diff), diff[:20], flush=True)
            print(arm, "trials", n_tr, "det", out["arms"][arm]["restore_deterministic"],
                  "s/trial", round(out["arms"][arm]["s_per_trial"], 4), flush=True)
            dec.release()
            m.decoders.remove(dec)
            m.release_traces()
            if k is not None:  # eager replays capturing every sampled row's logits, per x2 path for x1 in --x1
                edec = SpecDecoder(m, st, depth=k, use_trace=False)
                picks = {}
                for r in res:
                    if r["x"][0] in a.x1:
                        path = "s1" if len(r["steps"][0][1]) >= 2 else "s2"
                        picks.setdefault((r["x"][0], path), [])
                        if len(picks[(r["x"][0], path)]) < a.replays:
                            picks[(r["x"][0], path)].append(r)
                for (x1, path), rs in picks.items():
                    for r in rs:
                        cap["on"], cap["rows"] = True, []
                        got = run_arm(edec, [r["seed"]], True)[0]
                        cap["on"] = False
                        rows["replays"].append({"arm": arm, "x1": x1, "path": path, "seed": r["seed"], "trial": r,
                                                "eager": got, "same": got["x"] == r["x"] and got["steps"] == r["steps"],
                                                "rows": cap["rows"]})
                        print(arm, "replay", x1, path, "same", got["x"] == r["x"] and got["steps"] == r["steps"],
                              "captured", [(c["draft"], c["R"]) for c in cap["rows"]], flush=True)
                edec.release()
                m.decoders.remove(edec)
                m.release_traces()
        out["load_end"] = load_avg()
        out["wall_s"] = time.time() - t_all
    finally:
        R.close_mesh(mesh)
    rows["oracle"] = {",".join(map(str, k)): v for k, v in rows["oracle"].items()}
    torch.save(rows, a.rows)
    json.dump(out, open(a.out, "w"))
    print("done", out.get("wall_s"), flush=True)


if __name__ == "__main__":
    main()
