# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N53 integration check (simulator-sized): the masked speculative steps of SpecDecoder / LaneSpecDecoder on a block
subset under a synthetic grammar (the allowed set is a function of the token history).

  greedy   every eager step == the host's: per row the argmax of the read-back masked logits, accepted while the draft
           equals it; traced == eager;
  sampled  every emitted token is in its row's set; traced == eager; every eager step == the host mirror
           (sampling.spec_mirror) on the masked logits and draft laws read back from the device;
  lanes    (--lanes 2) a structured lane (narrow sets on every row, ~130 tokens) next to a plain one: the plain lane ==
           the run without masks, the structured lane's tokens are all in their sets, both lanes == the host mirror;
  cuts     rows whose set is unknown are never reached (at most j tokens before the first unknown row j);
  warm     after one plain sampled run, MaskTable.warm and a state reset (which settles the last step's folded GDP
           commit), as a serving open does, no masked run (greedy too) adds a program: `new_programs` must be 0.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so NC95_MIN_BUCKET=32 python .../n53_sim_decode.py --out f.json
"""

import argparse
import json
import time

import numpy as np
import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import grammar as GR
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"
V = 262144


def synth(hist, narrow=False):
    """the synthetic grammar: allowed set after `hist` (tokens); some states are unconstrained, some narrow
    (narrow: all)"""
    h = S.hash32(hist[-1], len(hist), 53)
    if h % 5 == 0 and not narrow:
        return None
    rng = np.random.default_rng(h)
    b = rng.random(V) < (0.9 if h % 5 < 4 and not narrow else 0.0005)
    b[h % V] = True
    return np.packbits(b, bitorder="little").view(np.int32).copy()


def rows_of(hist, drafts, known, narrow=False):
    """the verify rows' sets for the first `known` rows, UNKNOWN after"""
    return [synth(hist + list(drafts[:j]), narrow) if j < known else GR.UNKNOWN for j in range(len(drafts) + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--blocks", type=int, nargs="*", default=[0])
    ap.add_argument("--prompt-len", type=int, default=40)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--max-ctx", type=int, default=1024)
    ap.add_argument("--checks", nargs="*", default=["sampled", "greedy"])
    ap.add_argument("--lanes", type=int, default=1)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--trace-mb", type=int, default=256)
    a = ap.parse_args()
    prompt = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"][: a.prompt_len]
    P, k = len(prompt), a.depth
    out = {"args": vars(a), "load_start": load_avg(), "checks": {}}
    mesh = R.open_mesh(a.tp, trace_region_size=a.trace_mb << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import SpecDecoder
    from models.demos.blackhole.nc95.tt.fused import head_sample
    from models.demos.blackhole.nc95.tt.model import NC95Device

    prm = S.SamplingParams(temperature=1.0, min_p=0.005, seed=4242)
    ok_all, t_start = True, time.time()

    def note(name, ok, **kw):
        nonlocal ok_all
        out["checks"][name] = {"ok": bool(ok), **kw}
        ok_all &= bool(ok)
        print(name, json.dumps(out["checks"][name]), flush=True)

    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, blocks=a.blocks, load_mtp=True, load_head=True, lanes=a.lanes)
        st = m.new_state(mtp=True)
        m.open_masks(16)
        grabbed, base = {}, {}
        residual = head_sample.residual

        def spy(lg, pair, sp, drafts, ar, pos, **kw):
            if grabbed.get("on"):
                grabbed["lg"] = R.to_host(lg, mesh, dim=-1).reshape(-1, V)
                grabbed["q"] = R.to_host(kw["qc"], mesh, dim=-1).reshape(-1, V)
                grabbed["qbuf"] = (ttnn.to_torch(ttnn.get_device_tensors(kw["qbuf"])[0]).reshape(-1).long() & 0xFFFFFFFF).tolist()
                grabbed["dr"] = (ttnn.to_torch(ttnn.get_device_tensors(drafts)[0]).reshape(-1).long() & 0xFFFFFFFF).tolist()
            return residual(lg, pair, sp, drafts, ar, pos, **kw)

        head_sample.residual = spy

        def mirror(p, params, rows, lane=0):
            """the step's (emitted, accepted) from the read-back masked logits and draft laws; and whether every
            disallowed column of a constrained row is -inf and no other is"""
            lg, q, qb, dr = grabbed["lg"], grabbed["q"], grabbed["qbuf"], grabbed["dr"]
            Wp, Wq, ds, clean = [], [], [], True
            for r in range(k + 1):
                x = lg[lane * (k + 1) + r]
                row = None if rows[r] is None or rows[r] is GR.UNKNOWN else rows[r]
                ban = (torch.zeros(V, dtype=torch.bool) if row is None else
                       torch.from_numpy(np.unpackbits(row.view(np.uint8), bitorder="little") == 0))
                clean &= bool((torch.isneginf(x) == ban).all())
                Wp.append(x if params.greedy else S.weights_t(x, params))
            if params.greedy:
                em = []
                for r in range(k + 1):
                    em.append(int(Wp[r].argmax()))
                    if r == k or dr[lane * k + r] != em[-1]:
                        return em, clean
            for j in range(lane * k, lane * k + k):
                ok = qb[8 * j] != 0 and dr[j] < V
                Wq.append(S.weights(S.f32_bits(q[j].numpy()), qb[8 * j + 4], params) if ok else None)
                ds.append(dr[j])
            Wp2 = [np.append(w, 0) for w in Wp]  # NO_TOKEN: a column of weight 0
            ds2 = [min(d, V) for d in ds]
            acc = 0
            while acc < k:
                d, w, qq = ds2[acc], Wp2[acc], Wq[acc]
                if not S.accept_test(S.hash32(params.seed, p + acc + 1, S.tag(S.DOM_ACC, acc)), int(w[d]), int(w.sum()),
                                     None if qq is None else int(qq[d]), None if qq is None else int(qq.sum())):
                    break
                acc += 1
            if acc == k:
                return ds[:k] + [S.sample_mirror(Wp[k], params.seed, p + k + 1, k, m.tp, 64, "tgt")[0]], clean
            Rw = S.residual_weights(Wp2[acc], None if Wq[acc] is None else np.append(Wq[acc], 0), int(Wp[acc].sum()),
                                    0 if Wq[acc] is None else int(Wq[acc].sum()), ds2[acc])[:V]
            if Rw.sum() == 0:
                t = S.sample_mirror(Wp[acc], params.seed, p + acc + 1, acc, m.tp, 64, "tgt")[0]
            else:
                t = S.sample_mirror(Rw, params.seed, p + acc + 1, 0, m.tp, 64, "res")[0]
            return ds[:acc] + [t], clean

        def warm(T, states):
            m.mask_table.warm(T)
            for s in states:
                m.reset_state(s)
            base["n"] = mesh.num_program_cache_entries()

        def new_programs():
            return mesh.num_program_cache_entries() - base["n"]

        def run_spec(params, mode, knowns, check=None):
            d = SpecDecoder(m, st, depth=k, use_trace=(mode == "trace"))
            m.reset_state(st)
            t0, g_last = m.prefill(prompt, st, mtp=True, params=S.GREEDY)
            drafts = d.start(g_last, P)
            gen, acc, legal, mir = [t0], [], True, []
            grabbed["on"] = check is not None
            for i in range(a.steps):
                hist = prompt + gen
                kn = knowns[i % len(knowns)]
                rows = None if kn is None else rows_of(hist, drafts, kn)
                p = P + len(gen) - 1
                em, nd = d.step(gen[-1], drafts, p, params=params, masks=rows)
                if check is not None:
                    e2, clean = mirror(p, params, rows)
                    mir.append([em, e2, clean])
                for j, t in enumerate(em if kn is not None else []):
                    legal &= j < kn and GR.allows(synth(hist + em[:j]), t)
                acc.append(len(em) - 1)
                gen, drafts = gen + em, nd
            grabbed["on"] = False
            kinds = sorted({str(x[0]) for x in d.traces})
            d.release()
            m.decoders.remove(d)
            print("run", mode, params.temperature, "gen", gen, "after", round(time.time() - t_start), "s", flush=True)
            return {"gen": gen, "acc": acc, "legal": legal, "mirror": mir, "traces": kinds}

        if "sampled" in a.checks:
            run_spec(prm, "trace", [None])  # the plain sampled step's programs, as a serving open warms them
            warm(k + 1, [st])
            print("warm after", round(time.time() - t_start), "s", flush=True)
            r = {mode: run_spec(prm, mode, [1, k + 1, 2, k + 1], check=True if mode == "eager" else None)
                 for mode in ("eager", "trace")}
            ok = (r["eager"]["gen"] == r["trace"]["gen"] and all(x["legal"] for x in r.values())
                  and all(e == e2 and c for e, e2, c in r["eager"]["mirror"]))
            note("sampled", ok and new_programs() == 0, new_programs=new_programs(), **r)
        if "greedy" in a.checks:
            if "n" not in base:
                run_spec(prm, "trace", [None])
                warm(k + 1, [st])
            r = {mode: run_spec(S.GREEDY, mode, [1, k + 1, k + 1], check=True if mode == "eager" else None)
                 for mode in ("eager", "trace")}
            ok = (r["eager"]["gen"] == r["trace"]["gen"] and all(x["legal"] for x in r.values())
                  and all(e == e2 and c for e, e2, c in r["eager"]["mirror"]))
            note("greedy", ok and new_programs() == 0, new_programs=new_programs(), **r)
        if a.lanes > 1:
            from models.demos.blackhole.nc95.tt.lanes import LaneSpecDecoder

            states = [st] + [m.new_state(mtp=True) for _ in range(a.lanes - 1)]
            p2 = S.SamplingParams(temperature=0.8, min_p=0.02, seed=99)
            res = {}
            # lane 1 structured, lane 0 plain; "none": the same without any mask (lane 0's reference)
            for name, mode, masked in (("none", "trace", 0), ("mask_eager", "eager", 1), ("mask_trace", "trace", 1)):
                if name == "mask_eager":
                    warm(a.lanes * (k + 1), states)
                d = LaneSpecDecoder(m, states, depth=k, use_trace=mode == "trace")
                gens, drafts, legal, mir = [], [], True, []
                for l, s in enumerate(states):
                    m.reset_state(s)
                    t0, g_last = m.prefill(prompt[: P - 3 * l], s, mtp=True, params=S.GREEDY)
                    gens.append([t0])
                    one = SpecDecoder(m, s, depth=k, use_trace=False)
                    drafts.append(one.start(g_last, P - 3 * l))
                    m.decoders.remove(one)
                for i in range(a.steps):
                    ps = [P - 3 * l + len(gens[l]) - 1 for l in range(2)]
                    hist = prompt[: P - 3] + gens[1]
                    on = masked and i < a.steps - 1  # the last step: the structured lane's grammar has ended
                    mk = [None, rows_of(hist, drafts[1], k + 1 if i % 3 else 1, narrow=True)] if on else None
                    grabbed["on"] = mode == "eager"
                    em, drafts = d.step([g[-1] for g in gens], drafts, ps, params=[prm, p2], masks=mk)
                    grabbed["on"] = False
                    if mode == "eager":
                        for l, q in enumerate((prm, p2)):
                            e2, clean = mirror(ps[l], q, (mk and mk[l]) or [None] * (k + 1), lane=l)
                            mir.append([em[l], e2, clean])
                    if on:
                        legal &= all(GR.allows(synth(hist + em[1][:j], True), t) for j, t in enumerate(em[1]))
                    for l in range(2):
                        gens[l] += em[l]
                print("lanes run", name, gens, legal, "after", round(time.time() - t_start), "s", flush=True)
                res[name] = {"gen": gens, "legal": legal, "mirror": mir, "traces": sorted({str(x[0]) for x in d.traces})}
                d.release()
                m.decoders.remove(d)
            ok = (res["mask_eager"]["gen"] == res["mask_trace"]["gen"] and res["mask_eager"]["gen"][0] == res["none"]["gen"][0]
                  and res["mask_eager"]["gen"][1] != res["none"]["gen"][1] and all(x["legal"] for x in res.values())
                  and all(e == e2 and c for e, e2, c in res["mask_eager"]["mirror"]))
            note("lanes", ok and new_programs() == 0, new_programs=new_programs(), **res)
        out["table"] = dict(m.mask_table.cache.stats)
    finally:
        R.close_mesh(mesh)
    out["ok"], out["wall_s"] = bool(ok_all), time.time() - t_start
    json.dump(out, open(a.out, "w"), indent=1)
    print("ok", ok_all, flush=True)
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
