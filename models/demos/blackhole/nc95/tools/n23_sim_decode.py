# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N23 integration check (simulator-sized): the sampled paths of the decoders on a block subset.

  first   the prefill's sampled first token == the host mirror on the read-back logits (several seeds);
  plain   Decoder sampled, traced == eager (same seed);
  spec    SpecDecoder sampled (device accept), traced == eager; stage 2 with NC95_SPEC_EMB=1 in the environment;
  lanes   (--lanes 2) LaneDecoder / LaneSpecDecoder sampled + a greedy lane, traced == eager.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so NC95_MIN_BUCKET=32 python .../n23_sim_decode.py --blocks 0 --out f.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--blocks", type=int, nargs="*", default=[0])
    ap.add_argument("--prompt-len", type=int, default=40)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--max-ctx", type=int, default=1024)
    ap.add_argument("--checks", nargs="*", default=["first", "plain", "spec"])
    ap.add_argument("--lanes", type=int, default=1)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--trace-mb", type=int, default=256)
    a = ap.parse_args()
    toks = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"]
    prompt = toks[: a.prompt_len]
    P = len(prompt)
    out = {"args": vars(a), "load_start": load_avg(), "checks": {}}
    mesh = R.open_mesh(a.tp, trace_region_size=a.trace_mb << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.model import NC95Device

    # flat-ish law so a few blocks still give many candidates
    prm = S.SamplingParams(temperature=1.0, min_p=0.005, seed=4242)
    ok_all = True
    t_start = time.time()
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, blocks=a.blocks, load_mtp=True, load_head=True, lanes=a.lanes)
        st = m.new_state(mtp=True)
        if "first" in a.checks:
            h = m.forward(prompt, st)
            hl = ttnn.slice(h, [0, 0, P - 1, 0], [1, 1, P, m.d.dim])
            lg = m.logits(hl).reshape(-1)
            mb = int(S.f32_bits(lg.max().reshape(1).numpy())[0])
            W = S.weights(S.f32_bits(lg.numpy()), mb, prm)
            res = []
            for sd in range(6):
                p = S.SamplingParams(temperature=1.0, min_p=0.005, seed=sd * 7919 + 1)
                t_dev = m.sample_first(hl, p, P)
                t_ref, _, _ = S.sample_mirror(W, p.seed, P, 0, m.tp, 64, "tgt")
                res.append((t_dev, t_ref))
            ok = all(x == y for x, y in res)
            out["checks"]["first"] = {"ok": ok, "pairs": res, "kept": int((W > 0).sum())}
            ok_all &= ok
            print("first", out["checks"]["first"], flush=True)
        if "plain" in a.checks:
            gens = {}
            for mode in ("eager", "trace"):
                dec = Decoder(m, st, use_trace=(mode == "trace"))
                m.reset_state(st)
                t0, _ = m.prefill(prompt, st, mtp=False, params=prm)
                gen = [t0]
                for i in range(a.steps):
                    gen.append(int(dec.step([gen[-1]], P + i, params=prm)[0]))
                gens[mode] = gen
                dec.release()
                m.decoders.remove(dec)
            ok = gens["eager"] == gens["trace"]
            out["checks"]["plain"] = {"ok": ok, **gens}
            ok_all &= ok
            print("plain", out["checks"]["plain"], flush=True)
        if "spec" in a.checks:
            gens = {}
            for mode in ("eager", "trace"):
                d = SpecDecoder(m, st, depth=a.depth, use_trace=(mode == "trace"))
                m.reset_state(st)
                t0, g_last = m.prefill(prompt, st, mtp=True, params=prm)
                drafts = d.start(g_last, P)
                gen, acc = [t0], []
                while len(gen) < a.steps + 1:
                    em, drafts = d.step(gen[-1], drafts, P + len(gen) - 1, params=prm)
                    acc.append(len(em) - 1)
                    gen += em
                gens[mode] = {"gen": gen, "acc": acc}
                d.release()
                m.decoders.remove(d)
            ok = gens["eager"]["gen"] == gens["trace"]["gen"]
            out["checks"]["spec"] = {"ok": ok, **gens}
            ok_all &= ok
            print("spec", out["checks"]["spec"], flush=True)
        if a.lanes > 1 and "lanes" in a.checks:
            from models.demos.blackhole.nc95.tt.lanes import LaneDecoder, LaneSpecDecoder

            states = [st] + [m.new_state(mtp=True) for _ in range(a.lanes - 1)]
            pv = [prm, S.GREEDY] + [S.SamplingParams(temperature=0.8, min_p=0.02, seed=99)] * (a.lanes - 2)
            res = {}
            for kind in ("plain", "spec"):
                for mode in ("eager", "trace"):
                    tr = mode == "trace"
                    d = LaneDecoder(m, states, use_trace=tr) if kind == "plain" else LaneSpecDecoder(m, states, depth=a.depth, use_trace=tr)
                    gens, drafts = [], []
                    for l, s in enumerate(states):
                        m.reset_state(s)
                        t0, g_last = m.prefill(prompt[: P - 3 * l], s, mtp=True, params=pv[l])
                        gens.append([t0])
                        if kind == "spec":
                            one = SpecDecoder(m, s, depth=a.depth, use_trace=False)
                            drafts.append(one.start(g_last, P - 3 * l))
                            m.decoders.remove(one)
                    for i in range(a.steps):
                        ps = [P - 3 * l + len(gens[l]) - 1 for l in range(a.lanes)]
                        if kind == "plain":
                            nt = d.step([g[-1] for g in gens], ps, params=pv)
                            for l in range(a.lanes):
                                gens[l].append(int(nt[l]))
                        else:
                            em, drafts = d.step([g[-1] for g in gens], drafts, ps, params=pv)
                            for l in range(a.lanes):
                                gens[l] += em[l]
                    res[(kind, mode)] = gens
                    d.release()
                    m.decoders.remove(d)
                ok = res[(kind, "eager")] == res[(kind, "trace")]
                out["checks"]["lanes_" + kind] = {"ok": ok, "eager": res[(kind, "eager")], "trace": res[(kind, "trace")]}
                ok_all &= ok
                print("lanes", kind, out["checks"]["lanes_" + kind], flush=True)
    finally:
        R.close_mesh(mesh)
    out["ok"] = bool(ok_all)
    out["wall_s"] = time.time() - t_start
    json.dump(out, open(a.out, "w"), indent=1)
    print("ok", ok_all, flush=True)
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
