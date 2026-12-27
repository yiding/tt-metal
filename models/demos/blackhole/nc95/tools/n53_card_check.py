# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N53 card check of the masked speculative steps on the full model, through the serving open (program-cache misses are
forbidden afterwards) and the served decoders (tt/lanes.LaneDriver: a lane's SpecDecoder, the two-lane LaneSpecDecoder).
The allowed sets are synthetic functions of the token history (tools/n53_sim_decode.synth).

  greedy / sampled   one lane; sets of every kind (none, 90 % of the vocabulary, ~130 tokens: every 4th step), rows also capped;
  lanes              lane 1 with ~130-token sets on every row, lane 0 without any; the last two steps without masks;
  off                the lanes without any set: the recording with the mask program == the one without it (no table).

Each part runs eagerly with read-backs, then traced: traced == eager; every eager step == the host's own step on the
read-back masked logits (greedy: their argmax; sampled: tools/n53_sim_decode.host_step); allowed columns keep the
unmasked logits' bits; every token is in its set. binding: steps whose token without the mask (same logits, drafts and
draws) was not permitted; must be > 0 per part, and 90 % of the masked steps on the narrow lane. Lanes: lane 0 == the run
without the program, lane 1 differs from it. Every recording holds the mask program once, the run without a table none.

With NC95_TRACE_RESIDENT=1 (N52) each traced run is repeated with its recordings kept across the prefills: same tokens, no
key recorded twice (chain_h is first recorded here: the first start runs eagerly), no residency mismatch.

--prompt-file / --prompt-id / --prompt-len 4080 --parts lanes: two lanes past 2048 rows, whose decode crosses row 4096 (a
block of N54's paged pool), for the run with every switch on against the same run with the pool off (same tokens).

    python n53_card_check.py --out f.json        (under tt-hw + hwguard)
"""

import argparse
import contextlib
import json
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg, serve_open
from models.demos.blackhole.nc95.tools.n53_sim_decode import CORPUS, V, host_step, rows_of
from models.demos.blackhole.nc95.tools.n53_step_arms import recordings
from models.demos.blackhole.nc95.tt import grammar as GR
from models.demos.blackhole.nc95.tt import residency as RS
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt-len", type=int, default=600)
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--prompt-file", default=str(CORPUS))
    ap.add_argument("--prompt-id", default="long")
    ap.add_argument("--parts", nargs="+", default=["greedy", "sampled", "off", "lanes"],
                    choices=["greedy", "sampled", "off", "lanes"])
    a = ap.parse_args()
    toks = next(c for c in json.load(open(a.prompt_file)) if c["id"] == a.prompt_id)["tokens"]
    prompts = [toks[: a.prompt_len], toks[1000 : 1000 + a.prompt_len - 37]]
    assert [len(p) for p in prompts] == [a.prompt_len, a.prompt_len - 37] and a.prompt_len + 3 * a.steps < a.max_ctx
    out, t_all = {"args": vars(a), "load_start": load_avg(), "parts": {}, "ok": True}, time.time()
    mesh = R.open_mesh(2, trace_region_size=R.TRACE_MB << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import head_sample
    from models.demos.blackhole.nc95.tt.lanes import LaneDriver
    from models.demos.blackhole.nc95.tt.model import NC95Device

    def u32(t):
        return (ttnn.to_torch(ttnn.get_device_tensors(t)[0]).reshape(-1).long() & 0xFFFFFFFF).tolist()

    stack = contextlib.ExitStack()
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, lanes=2)
        m.open_masks()
        drv = LaneDriver(m, spec=True)
        serve_open(m, drv.states, [drv], out=out)
        k, got = drv.multi.k, {}
        recs = stack.enter_context(recordings())
        residual, apply = head_sample.residual, m.mask_table.apply

        def spy_residual(lg, pair, sp, drafts, ar, pos, **kw):
            if got.get("on"):
                got["lg"] = R.to_host(lg, mesh, dim=-1).reshape(-1, V)
                got.setdefault("raw", got["lg"])  # (a plain step: nothing was masked)
                got["q"] = R.to_host(kw["qc"], mesh, dim=-1).reshape(-1, V)
                got["qbuf"], got["dr"] = u32(kw["qbuf"]), u32(drafts)
            return residual(lg, pair, sp, drafts, ar, pos, **kw)

        def spy_apply(lg):
            if got.get("on"):
                got["raw"] = R.to_host(lg, mesh, dim=-1).reshape(-1, V).clone()
            return apply(lg)

        head_sample.residual, m.mask_table.apply = spy_residual, spy_apply

        table = m.mask_table

        def run(name, d, lanes, params, rows_fn, eager, closed=False, keep=False):
            """the decoder d over `lanes` for a.steps steps from fresh prefills; rows_fn(lane, history, drafts, step);
            closed: without the mask table; keep: the recordings of the run before stay"""
            if not keep:
                m.release_traces(force=True)  # an eager run happens with no trace alive
            d.use_trace = not eager
            m.mask_table = None if closed else table
            seen, before, asked = len(recs), dict(table.cache.stats), set()
            gens, drafts, rec = [], [], {"legal": True, "host": True, "bits": True, "binding": 0, "masked": 0, "accepted": 0}
            for l in lanes:
                with RS.section(m, "prefill"):
                    m.reset_state(drv.states[l])
                    t0, g_last = m.prefill(prompts[l], drv.states[l], mtp=True, params=S.GREEDY)
                    gens.append([int(t0)])
                    drafts.append([int(t) for t in drv.one[l].start(g_last, len(prompts[l]))])
                    del g_last
                drv._state_changed(l)
            for i in range(a.steps):
                ps = [len(prompts[l]) + len(g) - 1 for l, g in zip(lanes, gens)]
                hist = [prompts[l] + g for l, g in zip(lanes, gens)]
                rows = [rows_fn(l, h, dr, i) for l, h, dr in zip(lanes, hist, drafts)]
                masks = None if all(r is None for r in rows) else rows
                got.clear()
                got["on"] = eager
                if len(lanes) == 1:
                    e, n = d.step(gens[0][-1], drafts[0], ps[0], params=params[0], masks=None if masks is None else masks[0])
                    em, nxt = [e], [n]
                else:
                    em, nxt = d.step([g[-1] for g in gens], drafts, ps, params=params, masks=masks)
                got["on"] = False
                for x, l in enumerate(lanes):
                    toks_, rw = [int(t) for t in em[x]], rows[x] or [None] * (k + 1)
                    rec["accepted"] += len(toks_) - 1
                    for j, t in enumerate(toks_):
                        rec["legal"] &= rw[j] is not GR.UNKNOWN and GR.allows(rw[j], t)
                    real = [r for r in rw if r is not None and r is not GR.UNKNOWN]
                    rec["masked"] += bool(real)
                    asked |= {l} if real else set()
                    if eager:
                        want, clean = host_step(got, k, m.tp, ps[x], params[x], rw, lane=x)
                        rec["host"] &= want == toks_ and clean
                        if want != toks_ or not clean:
                            rec.setdefault("host_bad", []).append([i, l, toks_, want, clean])
                        lo = slice(x * (k + 1), (x + 1) * (k + 1))
                        lg, raw = got["lg"][lo], got["raw"][lo]
                        keep = ~torch.isneginf(lg)
                        rec["bits"] &= bool((lg.contiguous().view(torch.int32) == raw.contiguous().view(torch.int32))[keep].all())
                        free, _ = host_step({**got, "lg": got["raw"]}, k, m.tp, ps[x], params[x], [None] * (k + 1), lane=x)
                        n = next((j for j, (t, u) in enumerate(zip(free, toks_)) if t != u), min(len(free), len(toks_)))
                        # the first token that differs, at a row reached by both, was not permitted there
                        rec["binding"] += bool(real) and n < len(free) and n < len(toks_) and not GR.allows(rw[n], free[n])
                    gens[x] += toks_
                drafts = [[int(t) for t in n] for n in nxt]
            rec.update(gen=gens, recorded=recs[seen:])
            # sets put into the table (this check's grammar gives nearly every history a set of its own), replies with a set, steps
            rec["sets"] = {**{q: n - before[q] for q, n in table.cache.stats.items()}, "replies": len(asked), "steps": a.steps}
            m.mask_table = table
            print(name, "eager" if eager else "traced", json.dumps({q: v for q, v in rec.items() if q != "gen"}),
                  round(time.time() - t_all, 1), "s", flush=True)
            return rec

        def kept(name, t, d, lanes, params, rows_fn):
            """resident: the traced run t again, its recordings alive across the prefills"""
            if not RS.active(m):
                return True
            keys = lambda: {(id(x), key) for x in m.decoders for key in x.traces}  # noqa: E731
            had = keys()
            u = run(name + " kept", d, lanes, params, rows_fn, False, keep=True)
            st, now = RS.state(m).stats, keys()
            new = sorted(str(key) for _, key in now - had)
            out.setdefault("resident", {})[name] = {"recorded": u["recorded"], "new_keys": new, "stats": {q: st[q] for q in st}}
            return (u["gen"] == t["gen"] and u["legal"] and had <= now and len(u["recorded"]) == len(new)
                    and not st["mismatch"] and not st["capture_failed"])

        def note(name, ok, **kw):
            out["parts"][name] = {"ok": bool(ok), **kw}
            out["ok"] &= bool(ok)
            print(name, "ok" if ok else "BAD", flush=True)
            json.dump(out, open(a.out, "w"), indent=1)

        def good(e, t):
            return e["gen"] == t["gen"] and all(x["legal"] and x["host"] and x["bits"] for x in (e, t)) and e["binding"] > 0 \
                and once(t, 1)

        def once(t, n):
            return bool(t["recorded"]) and all(x["mask"] == n for x in t["recorded"])

        prm, p2 = S.SamplingParams(temperature=1.0, min_p=0.005, seed=4242), S.SamplingParams(temperature=0.8, min_p=0.02, seed=99)
        known = [k + 1, k + 1, 1, 2]
        for name, q in [x for x in (("greedy", S.GREEDY), ("sampled", prm)) if x[0] in a.parts]:
            fn = lambda l, h, dr, i: rows_of(h, dr, known[i % 4], narrow=i % 4 == 0)  # noqa: E731
            e, t = (run(name, drv.one[0], [0], [q], fn, eager) for eager in (True, False))
            note(name, good(e, t) and kept(name, t, drv.one[0], [0], [q], fn), eager=e, traced=t)
        no_sets = lambda l, h, dr, i: None  # noqa: E731
        plain = run("lanes, no sets", drv.multi, [0, 1], [prm, p2], no_sets, False, closed=True)
        if "off" in a.parts:
            off = run("lanes, no sets", drv.multi, [0, 1], [prm, p2], no_sets, False)
            note("off", plain["gen"] == off["gen"] and once(plain, 0) and once(off, 1), closed=plain, open=off)

        def narrow(l, h, dr, i):
            return rows_of(h, dr, k + 1 if i % 3 else 1, narrow=True) if l == 1 and i < a.steps - 2 else None

        if "lanes" in a.parts:
            e, t = (run("lanes", drv.multi, [0, 1], [prm, p2], narrow, eager) for eager in (True, False))
            note("lanes", good(e, t) and e["gen"][0] == plain["gen"][0] and e["gen"][1] != plain["gen"][1]
                 and e["binding"] >= 0.9 * e["masked"] and kept("lanes", t, drv.multi, [0, 1], [prm, p2], narrow),
                 eager=e, traced=t, plain=plain)
        out["table"] = dict(m.mask_table.cache.stats)
        out["dram"] = R.dram_view(mesh)
        out["trace_resident"] = RS.active(m)
        if RS.RESIDENT and not RS.active(m):  # the arm asked for residency and did not run with it
            out["ok"] = False
    finally:
        stack.close()
        R.close_mesh(mesh)
    out["wall_s"] = time.time() - t_all
    json.dump(out, open(a.out, "w"), indent=1)
    print("ok", out["ok"], round(out["wall_s"], 1), "s", flush=True)
    raise SystemExit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()
