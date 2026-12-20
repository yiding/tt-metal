# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N45 gate: a seeded sampled request gives the same tokens whatever its lane and partner (tt/lanes.LaneDriver).

One model load (lanes 2). Per MTP mode (off: Decoder / LaneDecoder; on: SpecDecoder / LaneSpecDecoder at --depth), the
test request X (prompt --x, seed --seed) runs in five arms:
  b1_l0 / b1_l1   X alone through lane 0's / lane 1's B=1 decoder;
  L0              LaneDriver.run([X, Y]): X on lane 0, partner Y (prompt --y, other seed, --partner-new tokens);
  L1              LaneDriver.run([Y, X]): X on lane 1 with the partner busy, then alone once Y is done;
  dup             LaneDriver.run([X, X]): the same prompt and seed on both lanes (both copies reported).
Reported per arm: X's tokens, the first token index that differs from b1_l0, and the token index where X's decoder
first switched (paired "B" step -> alone "1" step). Pass:
  MTP off   every arm == b1_l0 (all tokens);
  MTP on    b1_l1 == b1_l0, both dup copies equal, and every arm == b1_l0: all tokens with N45b's shared draft laws
            (NC95_SHARED_LAWS, default on); with NC95_SHARED_LAWS=0 (or pre-N45b) only up to X's first decoder switch
            (the new decoder then accepts the drafts as point masses for one step: other draws, same law).

    /data/tools/tt-hw -n nc95-n45 .../paged/hwguard.sh 1800 python models/demos/blackhole/nc95/tools/n45_lane_seed_gate.py \
        --prompts /data/q38fn-ws/validation/nc95-n13/bench_prompts.json --out g.json
    sim: TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so NC95_MIN_BUCKET=32 ... --blocks 0 --prompts '' --max-new 6
"""

import argparse
import json
import time

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def first_div(a, b):
    return next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None if len(a) == len(b) else min(len(a), len(b)))


def switch_at(seq):
    """the token count of X when its first paired ("B") -> alone ("1") switch happened (None: no switch)"""
    n = 1  # the prefill's first token
    prev = None
    for s in seq["steps"]:
        if prev == "B" and s["mode"] == "1":
            return n
        prev = s["mode"]
        n += s["emitted"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default="", help="bench prompts json ([{id, tokens, ...}]); '' = the N1 corpus")
    ap.add_argument("--x", default="code")
    ap.add_argument("--y", default="capital")
    ap.add_argument("--prompt-len", type=int, default=0, help="truncate prompts (sim)")
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--partner-new", type=int, default=0, help="partner tokens (0 = max_new // 3)")
    ap.add_argument("--seed", type=int, default=0x4E3445)
    ap.add_argument("--partner-seed", type=int, default=0x5EED)
    ap.add_argument("--modes", nargs="*", default=["off", "on"])
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--blocks", type=int, nargs="*", default=None)
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--eager", action="store_true", help="no traces (sim)")
    ap.add_argument("--trace-mb", type=int, default=R.TRACE_MB)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.prompts:
        P = {p["id"]: p["tokens"] for p in json.load(open(a.prompts))}
    else:
        P = {c["id"]: c["tokens"] for c in json.load(open(CORPUS))}
    x_toks, y_toks = P[a.x], P[a.y]
    if a.prompt_len:
        x_toks, y_toks = x_toks[: a.prompt_len], y_toks[: max(8, a.prompt_len - 5)]
    px = S.SamplingParams(temperature=S.RECOMMENDED.temperature, min_p=S.RECOMMENDED.min_p, seed=a.seed)
    py = S.SamplingParams(temperature=S.RECOMMENDED.temperature, min_p=S.RECOMMENDED.min_p, seed=a.partner_seed)
    ny = a.partner_new or max(2, a.max_new // 3)
    X = {"id": "X", "tokens": x_toks, "max_new": a.max_new, "params": px}
    X2 = dict(X, id="X2")
    Y = {"id": "Y", "tokens": y_toks, "max_new": ny, "params": py}
    out = {"args": vars(a), "load_start": load_avg(), "modes": {}}
    t_all = time.time()
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    from models.demos.blackhole.nc95.tt.lanes import LaneDriver
    from models.demos.blackhole.nc95.tt.model import NC95Device

    ok_all = True
    try:
        kw = {} if a.blocks is None else dict(blocks=a.blocks, load_mtp=True, load_head=True)
        m = NC95Device(mesh, max_ctx=a.max_ctx, lanes=2, **kw)
        out["model_load_s"] = getattr(m, "load_s", None)
        states = [m.new_state(mtp=True) for _ in range(2)]  # shared by both drivers (allocated before any capture)
        for mode in a.modes:
            spec = mode == "on"
            m.release_traces()  # no allocation while a captured trace is alive
            d = LaneDriver(m, spec=spec, depth=a.depth if spec else None, use_trace=not a.eager, states=states)
            states = d.states
            arms = {}
            for l in (0, 1):  # X alone on lane l's B=1 decoder
                seq = d._admit(l, X)
                while not d._done(seq):
                    p = seq["P"] + len(seq["gen"]) - 1
                    if spec:
                        e, seq["drafts"] = d.one[l].step(seq["gen"][-1], seq["drafts"], p, params=px)
                    else:
                        e = [int(d.one[l].step([seq["gen"][-1]], p, params=px)[0])]
                    seq["steps"].append({"mode": "1", "emitted": len(e)})
                    d._emit(seq, e)
                arms[f"b1_l{l}"] = seq
            for name, reqs in (("L0", [X, Y]), ("L1", [Y, X]), ("dup", [X, X2])):
                res = {s["id"]: s for s in d.run(reqs)}
                arms[name] = res["X"]
                if name == "dup":
                    arms["dup2"] = res["X2"]
            ref = arms["b1_l0"]["gen"]
            r = {}
            for name, s in arms.items():
                fd, sw = first_div(s["gen"], ref), switch_at(s)
                r[name] = {"lane": s["lane"], "n": len(s["gen"]), "same": s["gen"] == ref, "first_div": fd,
                           "switch_at": sw, "steps_paired": sum(t["mode"] == "B" for t in s["steps"]),
                           "steps_alone": sum(t["mode"] == "1" for t in s["steps"]), "gen": s["gen"]}
            if spec:
                from models.demos.blackhole.nc95.tt import lanes as LN

                ok = r["b1_l1"]["same"] and arms["dup"]["gen"] == arms["dup2"]["gen"]
                for name in ("L0", "L1", "dup", "dup2"):
                    fd, sw = r[name]["first_div"], r[name]["switch_at"]
                    r[name]["ok_until_switch"] = fd is None or (sw is not None and fd >= sw)
                    # N45b (shared draft laws, NC95_SHARED_LAWS default on): every token, switches included
                    ok &= r[name]["same"] if LN.SHARED_LAWS else r[name]["ok_until_switch"]
                r["shared_laws"] = LN.SHARED_LAWS
            else:
                ok = all(v["same"] for v in r.values())
            r["ok"] = bool(ok)
            ok_all &= ok
            out["modes"][mode] = r
            print("mode", mode, json.dumps({k: ({x: y for x, y in v.items() if x != "gen"} if isinstance(v, dict) else v)
                                            for k, v in r.items()}), flush=True)
            d.release()
        m.release_traces()
    finally:
        R.close_mesh(mesh)
    out["ok"] = bool(ok_all)
    out["wall_s"] = time.time() - t_all
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)
    print("ok", ok_all, "wall", out["wall_s"], flush=True)
    raise SystemExit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
