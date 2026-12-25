# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N53: what the mask program costs a plain sampled spec step (user: a plain step must not get slower). One open; per
batch the arms alternate, closed / open / closed / open: "closed" records the step without the mask program (no mask
table), "open" records it with the program and every index word 0 (tt/grammar.step_mask). Every arm starts from the same
prompt and seeds with nothing recorded, so all arms must emit the same tokens.

Per arm: median host-loop step (ms) over --reps traced steps, then median blocking replay of the recorded step. Proof of
the arm: the mask programs and all programs in the recording (closed 0; open 1, one program more in all).
Exit 0 ok; 1 a wrong arm (programs, tokens, key bucket); 4 the open arms' host step costs more than the closed-closed
spread, or the host step or replay more than --limit ms.

    python n53_step_arms.py --out f.json        (under tt-hw + hwguard)
"""

import argparse
import contextlib
import json
import statistics
import time

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S

ARMS = ("closed", "open", "closed", "open")


@contextlib.contextmanager
def recordings():
    """yields a list that gets {"mask", "programs"} per trace captured inside: its mask programs and all its programs"""
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import logit_mask

    out, on = [], []
    begin, end, run, ids = ttnn.begin_trace_capture, ttnn.end_trace_capture, logit_mask.run, ttnn._ttnn.get_device_operation_id

    def begin_(*a, **k):
        on[:] = [0, int(ids())]
        return begin(*a, **k)

    def end_(*a, **k):
        out.append({"mask": on[0], "programs": int(ids()) - on[1]})
        on.clear()
        return end(*a, **k)

    def run_(*a, **k):
        if on:
            on[0] += 1
        return run(*a, **k)

    ttnn.begin_trace_capture, ttnn.end_trace_capture, logit_mask.run = begin_, end_, run_
    try:
        yield out
    finally:
        ttnn.begin_trace_capture, ttnn.end_trace_capture, logit_mask.run = begin, end, run


def verdict(arms, limit: float):
    """(exit code, summary) of one batch's four arms (dicts with arm, rec, tokens, same_bucket, step_ms, replay_ms)"""
    c, o = ([a for a in arms if a["arm"] == x] for x in ("closed", "open"))
    sane = (all(len(a["rec"]) == 1 and a["same_bucket"] for a in arms)
            and all(a["rec"][0]["mask"] == (a["arm"] == "open") for a in arms)
            and len({a["rec"][0]["programs"] - a["rec"][0]["mask"] for a in arms}) == 1
            and all(a["tokens"] == arms[0]["tokens"] for a in arms))
    s = {"arms_ok": sane}
    for k in ("step_ms", "replay_ms"):
        cv, ov = [a[k] for a in c], [a[k] for a in o]
        s[k] = {"closed": cv, "open": ov, "added": statistics.mean(ov) - statistics.mean(cv), "spread": max(cv) - min(cv)}
    slow = s["step_ms"]["added"] > s["step_ms"]["spread"] or max(s[k]["added"] for k in ("step_ms", "replay_ms")) > limit
    s["slower"] = slow
    return (0 if not slow else 4) if sane else 1, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", default="/data/q38fn-ws/validation/nc95-dp11/prompts.json")
    ap.add_argument("--id", default="ctx8k")
    ap.add_argument("--plen", type=int, default=7680, help="warm + timed steps + replays stay in the 8192-key bucket")
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--warm", type=int, default=8)
    ap.add_argument("--batches", type=int, nargs="*", default=[1, 2])
    ap.add_argument("--limit", type=float, default=0.03)
    a = ap.parse_args()
    toks = next(p for p in json.load(open(a.prompts)) if p["id"] == a.id)["tokens"][: a.plen]
    assert a.plen + 3 * (a.warm + 4 + 2 * a.reps) < 8192, "the run would leave the key bucket"
    out, code = {"args": vars(a), "load_start": load_avg(), "batches": {}}, 0
    mesh = R.open_mesh(2, trace_region_size=R.TRACE_MB << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.lanes import LaneDriver
    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        m = NC95Device(mesh, max_ctx=9216, lanes=2)
        table = m.open_masks()
        drv = LaneDriver(m, spec=True)
        prm = [S.SamplingParams(temperature=1.0, min_p=0.005, seed=20261219 + 7919 * l) for l in range(2)]

        def arm(name, B):
            m.release_traces()
            m.mask_table = table if name == "open" else None  # (nothing recorded is alive: the next capture is the arm's)
            seqs = [drv._admit(l, {"id": f"lane{l}", "tokens": toks, "max_new": 1000, "params": prm[l]}) for l in range(B)]
            for l in range(B):
                drv._state_changed(l)
            d = drv.one[0] if B == 1 else drv.multi

            def step():
                ps = [s["P"] + len(s["gen"]) - 1 for s in seqs]
                if B == 1:
                    e, n = d.step(seqs[0]["gen"][-1], seqs[0]["drafts"], ps[0], params=prm[0])
                    em, nd = [e], [n]
                else:
                    em, nd = d.step([s["gen"][-1] for s in seqs], [s["drafts"] for s in seqs], ps, params=prm)
                for s, e, n in zip(seqs, em, nd):
                    s["gen"] += [int(t) for t in e]
                    s["drafts"] = n

            with recordings() as rec:
                for _ in range(a.warm):
                    step()
                key, walls = d.cur, []
                for _ in range(a.reps):
                    t = time.time()
                    step()
                    walls.append(1e3 * (time.time() - t))
            (tid, _), = d.traces.values()
            rep = []
            for _ in range(a.reps):  # last: they advance the device past the host
                t = time.time()
                ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                rep.append(1e3 * (time.time() - t))
            r = {"arm": name, "rec": list(rec), "same_bucket": d.cur == key, "key": str(key), "step_ms": statistics.median(walls),
                 "replay_ms": statistics.median(rep), "step_ms_all": walls, "replay_ms_all": rep, "load": load_avg(),
                 "tokens": [s["gen"] for s in seqs]}
            print("B", B, name, "recorded", r["rec"], "step %.3f replay %.3f" % (r["step_ms"], r["replay_ms"]), r["load"], flush=True)
            return r

        for B in a.batches:
            arms = [arm(n, B) for n in ARMS]
            c, s = verdict(arms, a.limit)
            code = 1 if 1 in (c, code) else max(c, code)
            out["batches"][str(B)] = {"summary": s, "arms": arms}
            print("B", B, "summary", json.dumps(s), flush=True)
            json.dump(out, open(a.out, "w"))
        m.release_traces()
    finally:
        R.close_mesh(mesh)
    out["exit"], out["load_end"] = code, load_avg()
    json.dump(out, open(a.out, "w"))
    print("exit", code, flush=True)
    raise SystemExit(code)


if __name__ == "__main__":
    main()
