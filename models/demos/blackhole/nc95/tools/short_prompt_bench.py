# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prompts of few new tokens beside running replies, on the served model (note "2026-12-30 - nc95 short prompt path").

Each prompt runs in both arms, one after the other in one opening: `short`, as served (tt/short_pass.py), and `long`, with the limit at 0, so that every pass has
its experts uploaded. On a revision without tt/short_pass.py both are the same.

--part times    follow-ups of --lengths new tokens on a cached conversation of --history tokens, beside --running replies; with --cold first turns of
                --cold-lengths, too; with --joined several first turns in one step (e.g. 100+200). ms: the prompt's first token; gaps: between the running replies' tokens;
                next: the --between steps of the running replies after it, ms each, and the expert cache's misses in them; others_cores: what other programs used
--part logits   the logits after the same prompts, in both arms and a second time in `short`: how far they are apart, and whether the same prompt gives the same
                bits. --keep DIR: the tokens and logits of all, for a comparison with the reference

Exit 0; 1 if a prompt recorded something, had a cached prefix fail, or gave other bits the second time; 3 after an error.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import resource
import sys
import time
import traceback

from models.demos.blackhole.nc95.tools import dp14_profile as DP
from models.demos.blackhole.nc95.tools import n38_target_run as TR
from models.demos.blackhole.nc95.tools.common import load_avg

ARMS = ("long", "short")
FRESH = 3000  # where in a text the prompts of which nothing is cached begin
now = time.perf_counter


def busy():
    """seconds that all cores of the machine worked, and those of this process"""
    f, u = [int(x) for x in open("/proc/stat").readline().split()[1:9]], resource.getrusage(resource.RUSAGE_SELF)
    return (sum(f) - f[3] - f[4]) / os.sysconf("SC_CLK_TCK"), u.ru_utime + u.ru_stime


class Bench:
    def __init__(self, a, m, be, prompts):
        self.a, self.m, self.be = a, m, be
        self.drv, self.path, self.colds = DP.Driver(a, m, be, prompts), m.cache_path, {}

    @contextlib.contextmanager
    def arm(self, name):
        short = getattr(self.path, "short", None)
        before = getattr(short, "limit", None)
        if short is not None and name == "long":
            short.limit = 0
        try:
            yield
        finally:
            if short is not None:
                short.limit = before

    def add(self, pid, P, first, nxt):
        self.drv.lanes.append({"id": pid, "P": P, "gen": [0 if first is None else int(first)], "drafts": nxt, "params": self.drv.params[pid], "verify": None})

    def conversation(self, pid, reply):
        """a cached conversation: the text's first tokens and a reply; its tokens"""
        toks, lane = self.drv.prompts[pid]["tokens"][: self.a.history], len(self.drv.lanes)
        t0, _, nxt = self.be.prefill(lane, toks, self.drv.params[pid], True, False)
        self.add(pid, len(toks), t0, nxt)
        for _ in range(reply):
            self.drv.step()
        return list(toks) + list(self.drv.lanes[-1]["gen"])

    def fresh(self, pid, n):
        """n tokens of which nothing is cached: another place of the text every time"""
        k = self.colds[pid] = self.colds.get(pid, 0) + 1
        toks = self.drv.prompts[pid]["tokens"][FRESH + 37 * k :][:n]
        assert len(toks) == n, (pid, k, n)
        return list(toks)

    def drop(self, n=1):
        for _ in range(n):
            self.drv.release_top()
            self.be.cache.forget(len(self.drv.lanes))

    def one(self, arm, pid, n, kind="follow", logits=False):
        """one prompt (kind "joined": n is a list of lengths) in one arm; its lane is free again afterwards"""
        import ttnn

        drv, be, m = self.drv, self.be, self.m
        others = len(drv.lanes)
        rec = dict(arm=arm, text=pid, n=n, kind=kind, others=others, load=load_avg())
        if kind == "follow":
            toks = self.conversation(pid, 0 if logits else self.a.reply) + list(drv.prompts[pid]["tokens"][self.a.history :][:n])
        elif kind == "first":
            toks = self.fresh(pid, n)
        else:
            toks = [self.fresh(pid, k) for k in n]
        if logits:
            pass  # no step: the cache's contents have to be the same for all arms
        elif others and kind != "follow":  # the step before, for the gap
            for _ in range(2):
                drv.step()
        elif others:
            lanes = drv.lanes
            drv.lanes = lanes[:others]
            drv.step()
            drv.lanes = lanes
        ends = [now()]
        c0, stats, short = TR.counters(m, be), dict(be.stats), getattr(self.path, "short", None)
        if kind == "follow":
            s = drv.lanes.pop()
            be.release(len(drv.lanes), emitted=s["gen"], raw=s["gen"], verify=s["verify"])
        if short is not None:
            short.reset()
        ttnn.synchronize_device(m.mesh)
        b0, t0 = busy(), now()
        with self.arm(arm):
            if kind == "joined":
                jobs = [(others + i, x, drv.params[pid], True) for i, x in enumerate(toks)]
                done = be.prefill_group(jobs, logits)
                assert done is not None, "the group failed"
                firsts = [(x[0], x[1], x[2]) for x in done]
            else:
                firsts = [be.prefill(others, toks, drv.params[pid], True, logits)]
        rec["ms"] = 1e3 * (now() - t0)
        b1 = busy()
        rec["others_cores"] = round((b1[0] - b0[0] - b1[1] + b0[1]) / (rec["ms"] / 1e3), 1)
        rec["start"] = (be.last_prefix or {}).get("start") if kind != "joined" else None
        if short is not None:
            rec["short"] = short.summary()
        for x, (first, lg, nxt) in zip(toks if kind == "joined" else [toks], firsts):
            self.add(pid, len(x), first, nxt)
        rec["first"] = [None if x[0] is None else int(x[0]) for x in firsts]
        if others and not logits:  # the next step of all, as in the server
            drv.step()
            ends.append(now())
        rec["gaps"] = [round(1e3 * (b - a), 2) for a, b in zip(ends, ends[1:])]
        rec["d"] = TR.delta(c0, TR.counters(m, be))
        rec["retries"] = sum(be.stats.get(k, 0) - stats.get(k, 0) for k in ("prefill_retries", "group_failures"))
        if logits:
            rec["logits"], rec["tokens"] = [x[1] for x in firsts], toks if kind == "joined" else [toks]
            for _ in firsts:
                drv.lanes.pop()
                be.release(len(drv.lanes), emitted=[], raw=[], verify=None)
                be.cache.forget(len(drv.lanes))
        else:
            self.drop(len(firsts))
            if others:
                c0, rec["next"] = TR.counters(m, be), []
                for _ in range(self.a.between):
                    t0 = now()
                    drv.step()
                    rec["next"].append(round(1e3 * (now() - t0), 2))
                rec["next_misses"] = TR.delta(c0, TR.counters(m, be)).get("misses")
        return rec


def kl(p, q):
    import torch

    p, q = (torch.log_softmax(x.reshape(-1).double(), 0) for x in (p, q))
    return float((p.exp() * (p - q)).sum())


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", nargs="+", default=["times"], choices=("times", "logits"))
    ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True); ap.add_argument("--keep")
    ap.add_argument("--texts", nargs="+", default=["chat8kb", "tools8ka", "code8kb"])
    ap.add_argument("--running", nargs="*", default=["chat2k", "math2k", "code2k"], help="the replies that run beside")
    ap.add_argument("--lengths", type=int, nargs="*", default=[16, 50, 100, 200, 350, 500, 1000])
    ap.add_argument("--cold-lengths", type=int, nargs="*", default=[]); ap.add_argument("--joined", nargs="*", default=[])
    ap.add_argument("--arms", nargs="+", default=list(ARMS), choices=ARMS); ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--history", type=int, default=2000); ap.add_argument("--reply", type=int, default=24, help="steps of the conversation's own reply before the follow-up")
    ap.add_argument("--between", type=int, default=8, help="steps of the running replies after each prompt")
    for k, v in dict(seed=1226, lanes=4, depth=2, pool=524_288, trace_mb=192).items():
        ap.add_argument("--" + k.replace("_", "-"), type=int, default=v)
    ap.add_argument("--dry", action="store_true", help="stops before the cards are opened")
    a = ap.parse_args(argv)
    a.grammar = a.fit_check = True
    prompts = {p["id"]: p for p in json.load(open(a.prompts))}
    cases = [("follow", n) for n in a.lengths] + [("first", n) for n in a.cold_lengths] + [("joined", [int(x) for x in j.split("+")]) for j in a.joined]
    assert {*a.texts, *a.running} <= set(prompts), {*a.texts, *a.running} - set(prompts)
    assert all(len(prompts[t]["tokens"]) >= a.history + max(a.lengths, default=0) for t in a.texts)
    assert all(len(n) + len(a.running) <= a.lanes for kind, n in cases if kind == "joined"), "more prompts than lanes"
    per_rep = sum(1 if kind == "first" else len(n) if kind == "joined" else 0 for kind, n in cases)
    most = max((max(n) if kind == "joined" else n for kind, n in cases if kind != "follow"), default=0)
    short = [t for t in a.texts if per_rep and len(prompts[t]["tokens"]) < FRESH + 37 * per_rep * (a.reps + 1) + most]
    assert not short, f"texts with too few tokens for so many different prompts: {short}"
    if a.dry:
        print("dry", cases, a.texts, a.running)
        return 0
    out, mesh, m, be, t0 = dict(args=vars(a), load_start=load_avg(), runs=[], logits=[], error=None, bad=[]), None, None, None, time.time()
    try:
        mesh, m, be, out["open"] = TR.open_target(a)
        b = Bench(a, m, be, prompts)
        for i in a.running:
            b.drv.admit(i)
        for _ in range(40 if a.running else 0):
            b.drv.step()

        gc.collect()
        gc.freeze()  # as vLLM does when its engine has started

        def look(r):
            if r["d"].get("captures") or r["retries"]:
                out["bad"].append({k: r[k] for k in ("arm", "text", "n", "kind", "retries", "d")})
        if "times" in a.part:
            for rep in range(-1, a.reps):  # -1: everything once, not counted
                for i, t in enumerate(a.texts if rep >= 0 else a.texts[:1]):
                    for kind, n in cases:
                        used = dict(b.colds)
                        for arm in a.arms if (rep + i) % 2 else a.arms[::-1]:
                            b.colds = dict(used)  # the same tokens in every arm
                            r = b.one(arm, t, n, kind)
                            r["rep"] = rep
                            look(r)
                            out["runs"].append(r)
                            print(rep, arm, t, kind, n, "ms", round(r["ms"], 1), "gap", max(r["gaps"], default=0), "others", r["others_cores"], {k: v for k, v in r.get("short", {}).items() if k != "forms"}, flush=True)
                    json.dump(out, open(a.out, "w"), default=str)
        if "logits" in a.part:
            import torch

            for t in a.texts:
                for kind, n in cases:
                    got = {}
                    for arm in (*a.arms, "short again"):
                        b.colds = {}  # the same tokens in every arm
                        got[arm] = b.one(arm.split()[0], t, n, kind, logits=True)
                    lg = {arm: [x.reshape(-1).float() for x in r.pop("logits")] for arm, r in got.items()}
                    tokens = [r.pop("tokens") for r in got.values()]
                    assert tokens[1:] == tokens[:-1], "other tokens in another arm"
                    for r in got.values():
                        look(r)
                    q = dict(text=t, kind=kind, n=n, passes=got["short"]["short"]["passes"], long_passes=got["long"]["short"]["passes"], kl=[kl(x, y) for x, y in zip(lg["long"], lg["short"])],
                             tops=[[int(x.argmax()) for x in v] for v in lg.values()], again=all(torch.equal(x, y) for x, y in zip(lg["short"], lg["short again"])))
                    if not q["again"]:
                        out["bad"].append(q)
                    out["logits"].append(q)
                    print("logits", q, flush=True)
                    if a.keep:
                        os.makedirs(a.keep, exist_ok=True)
                        torch.save(dict(lg, tokens=tokens[0]), f"{a.keep}/{t}_{kind}_{n}.pt")
        from models.demos.blackhole.nc95.tt import residency as RS

        out["residency"] = dict(RS.state(m).stats)
        if out["residency"].get("mismatch"):
            out["bad"].append(out["residency"])
        out["programs"] = m.mesh.num_program_cache_entries()
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        out.update(load_end=load_avg(), wall_s=round(time.time() - t0, 1))
        json.dump(out, open(a.out, "w"), default=str)
        print("short_prompt_bench", "error " + out["error"] if out["error"] else "ok" if not out["bad"] else f"BAD {out['bad'][:3]}", "wall", out["wall_s"], "load", out["load_end"], flush=True)
        if mesh is not None:
            TR.close_target(mesh, m, be)
    return 3 if out["error"] else int(bool(out["bad"]))


if __name__ == "__main__":
    sys.exit(main())
