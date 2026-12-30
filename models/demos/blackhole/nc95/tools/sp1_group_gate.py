# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""SP1: several short prompts prefilled in lockstep (NC95_PREFILL_JOIN) against the same prompts one after another, on
the server's own stack in the target configuration: the vLLM adapter (nc95_vllm_core.NC95VLLMAdapter) over the device
backend, called as the plugin calls it. The note 2026-12-26 - nc95 sp1 prompts in lockstep has the design.

--mode check   bits. One process per arm, the same rounds in both: prompts with cold, own, lane, host and copied starts,
               20 to 2000 new tokens, on histories up to 120k; after each round's prompts, --steps decode steps of all
               its streams, then they end. Recorded per prompt: first token, h_last, the drafter's hidden row, start;
               per lane: the GDP states and the KV rows; per stream: every token; the program cache, the residency
               counters. With the switch off each prompt is a step of its own (today's schedule, with no decode step
               between so that both arms see the same expert cache); with it on they are one call. --ref: the other
               arm's json; the run then also has to equal it. A joined pass
               of more new rows than tt/short_pass.py's limit has its experts uploaded, though each prompt alone would take the
               short way: in these rounds the arm with the switch off is held on the long way, too, so that the bits compare
               the joining alone (verdict ways: each round took the way that the sum of its rows says). --poison nan / big: free memory, free pool blocks and stale
               verify scratch filled before every prefill and step (tools/pad_poison_gate.py).
--mode time    seconds. One process with the switch on; each point off / on / on / off, --reps times: k follow-ups on
               8192 cached tokens arrive together while one reply runs (none at 4 prompts). off: one prompt per step, a
               decode step of all live streams between; on: one step. Per point: each prompt's first token, the longest
               pause of the running reply.

Exit 0 pass, 3 fail.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
import traceback
from types import SimpleNamespace

from models.demos.blackhole.nc95.tools import n38_target_run as TR
from models.demos.blackhole.nc95.tools.common import load_avg

LANES, DEPTH, GRID = 4, 2, 8192


class Texts:
    """slices of one long text, none overlapping an earlier one"""

    def __init__(self, tokens):
        self.tokens, self.at = [int(t) for t in tokens], 0

    def take(self, n: int) -> list:
        if self.at + n > len(self.tokens):
            raise ValueError(f"the text ends at {len(self.tokens)}, {self.at} used, {n} more asked for")
        self.at += n
        return self.tokens[self.at - n : self.at]


class Stream:
    def __init__(self, sid, prompt, sampled=True, seed=0, host=False):
        self.id, self.prompt, self.sampled, self.seed, self.host = sid, list(prompt), sampled, int(seed), host
        self.gen, self.drafts, self.count, self.slot = [], [], 1, None

    def history(self):
        return self.prompt + self.gen


def params(rows):
    """TTMinPSamplingParams rows as the plugin fills them (rows: Stream or None)"""
    on = [s is not None and s.sampled for s in rows]
    n = len(rows)
    from models.demos.blackhole.nc95.tools import nc95_vllm_core as core

    return SimpleNamespace(temperature=[1.0 if x else 0.0 for x in on], top_k=[core.VOCAB] * n, top_p=[1.0] * n,
                           presence_penalty=[0.0] * n, frequency_penalty=[0.0] * n, repetition_penalty=[1.0] * n,
                           seed=[s.seed if x else -1 for s, x in zip(rows, on)], enable_log_probs=[False] * n,
                           min_p=[0.005 if x else 0.0 for x in on])


class Server:
    """the plugin's calls on the adapter: slots, a prefill step of one or several prompts, a decode step of all"""

    def __init__(self, ad, k: int, before=None):
        self.ad, self.k, self.slots, self.before = ad, k, [None] * LANES, before or (lambda kind: None)

    def prefill(self, streams) -> None:
        import torch

        free = [i for i, s in enumerate(self.slots) if s is None]
        for s, slot in zip(streams, free, strict=False):
            s.slot = slot
        assert len(free) >= len(streams)
        T = max(len(s.prompt) for s in streams)
        tokens = torch.tensor([s.prompt + [0] * (T - len(s.prompt)) for s in streams])
        host = streams[0].host
        assert all(s.host == host for s in streams)
        out = self.ad.prefill_forward(tokens=tokens, prompt_lens=[len(s.prompt) for s in streams],
                                      empty_slots=[s.slot for s in streams], sampling_params=None if host else params(streams))
        for r, s in enumerate(streams):
            self.slots[s.slot] = s
            s.logits = out[r, 0].clone() if host else None
            s.gen = [int(out[r, 0].argmax()) if host else int(out[r, 0])]
            s.drafts, s.count = [], 1

    def decode(self) -> None:
        import torch

        live = [s for s in self.slots if s is not None]
        verify = any(s.drafts or s.count > 1 for s in live)
        width = self.k + 1 if verify else 1
        tokens = torch.zeros((LANES, width), dtype=torch.int64)
        pos = torch.full((LANES, width), -1, dtype=torch.int64)
        valid, counts = torch.zeros(LANES, dtype=torch.int64), torch.ones(LANES, dtype=torch.int64)
        for s in live:
            p = len(s.prompt) + len(s.gen) - 1
            tokens[s.slot, 0], pos[s.slot] = s.gen[-1], torch.arange(p, p + width)
            if verify:
                tokens[s.slot, 1 : 1 + len(s.drafts)] = torch.tensor(s.drafts, dtype=torch.int64)
                valid[s.slot], counts[s.slot] = len(s.drafts), s.count
        self.before("step")
        kw = dict(spec_mode="argmax_ids", num_valid_drafts=valid, accepted_counts=counts) if verify else {}
        r = self.ad.decode_forward(tokens=tokens, start_pos=pos if verify else pos[:, 0], sampling_params=params(self.slots), **kw)
        block = torch.full((LANES, self.k + 1), -1, dtype=torch.int64)
        where, n = block.clone(), torch.zeros(LANES, dtype=torch.int64)
        for s in live:
            if verify:
                ans, a = r.argmax_ids[s.slot].tolist(), 0
                while a < len(s.drafts) and ans[a] == s.drafts[a]:
                    a += 1
                com = [int(t) for t in ans[: a + 1]]
            else:
                com = [int(r[s.slot, 0])]
            p = len(s.prompt) + len(s.gen)
            block[s.slot, : len(com)], where[s.slot, : len(com)] = torch.tensor(com), torch.arange(p, p + len(com))
            n[s.slot], s.count = len(com), len(com)
            s.gen += com
        prop = self.ad.propose_draft_tokens(self.k, block, where, n)
        for s in live:
            s.drafts = prop.draft_token_ids[s.slot, : int(prop.num_valid[s.slot])].tolist()

    def end(self, streams) -> None:
        for s in streams:
            self.ad.release_request(s.slot)
            self.slots[s.slot] = None


# ------------------------------------------------------------------------------------------------------- what a prompt left
def sha(t) -> str:
    import torch

    return hashlib.sha1(t.contiguous().view(-1).view(dtype=torch.uint8).numpy().tobytes()).hexdigest()[:20]


class Capture:
    """h_last and the drafter's hidden row of each prompt, read back where the model has them"""

    def __init__(self, m, be, ad):
        import ttnn

        self.got = {}
        lane = lambda st: next(i for i, s in enumerate(be.states) if s is st)  # noqa: E731
        host = lambda t: sha(ttnn.to_torch(ttnn.get_device_tensors(t)[0])[0, 0, :1])  # noqa: E731  (row 0: the rest is padding)
        first, admit, be_starts = m._first_token, ad._admit, []

        def first_token(h, row, st, prm, P):
            t0 = first(h, row, st, prm, P)
            self.got.setdefault(lane(st), {}).update(P=P, h_last=host(st["h_last"]))
            return t0

        def admitted(req, result, host_, out, api_seed, started, prefix, note):
            r = self.got.setdefault(req.lane, {})
            r.update({k: (prefix or {}).get(k) for k in ("mode", "start")}, slot=req.slot, lane=req.lane)
            return admit(req, result, host_, out, api_seed, started, prefix, note)

        m._first_token, ad._admit = first_token, admitted
        for i, d in enumerate(be.one):
            be_starts.append(d.start)

            def start(g, P, i=i, real=d.start):
                self.got.setdefault(i, {})["drafter"] = host(g)
                return real(g, P)

            d.start = start

    def take(self) -> dict:
        """slot -> what its prompt left"""
        got, self.got = self.got, {}
        return {r["slot"]: r for r in got.values()}


def settle_idle(m, be) -> None:
    """the last step of a finished reply may have left its GDP commit pending (N29), and then nobody can read the state"""
    from models.demos.blackhole.nc95.tt import residency as RS
    from models.demos.blackhole.nc95.tt.prefix_store import gdp_states, settle

    with RS.section(m, "release"):
        settle([s for st in be.states for s in gdp_states(m, st)])


def store_points(be) -> list:
    return sorted([p.h, p.key.hex() if isinstance(p.key, bytes) else str(p.key), p.kind]
                  for p in (e.point for e in be.cache.store.entries.values()))


# ------------------------------------------------------------------------------------------------------- the rounds
# name, groups expected with the switch on (their sizes), the starts that its prompts must have between them
ROUNDS = (("cold4", [4], {"cold"}), ("follow", [4], {"own", "copy", "cold"}), ("deep", [3], set()),
          ("host", [3], {"host"}), ("grid", [2], set()), ("shared", [2], set()), ("logits", [2], {"cold"}),
          ("equal4", [4], {"cold"}))
MODES = {"cold", "own", "lane", "host", "copy"}  # over all rounds
ROWS = dict(cold4=2920, follow=820, deep=495, host=500, grid=420, shared=500, logits=210, equal4=1000)  # new rows of a round's largest joined pass, about


def goes_short(name: str, limit: int) -> bool:
    """whether the joined passes of a round take the short way (tt/short_pass.py): the sum of their new rows decides"""
    return ROWS[name] <= limit


def check(a, m, be, ad, out):
    import torch

    from models.demos.blackhole.nc95.tools import pad_poison_gate as PG

    P = {p["id"]: p["tokens"] for p in json.load(open(a.prompts))}
    text = Texts(P["ctx262k"])
    cap = Capture(m, be, ad)
    # (null_block False: the pool's block 0 is read as zeros by design; it is checked to be zero at the end instead)
    dev = PG.Device(None if a.fake_mesh else m.mesh, m, be, null_block=False)
    pz = PG.Poisoner(dev, PG.POISON[a.poison])
    srv = Server(ad, DEPTH, pz.before)
    if pz.on:  # before each prompt or group, on the lanes it will use
        one, many = be.prefill, be.prefill_group

        def prefill(lane, *x, **k):
            pz.before("chunk", lane=lane, first_chunk=True)
            return one(lane, *x, **k)

        def group(jobs, logits):
            for lane, *_ in jobs:
                pz.before("chunk", lane=lane, first_chunk=True)
            return many(jobs, logits)

        be.prefill, be.prefill_group = prefill, group
    out["poison_stats"] = pz.stats
    old, seen = {}, set()

    def alone(sid, tokens, steps):
        s = Stream(sid, tokens, sampled=False)
        srv.prefill([s])
        for _ in range(steps):
            srv.decode()
        srv.end([s])
        settle_idle(m, be)
        cap.take()
        old[sid] = s
        return s

    def host_only(tokens):
        """the lane that holds this history gives its blocks back: the history goes to the host"""
        lane, pool = be.choose_lane(tokens, list(range(LANES)), True), m._pools.pool
        r0 = pool.stats["idle_release_rows"]
        pool._release_idle(lane)
        m._pools.sync()
        return pool.stats["idle_release_rows"] - r0

    def streams(name):
        t, st = text.take, lambda i, x, sampled=True, **k: Stream(f"{name}.{i}", x, sampled, seed=1000 + i, **k)  # noqa: E731
        if name == "cold4":
            return [st(0, t(20)), st(1, t(200), False), st(2, t(700)), st(3, t(2000))]
        if name == "follow":  # one stream's history twice (own lane, then a copy), a prompt without its reply, a cold one
            h2, h3 = old["cold4.2"], old["cold4.3"]
            return [st(0, h2.history() + t(193)), st(1, h2.history() + t(60), False), st(2, h3.prompt + t(500)), st(3, t(64))]
        if name == "deep":
            x, y = alone("h32k", t(32_900), 8), alone("h120k", t(121_000), 8)
            return [st(0, x.history() + t(300)), st(1, y.history() + t(150), False), st(2, t(40))]
        if name == "host":
            x = old["deep.0"].history()
            out["released_rows"] = host_only(x)
            return [st(0, x + t(100)), st(1, t(200)), st(2, t(200), False)]
        if name == "grid":
            x = alone("h8100", t(8100), 4)
            return [st(0, x.history() + t(500)), st(1, t(300), False)]
        if name == "shared":  # 1 starts at 0's end, so it waits for it; 2 joins it
            x = t(400)
            return [st(0, x), st(1, x + t(50), False), st(2, t(100))]
        if name == "logits":
            return [st(0, t(120), host=True), st(1, t(90), host=True)]
        return [st(i, t(250), False) for i in range(4)]

    out["rounds"], out["info"] = {}, {}
    for name, want, modes in ROUNDS:
        if a.rounds and name not in a.rounds:
            continue
        ss = streams(name)
        c0, n0 = TR.counters(m, be), dict(ad.counters)
        short = m.cache_path.short
        limit, p0, brief = short.limit, short.passes, goes_short(name, short.limit)
        if ad.join_limits is None and not brief:  # alone they'd have few enough rows: the same way as the joined pass, whose bits are compared
            short.limit = 0
        t0 = time.time()
        if ad.join_limits is not None:
            srv.prefill(ss)
        else:
            for s in ss:
                srv.prefill([s])
        t1 = time.time()
        short.limit, passes = limit, short.passes - p0
        got = cap.take()
        rec = {"prompts": {s.id: {k: got[s.slot].get(k) for k in ("P", "start", "mode", "lane", "h_last", "drafter")}
                           for s in ss}, "first": {s.id: s.gen[0] for s in ss}, "points": store_points(be),
               "gdp": PG.gdp_digest(m, be), "kv": PG.kv_digest(m, be)}
        if ss[0].host:
            rec["logits"] = {s.id: sha(s.logits.float()) for s in ss}
            assert all(torch.isfinite(s.logits).all() for s in ss)
        else:
            for _ in range(a.steps):
                srv.decode()
            rec["tokens"] = {s.id: s.gen for s in ss}
        srv.end(ss)
        settle_idle(m, be)
        rec["gdp_after"] = PG.gdp_digest(m, be)
        old.update({s.id: s for s in ss})
        d = TR.delta(c0, TR.counters(m, be))
        rec["cache"] = {k: d.get(k) for k in ("hits", "misses", "admissions", "evictions", "dropped")}
        out["rounds"][name] = rec
        n = {k: ad.counters.get(k, 0) - n0.get(k, 0) for k in ("prefill_groups", "prefill_joined")}
        mine = {r["mode"] for r in rec["prompts"].values()}
        seen |= mine
        out["info"][name] = {**n, "prefill_s": round(t1 - t0, 3), "uploads": d.get("stream_uploads"), "want": want,
                             "short_passes": passes, "way_ok": (passes > 0) is brief and (not brief or not d.get("stream_uploads")),
                             "groups_ok": n == ({"prefill_groups": len(want), "prefill_joined": sum(want)}
                                                if ad.join_limits is not None else dict.fromkeys(n, 0)),
                             "modes_ok": modes <= mine, "captures": d.get("captures"), "mismatch": d.get("mismatch")}
        print("SP1 round", name, json.dumps(out["info"][name]), {k: (v["mode"], v["start"]) for k, v in rec["prompts"].items()},
              flush=True)
    out["modes"] = sorted(str(x) for x in seen)
    out["kv_end"] = PG.kv_digest(m, be)
    out["group_failures"] = be.stats.get("group_failures", 0)
    v = out["verdict"]
    v["groups"] = all(i["groups_ok"] for i in out["info"].values()) and not out["group_failures"]
    v["starts"] = all(i["modes_ok"] for i in out["info"].values()) and (bool(a.rounds) or MODES <= seen)
    v["ways"] = all(i["way_ok"] for i in out["info"].values())
    nb = out["null_block"] = dev.null_check()
    v["null_zero"] = not nb["bad"] and nb["checked"] > 0
    v["no_recording"] = not any(i["captures"] or i["mismatch"] for i in out["info"].values())
    if pz.on:
        v["fill_full"] = (set(pz.stats["coverage"]) == {"DRAM", "L1"} and all(c.get("readback_ok") for c in pz.stats["coverage"].values())
                          and all(x == 0 for x in pz.stats["unfilled_max"].values()))
    if a.peak and ad.join_limits is not None:
        peak(m, srv, text, out)


def peak(m, srv, text, out):
    """the DRAM that a group with 8192 rows of forms takes at most, against one pass of 8192 rows"""
    import ttnn
    from ttnn._ttnn import graph as G

    from models.demos.blackhole.nc95.tools.n26_seg_peak import Scopes, peak_of

    banks = int(ttnn.get_memory_view(m.mesh, ttnn.BufferType.DRAM).num_banks)
    r = out["peak"] = {}
    n0 = srv.ad.counters.get("prefill_groups", 0)
    with Scopes():
        for name, sizes in (("one_8192", [8192]), ("group_4x2000", [2000] * 4)):
            ss = [Stream(f"{name}.{i}", text.take(n), False) for i, n in enumerate(sizes)]
            G.begin_graph_capture(G.RunMode.NORMAL)
            try:
                srv.prefill(ss)
            finally:
                g = G.end_graph_capture()
            pk, top, net = peak_of(g, banks)
            r[name] = {"peak_mb": round(pk / 1e6, 1), "net_mb": round(net / 1e6, 1), "top": top}
            srv.end(ss)
    r["grouped"] = srv.ad.counters.get("prefill_groups", 0) - n0
    out["verdict"]["peak"] = r["grouped"] == 1 and 0 < r["group_4x2000"]["peak_mb"] <= r["one_8192"]["peak_mb"]
    print("SP1 peak", json.dumps({k: v if isinstance(v, int) else v["peak_mb"] for k, v in r.items()}), flush=True)


def differences(x, y, path="") -> list:
    if isinstance(x, dict) and isinstance(y, dict):
        return [d for k in sorted(set(x) | set(y))
                for d in ([f"{path}/{k} missing"] if k not in x or k not in y else differences(x[k], y[k], f"{path}/{k}"))]
    if isinstance(x, list) and isinstance(y, list) and len(x) == len(y):
        return [d for i, (u, v) in enumerate(zip(x, y)) for d in differences(u, v, f"{path}[{i}]")]
    return [] if x == y else [path]


# ------------------------------------------------------------------------------------------------------- times
POINTS = [f"{k}x{n}" for n in (64, 200, 500, 1000, 2000) for k in (1, 2, 3, 4)] + ["1x2000+3x100", "1x100+1x2000", "1x2000+1x100"]


def sizes_of(point: str) -> list:
    return [int(n) for part in point.split("+") for k, n in [part.split("x")] for _ in range(int(k))]


def timed(a, m, be, ad, out):
    P = {p["id"]: p["tokens"] for p in json.load(open(a.prompts))}
    text = Texts(P["ctx262k"])
    limits, srv = ad.join_limits, Server(ad, DEPTH)
    hist = [text.take(GRID) for _ in range(LANES)]
    fresh = Texts(P["ctx32k"] + P["ctx8k"] + P["ctx8k_b"] + text.tokens[text.at :])
    for i, h in enumerate(hist):  # each history on a lane, its point at 8192 saved
        s = Stream(f"h{i}", h + text.take(16), False)
        srv.prefill([s])
        srv.decode()
        srv.end([s])
    runner = Stream("runner", text.take(500), True, seed=5)
    srv.prefill([runner])
    for _ in range(8):
        srv.decode()
    rows = out["times"] = []
    points = sorted(a.points or POINTS, key=lambda p: len(sizes_of(p)) == LANES)  # four prompts last: no lane for the reply

    def salted(n, salt):
        """n tokens that no earlier prompt has: a slice of the text behind a token of its own"""
        if fresh.at + n > len(fresh.tokens):
            fresh.at = 0
        x = fresh.take(n)
        return [100 + salt % 100_000] + x[1:]

    def warm(n):
        """the first n histories back on lanes (the reply, or the change to four prompts, may have moved one to the host)"""
        ss = [Stream(f"warm{i}", hist[i] + text.take(16), False) for i in range(n)]
        for s in ss:
            srv.prefill([s])
        srv.decode()
        srv.end(ss)

    salt = 0
    warm(LANES - 1)
    for point in points:
        sizes = sizes_of(point)
        if len(sizes) == LANES and runner is not None:
            srv.end([runner])
            runner = None
            warm(LANES)
        for rep in range(a.reps):
            for arm in ("off", "on", "on", "off"):
                ss = []
                for i, n in enumerate(sizes):
                    salt += 1
                    ss.append(Stream(f"{point}.{i}", hist[i] + salted(n, salt), True, seed=salt))
                for _ in range(2):
                    if any(srv.slots):
                        srv.decode()
                ad.join_limits = limits if arm == "on" else None
                n0, u0 = ad.counters.get("prefill_joined", 0), TR.counters(m, be).get("stream_uploads", 0)
                n_run = 0 if runner is None else len(runner.gen)
                t0 = last = time.perf_counter()
                first, pause, late = [], 0.0, None
                for group in ([ss] if arm == "on" else [[s] for s in ss]):
                    srv.prefill(group)
                    first += [time.perf_counter() - t0] * len(group)
                    srv.decode()  # the running reply and the prompts already in
                    now = time.perf_counter()
                    if runner is not None:
                        pause, last = max(pause, now - last), now
                    late = now - t0
                joined = ad.counters.get("prefill_joined", 0) - n0
                want = len(sizes) if arm == "on" and len(sizes) > 1 else 0
                rows.append({"point": point, "arm": arm, "rep": rep, "first_s": [round(x, 4) for x in first],
                             "mean_s": round(statistics.mean(first), 4), "last_s": round(first[-1], 4),
                             "pause_s": None if runner is None else round(pause, 4), "all_done_s": round(late, 4),
                             "uploads": TR.counters(m, be).get("stream_uploads", 0) - u0, "joined": joined,
                             "path_ok": joined == want, "runner_tokens": None if runner is None else len(runner.gen) - n_run,
                             "load": load_avg()})
                srv.end(ss)
        mine = [r for r in rows if r["point"] == point]
        med = {arm: {k: round(statistics.median(r[k] for r in mine if r["arm"] == arm), 3) if mine[0][k] is not None else None
                     for k in ("mean_s", "last_s", "pause_s")} for arm in ("off", "on")}
        out.setdefault("summary", {})[point] = med
        print("SP1 time", point, json.dumps(med), flush=True)
    ad.join_limits = limits
    out["verdict"]["paths"] = bool(rows) and all(r["path_ok"] for r in rows)
    out["verdict"]["no_group_failure"] = not be.stats.get("group_failures", 0)


# ------------------------------------------------------------------------------------------------------- main
def arguments(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["check", "time"], required=True)
    ap.add_argument("--prompts", required=True, help="validation/nc95-dp11/prompts.json (ctx8k .. ctx262k)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--rounds", nargs="*", default=[], choices=[r[0] for r in ROUNDS], help="a subset, in the fixed order")
    ap.add_argument("--poison", choices=["none", "nan", "big"], default="none")
    ap.add_argument("--peak", action="store_true", help="check, switch on: the peak memory of a full group at the end")
    ap.add_argument("--ref", help="check: a run whose results this one has to equal")
    ap.add_argument("--points", nargs="*", help="time: k x new tokens, joined by +")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--pool", type=int, default=TR.POOL)
    ap.add_argument("--trace-mb", type=int, default=192)
    a = ap.parse_args(argv)
    a.lanes, a.depth, a.grammar, a.fit_check, a.fake_mesh = LANES, DEPTH, True, True, False
    return a


def main(argv=None) -> int:
    a = arguments(argv)
    from models.demos.blackhole.nc95.tools import nc95_vllm as V
    from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
    from models.demos.blackhole.nc95.tools.n35_sim_smoke import DraftOutput, VerifyOutput

    core.spec_types = lambda: SimpleNamespace(DraftOutput=DraftOutput, VerifyOutput=VerifyOutput)
    out = {"args": vars(a), "load_start": load_avg(), "error": None, "verdict": {},
           "env": {k: v for k, v in os.environ.items() if k.startswith("NC95") or k.startswith("TT_METAL_PINNED")}}
    t0, mesh, m, be = time.time(), None, None, None
    try:
        mesh, m, be, out["open"] = TR.open_target(a)
        ad = V.NC95ForCausalLM(be, lanes=LANES, depth=DEPTH, speculative=True, max_model_len=out["open"]["max_model_len"])
        on = os.environ.get("NC95_PREFILL_JOIN", "0") == "1"
        out["switch"] = {"on": on, "limits": ad.join_limits, "can_join": be.can_join()}
        out["verdict"]["switch"] = be.can_join() is on and (ad.join_limits is not None) is on
        e0, c0 = int(m.mesh.num_program_cache_entries()), TR.counters(m, be)
        (check if a.mode == "check" else timed)(a, m, be, ad, out)
        out["new_programs"] = int(m.mesh.num_program_cache_entries()) - e0
        out["totals"] = TR.delta(c0, TR.counters(m, be))
        out["verdict"].update(no_new_program=out["new_programs"] == 0, no_mismatch=not out["totals"].get("mismatch"),
                              no_capture=not out["totals"].get("captures"), no_dropped=not out["totals"].get("dropped"))
    except Exception as e:  # noqa: BLE001 (recorded; the verdict fails)
        out["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        out["load_end"], out["wall_s"] = load_avg(), round(time.time() - t0, 1)
        if mesh is not None:
            try:
                TR.close_target(mesh, m, be)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
    out["verdict"]["no_error"] = out["error"] is None
    if a.ref:
        ref = json.load(open(a.ref))
        mine = json.loads(json.dumps({k: out.get(k) for k in ("rounds", "kv_end")}))
        diff = differences({k: ref.get(k) for k in mine}, mine)
        out["differences"] = {"n": len(diff), "first": diff[:40]}
        out["verdict"]["equal"] = not diff and bool(mine["rounds"]) and ref["error"] is None
    out["ok"] = all(out["verdict"].values())
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print("SP1", a.mode, "PASS" if out["ok"] else "FAIL", out["verdict"], json.dumps(out.get("differences", {}))[:600], flush=True)
    return 0 if out["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
