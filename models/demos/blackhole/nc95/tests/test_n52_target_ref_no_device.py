# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tools/n52_target_ref.main() off the cards: the open, the device calls of the teacher-forced part and the backend
are fakes; the tool's own code (the TF loop at 1-4 lanes, n38_target_run.Run's schedule with the per-prompt plan, the
prefix-aware lane choice, the append part with the pool's idle-lane release, the json) runs as on the cards. Two runs
must give the same json under the reference compare rule (validation/nc95-cand/cmp.py's skipped fields): no wall-clock
value may reach a compared field."""

from __future__ import annotations

import json
import re
from types import SimpleNamespace

import pytest

pytest.importorskip("ttnn")
torch = pytest.importorskip("torch")

from models.demos.blackhole.nc95.tools import n52_target_ref as RF  # noqa: E402
from models.demos.blackhole.nc95.tools import n38_target_run as TR  # noqa: E402

SEG, V = 8192, 64
SKIP = re.compile(r"(load|_s$|_s_|^s$|wall|_ms|ms_|^ms$|^out$|dram|time|tok_s|capture|trace_mb"
                  r"|^serving$|programs|program_|l1_bank|l1_banks|kernel_config|head_ds|^env$|budget_mb|largest|free_gb)")


def compared(x):
    if isinstance(x, dict):
        return {k: compared(v) for k, v in x.items() if not SKIP.search(str(k))}
    if isinstance(x, list):
        return [compared(v) for v in x]
    return x


class _Pool:
    def __init__(self, be):
        self.be, self.idle, self.lanes = be, {}, {}
        self.stats = {"idle_release": 0, "idle_release_rows": 0}

    def _release_idle(self, lane):
        assert lane in self.idle, (lane, self.idle)
        rows = self.be._release_idle(lane)
        self.idle.pop(lane)
        self.lanes.pop(lane, None)
        self.stats["idle_release"] += 1
        self.stats["idle_release_rows"] += rows


class _M:
    def __init__(self):
        pol = SimpleNamespace(total=SimpleNamespace(hits=0, misses=0, admissions=0, evictions=0, upload_ms=0.0))
        self.cache_path = SimpleNamespace(
            manager=SimpleNamespace(policy=pol, dropped_misses=0, passes=0), cpu_calls=0, cpu_pairs=0, cpu_ns=0,
            replayer=SimpleNamespace(counters=SimpleNamespace(cuts=0, enqueue_ns=0, read_ns=0, routed_ns=0, write_ns=0)),
            streamer=SimpleNamespace(uploads=0, upload_host_ns=0))
        self.entries, self.allowed, self.evict_log = 100, False, []
        # residency on (tt/residency.section runs for real on a fake DRAM / L1 block table): a TF shape not run by the
        # open compiles a program, which leaves its kernel-binary buffer (one DRAM block, top down) as on the cards
        self.serving, self.shapes, self.released, self.stray = {"fake": True}, set(), 0, None
        self.mesh = SimpleNamespace(num_program_cache_entries=lambda: self.entries,
                                    set_program_cache_misses_allowed=lambda b: setattr(self, "allowed", b),
                                    table={"DRAM": [(1 << 20, 4096)], "L1": [], "L1_SMALL": []})
        self.emb = torch.arange(200_000, dtype=torch.float32).view(-1, 1).repeat(1, 4)
        self.grown, self.passes = [], []

    def key_arange(self, smax):
        return ("key_ar", smax)

    def reset_state(self, st):
        st["pos"] = 0

    def prefill(self, toks, st, seg=None, mtp=False):
        assert seg == SEG and not mtp
        st["pos"] = len(toks)

    def kv_grow(self, st, end):
        self.grown.append((st["lane"], end))

    def release_traces(self, force=False):
        self.released += 1

    def _program(self, key):
        if key not in self.shapes:
            self.shapes.add(key)
            self.entries += 1
            top = 4_236_935_168 - 8192 * len(self.shapes)
            self.mesh.table["DRAM"] = sorted(self.mesh.table["DRAM"] + [(top, 8192)])
            if self.stray == len(self.shapes):  # a persistent block that is not a program's binaries
                self.mesh.table["DRAM"] = sorted(self.mesh.table["DRAM"] + [(2 << 20, 4096)])

    def forward_x(self, x, st, pos):
        assert self.allowed  # misses allowed only inside the TF part
        self._program(("tf", x.shape[0]))
        self.calls.append(("tf", x.shape[0]))
        self.cache_path.manager.policy.total.hits += 1
        self.passes.append((len(st) if isinstance(st, list) else 1, pos))
        return x

    def logits(self, h):
        return h[:, :1] * 0.001 + torch.arange(V, dtype=torch.float32)


class _Inputs:
    def __init__(self, m, *shape):
        self.shape = shape

    def set(self, x, ps):
        self.x, self.ps = x, ps

    def devpos(self, key_ar, Sp):
        return ("dev", self.ps, Sp)

    def lanepos(self, key_ar, Sps):
        return ("lanes", tuple(self.ps), Sps)


class _Backend:
    """the backend calls the tool makes, with the adapter's rules checked (packed steps on 0..n-1, chunk stops below
    P); a toy prefix cache: a lane keeps the tokens of its last turn, a host store keeps released histories"""

    def __init__(self, m, lanes):
        self.m, self.lanes, self.seg, self.packed, self.cache_mode = m, lanes, SEG, lanes > 2, "on"
        self.states = [{"lane": l, "pos": 0} for l in range(lanes)]
        self.one = [SimpleNamespace(smax=262144)]
        self.hist, self.host, self.loading, self.live = [None] * lanes, [], {}, {}
        self.stats = {"spec_multi": 0, "spec_b1": 0, "swap_events": [], "hand_back": {}}
        self.last_prefix, self.calls, self.changed = None, [], []
        m._pools = SimpleNamespace(pool=_Pool(self), sync=lambda: None)
        m.calls = self.calls
        self.leak = False  # a served prefill that leaves a persistent block (a real residency mismatch)
        self.cache = SimpleNamespace(forget=self._forget)

    def _forget(self, lane):
        self.hist[lane] = None
        self.calls.append(("forget", lane))

    def _state_changed(self, lane):
        self.changed.append(lane)

    def _start(self, lane, prompt):
        h = self.hist[lane]
        if h is not None and prompt[: len(h)] == h:
            return len(h), "own"
        for x in self.host:
            if prompt[: len(x)] == x:
                return len(x), "host"
        return 0, "cold"

    def choose_lane(self, prompt, free, spec):
        return max(free, key=lambda l: (self._start(l, prompt)[0], self.hist[l] is None, -l))

    def prefill_chunk(self, lane, prompt, stop):
        assert stop % SEG == 0 and stop < len(prompt)
        self.loading[lane] = stop
        self.m.cache_path.streamer.uploads += 14
        self.calls.append(("chunk", lane, stop))

    def prefill(self, lane, prompt, params, spec, logits):
        from models.demos.blackhole.nc95.tt import residency as RS

        with RS.section(self.m, "prefill"):
            if self.leak:
                self.m.mesh.table["DRAM"] = sorted(self.m.mesh.table["DRAM"] + [((3 << 20) + 4096 * lane, 4096)])
        start, mode = self._start(lane, prompt)
        self.last_prefix = {"mode": mode, "start": start, "drafter": True, "copies": {"kv": [1.5, 0.25]}}
        self.loading.pop(lane, None)
        self.live[lane] = list(prompt)
        self.calls.append(("prefill", lane, len(prompt), mode))
        return 100 + len(prompt) % 7, None, [1, 2]

    def spec_step(self, steps):
        lanes = sorted(steps)
        assert lanes == list(range(len(lanes))), lanes
        self.m.cache_path.manager.policy.total.hits += 10 * len(lanes)
        out = {}
        for l in lanes:
            t0, drafts, p, params = steps[l]
            n = 1 + (p + len(lanes)) % 3  # 1-3 tokens a step (accepted 0-2), never the end token
            out[l] = ([10 + (p + i) % 50 for i in range(n)], [8, 9])
        self.calls.append(("step", tuple(lanes)))
        return out

    def swap_lanes(self, a, b):
        for x in (self.hist, ):
            x[a], x[b] = x[b], x[a]
        la, lb = self.live.pop(a, None), self.live.pop(b, None)
        if la is not None:
            self.live[b] = la
        if lb is not None:
            self.live[a] = lb
        pool = self.m._pools.pool
        ia, ib = pool.idle.pop(a, None), pool.idle.pop(b, None)
        if ia is not None:
            pool.idle[b] = ia
        if ib is not None:
            pool.idle[a] = ib
        self.stats["swap_events"].append({"lanes": (a, b), "s": 0.01})

    def release(self, lane, emitted=(), raw=(), verify=None):
        self.hist[lane] = self.live.pop(lane) + list(emitted)
        self.m._pools.pool.idle[lane] = len(self.calls)
        self.calls.append(("release", lane, len(emitted)))

    def _release_idle(self, lane):
        h, self.hist[lane] = self.hist[lane], None
        self.host.append(h)
        return len(h)

    def pool_stats(self):
        return dict(self.m._pools.pool.stats)

    def cache_summary(self):
        return f"toy cache, host {len(self.host)}"

    def close(self):
        self.calls.append(("close",))


def _prompts(tmp_path):
    lens = {"capital": 22, "math": 63, "code": 44, "long": 3416, "ctx1k": 1008, "ctx8k": 8176, "ctx262k": 50_000}
    ps = [{"id": k, "tokens": [1] + [(7 * i + len(k)) % 900 + 3 for i in range(n - 1)]} for k, n in lens.items()]
    f = tmp_path / "prompts.json"
    f.write_text(json.dumps(ps))
    return str(f)


def _run(tmp_path, monkeypatch, name, stray=None, leak=False):
    import ttnn

    from models.demos.blackhole.nc95.tt import decode as D
    from models.demos.blackhole.nc95.tt import lanes as LN

    box = []

    def open_target(a):
        assert a.lanes == 4 and a.pool == 524_288 and a.trace_mb == 192 and a.fit_check and a.grammar
        m = _M()
        m.stray = stray
        be = _Backend(m, a.lanes)
        be.leak = leak
        box.append(be)
        return "mesh", m, be, {"seg": SEG, "load": "x"}

    monkeypatch.setattr(TR, "open_target", open_target)
    monkeypatch.setattr(TR, "close_target", lambda mesh, m, be: be.close())
    monkeypatch.setattr(TR, "view", lambda mesh: {"free_gb": 1.0, "largest_gb": 0.9})
    monkeypatch.setattr(D, "StepInputs", _Inputs)
    monkeypatch.setattr(LN, "LaneInputs", _Inputs)
    monkeypatch.setattr(ttnn, "deallocate", lambda *a, **k: None)
    from models.demos.blackhole.nc95.tt import residency as RS

    monkeypatch.setattr(RS, "RESIDENT", True)
    monkeypatch.setattr(RS, "snapshot", lambda mesh: {k: list(v) for k, v in mesh.table.items()})
    out = tmp_path / f"{name}.json"
    rc = RF.main(["--prompts", _prompts(tmp_path), "--out", str(out)])
    return rc, json.loads(out.read_text()), box[0]


def test_main_runs_every_part_and_two_runs_compare_equal(tmp_path, monkeypatch):
    rc, r, be = _run(tmp_path, monkeypatch, "a")
    assert rc == 0 and r["ok"], (r.get("error"), r.get("verdict"))
    # order: replies, append, then tf (the replies run on the open's recordings); tf's lanes forgotten first
    kinds = [c[0] for c in be.calls]
    first_tf = kinds.index("tf")
    assert "step" in kinds[:first_tf] and "step" not in kinds[first_tf:] and "prefill" not in kinds[first_tf:]
    assert [c for c in be.calls if c[0] == "forget"] == [("forget", l) for K in range(1, 5) for l in range(K)]
    # tf's new programs leave one kernel-binary block each: a residency mismatch in tf only, explained
    t = r["tf"]
    assert [x["new_programs"] for x in t["per_lanes"]] == [1, 1, 1, 1]
    assert all(len(x["new_blocks"]["DRAM"]) == 1 and x["new_blocks"]["DRAM"][0][1] == 8192 for x in t["per_lanes"])
    assert t["explained"] == {"ok": True, "mismatch": 1, "programs": 4, "blocks": 4, "why": []}
    assert len(t["section_blocks"]["DRAM"]) == 4 and be.m.released == 1
    assert r["replies"]["d"]["mismatch"] == 0 and r["append"]["d"]["mismatch"] == 0 and r["totals"]["mismatch"] == 1
    # tf: 1 + 2 + 3 + 4 lanes, 48 tokens in 3-row passes; prompts' tails forced; the head's top 5 per row
    tf = r["tf"]["rows"]
    assert [x["lanes"] for x in tf] == [1, 2, 2, 3, 3, 3, 4, 4, 4, 4]
    assert all(len(x["ids"]) == 48 and len(x["ids"][0]) == 5 for x in tf)
    m = be.m
    assert sorted({n for n, _ in m.passes}) == [1, 2, 3, 4] and not m.allowed  # misses forbidden again after TF
    # replies: 1-4 live streams, the long prompt loaded in chunks while others decode, a packing swap, greedy + sampled
    rp = r["replies"]
    assert rp["live_counts"] == [1, 2, 3, 4]
    st = rp["streams"]
    assert set(st) == {"ctx1k", "long", "ctx8k", "t40k"}
    assert st["t40k"]["P"] == 40960 and len([c for c in rp["chunks"] if c["id"] == "t40k"]) == 5
    assert any(s["loading"] and s["n"] >= 2 for s in rp["steps"])  # decode steps between the long prompt's chunks
    assert len(st["ctx1k"]["gen"]) == 96 and len(st["long"]["gen"]) == 224
    assert all(len(s["emitted_per_step"]) > 0 and max(s["emitted_per_step"]) <= 3 for s in st.values())
    assert r["backend"]["swap_events"] and all("s" not in e for e in r["backend"]["swap_events"])
    # append: (a) the own lane's history, (b) a host restore after the pool released the lane
    ap = r["append"]
    assert ap["streams"]["ctx1k+"]["prefix"]["mode"] == "own" and ap["streams"]["long+"]["prefix"]["mode"] == "host"
    assert ap["released"]["rows"] == 3416 + 224
    assert ap["streams"]["long+"]["prefix"]["copies_mb"] == {"kv": 1.5}  # (seconds dropped)
    # a second open of the same set: equal under the reference compare rule
    rc2, r2, _ = _run(tmp_path, monkeypatch, "b")
    assert rc2 == 0 and compared(r) == compared(r2)
    # the "result" section: outputs only (cmp.py A B result), no cache counters, every part
    res = r["result"]
    assert set(res) == {"tf", "replies", "append"} and r["verdict"]["result"]
    assert res["tf"][0]["ids"] == tf[0]["ids"] and res["replies"]["streams"]["t40k"]["gen"] == st["t40k"]["gen"]
    assert res["append"]["released"] == ap["released"]

    def keys(x):
        return set(x) | {k for v in x.values() if isinstance(v, dict) for k in keys(v)} if isinstance(x, dict) else (
            set().union(*map(keys, x)) if isinstance(x, list) and x else set())

    assert not keys(res) & {"d", "hits", "misses", "admissions", "steps", "chunks", "totals", "residency", "pool"}
    # a cache-policy change (other counters, same outputs) passes the result compare and fails the whole-file one
    r3 = json.loads(json.dumps(r2))
    r3["replies"]["d"] = {"hits": -1}
    assert compared(r3["result"]) == compared(r["result"]) and compared(r3) != compared(r)
    r3["result"]["replies"]["streams"]["long"]["gen"][-1] += 1  # an output change fails it
    assert compared(r3["result"]) != compared(r["result"])


def test_args_are_refused_without_their_parts(tmp_path):
    with pytest.raises(SystemExit):
        RF.main(["--prompts", _prompts(tmp_path), "--out", str(tmp_path / "x.json"), "--parts", "append"])


def test_tf_block_not_from_a_program_fails(tmp_path, monkeypatch):
    """a persistent block in tf beside the programs' binaries: not explained, the verdict fails"""
    rc, r, _ = _run(tmp_path, monkeypatch, "s", stray=2)
    assert rc == 3 and not r["verdict"]["tf_explained"] and r["verdict"]["no_mismatch"]
    assert r["tf"]["explained"]["why"] and "lanes 2" in r["tf"]["explained"]["why"][0]


def test_served_mismatch_fails(tmp_path, monkeypatch):
    """a residency mismatch in the replies (a served prefill leaving a block) fails the verdict"""
    rc, r, _ = _run(tmp_path, monkeypatch, "l", leak=True)
    assert rc == 3 and not r["verdict"]["no_mismatch"] and r["replies"]["d"]["mismatch"] > 0
