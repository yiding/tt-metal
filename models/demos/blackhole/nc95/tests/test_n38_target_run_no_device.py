# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tools/n38_target_run.main() off the cards (fakes for the open and the backend: the scheduler, the counters, the
summary and the json are the tool's own), and tools/n38_target_prompts' cut rule."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tools import n38_target_prompts as TP  # noqa: E402
from models.demos.blackhole.nc95.tools import n38_target_run as TR  # noqa: E402

SEG = 8


class _Policy:
    def __init__(self):
        self.total = SimpleNamespace(hits=0, misses=0, admissions=0, evictions=0, upload_ms=0.0)


class _Path:
    def __init__(self):
        self.manager = SimpleNamespace(policy=_Policy(), dropped_misses=0, passes=0)
        self.cpu_calls = self.cpu_pairs = self.cpu_ns = 0
        self.replayer = SimpleNamespace(counters=SimpleNamespace(cuts=0, enqueue_ns=0, read_ns=0, routed_ns=0,
                                                                 write_ns=0))
        self.streamer = SimpleNamespace(uploads=0, upload_host_ns=0)
        self.config = SimpleNamespace(slots=128, cached=(9, 10))

    def summary(self):
        return {"hits": self.manager.policy.total.hits}


class _Backend:
    """the NC95DeviceBackend calls the tool makes, with the adapter's rules checked: chunk stops are pass ends below
    P, the final prefill continues the prompt under way, a packed step is lanes 0..n-1, a swap moves a live lane"""

    def __init__(self, m, lanes, eos_at):
        self.m, self.lanes, self.seg, self.packed = m, lanes, SEG, lanes > 2
        self.loading, self.held, self.eos_at = {}, {}, eos_at
        self.stats = {"spec_multi": 0, "spec_b1": 0, "swap_events": []}
        self.calls = []
        self.count = {}

    def prefill_chunk(self, lane, prompt, stop):
        assert stop % SEG == 0 and stop < len(prompt) and lane not in self.held
        if stop == 2 * SEG:  # one chunk releases and re-uploads the table (logged on that chunk only)
            self.m.evict_log.append({"released": True})
        assert self.loading.get(lane, 0) == stop - SEG
        self.loading[lane] = stop
        self.m.cache_path.streamer.uploads += 14
        self.calls.append(("chunk", lane, stop))

    def prefill(self, lane, prompt, params, spec, logits):
        assert spec and not logits and params is not None and params.min_p == 0.005 and params.top_p == 1.0
        assert self.loading.pop(lane, 0) == (len(prompt) - 1) // SEG * SEG
        self.held[lane] = prompt[0]
        self.calls.append(("prefill", lane, len(prompt)))
        return 100 + prompt[0], None, [1, 2]

    def spec_step(self, steps):
        lanes = sorted(steps)
        if self.packed:
            assert lanes == list(range(len(lanes))), lanes
        elif len(lanes) > 1:
            assert lanes == list(range(self.lanes))
        pol = self.m.cache_path.manager.policy.total
        pol.hits += 10 * len(lanes)
        pol.misses += 1
        self.m.cache_path.cpu_pairs += 1
        out = {}
        for l in lanes:
            t0, drafts, p, params = steps[l]
            key = self.held[l]
            self.count[key] = self.count.get(key, 0) + 1
            toks = [2, 2, 2] if self.count[key] == self.eos_at.get(key) else [5, 6, 7]
            out[l] = (toks, [8, 9])
        self.calls.append(("step", tuple(lanes)))
        return out

    def swap_lanes(self, a, b):
        assert a < b and a not in self.held and b in self.held
        self.held[a] = self.held.pop(b)
        if a in self.loading:  # a prompt under way moves with the trade (backend.swap_lanes)
            self.loading[b] = self.loading.pop(a)
        self.stats["swap_events"].append({"lanes": (a, b), "loading": b in self.loading})

    def release(self, lane, emitted=(), raw=(), verify=None):
        assert lane in self.held
        del self.held[lane]
        self.calls.append(("release", lane, len(emitted)))

    def pool_stats(self):
        return {"blocks": 1}

    def close(self):
        self.calls.append(("close",))


def _prompts(tmp_path, lens):
    ps = [{"id": f"p{i}", "target": n, "subject": f"s{i}", "tokens": [i + 1] * n} for i, n in enumerate(lens)]
    f = tmp_path / "prompts.json"
    f.write_text(json.dumps(ps))
    return str(f)


def _fake_open(monkeypatch, lanes_box, eos_at):
    def open_target(a):
        m = SimpleNamespace(mesh="mesh", cache_path=_Path(), evict_log=[])
        be = _Backend(m, a.lanes, eos_at)
        lanes_box.append(be)
        return "mesh", m, be, {"seg": SEG}

    monkeypatch.setattr(TR, "open_target", open_target)
    monkeypatch.setattr(TR, "close_target", lambda mesh, m, be: be.close())
    monkeypatch.setattr(TR, "view", lambda mesh: {"free_gb": 1.0, "largest_gb": 0.9})
    monkeypatch.setattr(TR, "decode", lambda ids: " ".join(map(str, ids)))


@pytest.mark.parametrize("lanes", [4, 2])
def test_main_runs_the_target_schedule_off_the_cards(tmp_path, monkeypatch, lanes):
    box = []
    _fake_open(monkeypatch, box, eos_at={1: 30})  # the first prompt's reply ends early (EOS at its 30th step)
    out = tmp_path / "out.json"
    lens = [8, 20, 33, 41][: lanes + 1]
    rc = TR.main(["--prompts", _prompts(tmp_path, lens), "--out", str(out), "--lanes", str(lanes), "--max-new", "120",
                  "--gap-steps", "3"])
    r = json.loads(out.read_text())
    assert rc == 0 and r["ok"] and r["error"] is None, r.get("error")
    be = box[0]
    calls = be.calls
    # chunks: every pass end below P, then the final prefill; one decode step between chunks once a lane is live
    assert sorted(c[2] for c in calls if c[0] == "prefill") == sorted(lens)
    assert sum(1 for c in calls if c[0] == "chunk") == sum((n - 1) // SEG for n in lens)
    chunk_ix = [k for k, c in enumerate(calls) if c[0] == "chunk"]
    assert chunk_ix and all(calls[k + 1][0] == "step" for k in chunk_ix if any(c[0] == "step" for c in calls[:k]))
    rep = r["replies"]
    assert rep["p0"]["end"] == "eos" and rep["p0"]["tokens"] < 120  # ended early, not decoded past EOS
    assert all(rep[f"p{i}"]["end"] == "max_new" and rep[f"p{i}"]["tokens"] == 120 for i in range(1, len(lens)))
    s = r["summary"]
    assert s["gaps_n"] > 0 and s["gaps_top"][0]["chunk_ms"] >= 0 and "rest_ms" in s["gaps_top"][0]
    assert set(s["after_last_chunk"]) == {f"p{i}" for i in range(len(lens))}
    assert all(1 <= len(v) <= TR.AFTER for v in s["after_last_chunk"].values() if v)
    assert any(k.endswith("_load") for k in s["per_live"]) and str(min(lanes, len(lens))) in "".join(s["per_live"])
    assert all(0 < c["rows"] <= SEG and c["depth"] % SEG in (0, c["rows"] % SEG) for c in s["chunks"])
    assert sum(c["stream_uploads"] for c in s["chunks"]) == 14 * sum(1 for c in calls if c[0] == "chunk")
    assert r["totals"]["hits"] > 0 and r["verdict"]["no_dropped"]
    for st in r["steps"]:  # each step's streams and their positions (the context the step ran at)
        assert len(st["ids"]) == len(st["pos"]) == st["n"] and all(p >= 8 for p in st["pos"])
    if lanes == 4:
        assert be.stats["swap_events"]  # p0 ended at lane 0 while others decoded: packed
    assert calls[-1] == ("close",) and not be.held
    text = (tmp_path / "out.replies.txt").read_text()
    assert text.count("=====") == len(lens)


@pytest.mark.parametrize("dec", ["real", "raises"])
def test_a_failed_reply_decode_never_costs_the_run(tmp_path, monkeypatch, dec):
    """t1off 12-25: the card python has no mistral_common; decode raised after the run and the json was never
    written. Now the json (with every reply's ids) goes first, the text step is guarded, and --replies-from decodes
    later from the json."""
    box = []
    real = TR.decode
    _fake_open(monkeypatch, box, eos_at={1: 5})

    def no_tokenizer(ids):
        raise ModuleNotFoundError("No module named 'mistral_common'")

    # "real": the tool's own decode in whatever python runs the suite (the card python has no tokenizer)
    monkeypatch.setattr(TR, "decode", real if dec == "real" else no_tokenizer)
    try:
        real([1])
        have_tok = True
    except Exception:  # noqa: BLE001
        have_tok = False
    out = tmp_path / "out.json"
    rc = TR.main(["--prompts", _prompts(tmp_path, [8, 20]), "--out", str(out), "--lanes", "2", "--max-new", "12",
                  "--gap-steps", "3"])
    r = json.loads(out.read_text())
    assert rc == 0 and r["ok"]
    assert all(len(v["ids"]) == v["tokens"] > 0 for v in r["replies"].values())
    text = (tmp_path / "out.replies.txt").read_text()
    assert text.count("=====") == 2 and (("ids " in text) == (dec == "raises" or not have_tok))
    # the host step afterwards, with a tokenizer
    monkeypatch.setattr(TR, "decode", lambda ids: "T" + ",".join(map(str, ids)))
    assert TR.main(["--replies-from", str(out), str(tmp_path / "r.txt")]) == 0
    t2 = (tmp_path / "r.txt").read_text()
    assert all(f"T{','.join(map(str, v['ids']))}" in t2 for v in r["replies"].values())


def test_prefill_only_loads_every_prompt_without_decode(tmp_path, monkeypatch):
    box = []
    _fake_open(monkeypatch, box, eos_at={})
    out = tmp_path / "off.json"
    rc = TR.main(["--prompts", _prompts(tmp_path, [8, 20, 33, 41]), "--out", str(out), "--prefill-only"])
    r = json.loads(out.read_text())
    assert rc == 0 and r["ok"]
    calls = box[0].calls
    assert not [c for c in calls if c[0] == "step"]
    assert sum(1 for c in calls if c[0] == "prefill") == 4 and sum(1 for c in calls if c[0] == "release") == 4
    assert len(r["summary"]["chunks"]) == 1 + 3 + 5 + 6
    ev = [c for c in r["chunks"] if c["evict"]]
    assert len(ev) == 3 and all(c["rows"][1] == 2 * SEG and c["evict"] == [{"released": True}] for c in ev)


def test_prefill_only_with_more_prompts_than_lanes_is_refused(tmp_path, monkeypatch):
    _fake_open(monkeypatch, [], eos_at={})
    with pytest.raises(SystemExit):
        TR.main(["--prompts", _prompts(tmp_path, [8, 20]), "--out", str(tmp_path / "r.json"), "--lanes", "1",
                 "--prefill-only"])
    rc = TR.main(["--prompts", _prompts(tmp_path, [8, 20]), "--out", str(tmp_path / "r.json"), "--lanes", "1",
                  "--prefill-only", "--ids", "p1"])
    assert rc == 0 and len(json.loads((tmp_path / "r.json").read_text())["summary"]["chunks"]) == 3


def test_an_exception_fails_the_verdict_and_still_closes(tmp_path, monkeypatch):
    box = []
    _fake_open(monkeypatch, box, eos_at={})

    def boom(*a, **k):
        raise RuntimeError("card")

    monkeypatch.setattr(_Backend, "spec_step", boom)
    out = tmp_path / "x.json"
    rc = TR.main(["--prompts", _prompts(tmp_path, [8, 20]), "--out", str(out), "--lanes", "2"])
    r = json.loads(out.read_text())
    assert rc == 3 and not r["ok"] and "card" in r["error"] and box[0].calls[-1] == ("close",)


def test_prompt_cut_keeps_a_paragraph_prefix_that_fits():
    enc = lambda text: text.split()  # noqa: E731 (a word per token)
    doc = "\n\n".join(" ".join(f"w{p}_{i}" for i in range(10)) for p in range(100))
    toks, cut, kept = TP.build(doc, "q q", 205, encode=enc)
    assert cut and 195 < len(toks) <= 205 and doc[:kept].endswith("_9")
    toks, cut, kept = TP.build(doc, "q q", 5000, encode=enc)
    assert not cut and kept == len(doc) and len(toks) == 1002


def test_prompt_pick_takes_the_shortest_document_long_enough():
    items = [{"_id": str(n), "sub_domain": "A", "context": "x " * n} for n in (50, 300, 900)] + \
            [{"_id": "b", "sub_domain": "B", "context": "x " * 2000}]
    count = lambda text: len(text.split())  # noqa: E731
    assert TP.pick(items, "A", 100, count=count)["_id"] == "300"
    assert TP.pick(items, "A", 100, avoid={"300"}, count=count)["_id"] == "900"
    assert TP.pick(items, "A", 5000, count=count)["_id"] == "900"  # none long enough: the longest


def test_open_target_opens_as_the_server_does(monkeypatch):
    """open_target's own calls (the server's pool plan at the longest --max-model-len, NC95Device with the shared
    blocks, the backend with the mask table, the resident-table check), faked at their modules"""
    import argparse

    from models.demos.blackhole.nc95.tools import nc95_vllm as V
    from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt import runtime as R

    seen = {}
    monkeypatch.setattr(R, "open_mesh", lambda tp, trace_region_size=0: seen.setdefault("mesh", (tp, trace_region_size)))
    monkeypatch.setattr(R, "dram_view", lambda mesh: {"free_gb": 2.0, "largest_free_gb": 1.7})

    class Dev:
        def __init__(self, mesh, **kw):
            seen["dev"] = kw
            self.mesh, self.cache_path = mesh, None

    class Be:
        def __init__(self, m, lanes, depth, spec, grammar=False):
            seen["be"] = (lanes, depth, spec, grammar)
            self.seg, self.packed, self.serving = 8192, lanes > 2, {"open_s": 1.0}

    monkeypatch.setattr(M, "NC95Device", Dev)
    monkeypatch.setattr(V, "NC95DeviceBackend", Be)
    monkeypatch.setattr(V, "require_resident_prefill_fit", lambda m, seg: (1760.0, 1048.6))
    a = argparse.Namespace(lanes=4, depth=2, pool=TR.POOL, trace_mb=192, grammar=True, fit_check=True)
    mesh, m, be, info = TR.open_target(a)
    plan = core.shared_pool_plan(core.default_max_model_len(TR.POOL, 4, 2), 4, 2, None, TR.POOL)
    assert seen["mesh"] == (2, 192 << 20) and seen["be"] == (4, 2, True, True)
    assert seen["dev"] == {"max_ctx": plan["lane_rows"], "lanes": 4, "load_mtp": True,
                           "paged_shared_blocks": plan["blocks"]}
    assert plan["rows"] == TR.POOL and info["max_model_len"] >= 250_000 + 2048 + 64 and info["packed"]
    assert info["resident_fit_mb"] == (1760.0, 1048.6) and info["view"]["largest_gb"] == 1.7
    # the cache-off chunk arm: one lane (the --max-num-seqs 1 shape, no shared pool), no mask table, no fit check
    monkeypatch.setattr(V, "require_resident_prefill_fit", lambda m, seg: pytest.fail("fit check with --no-fit-check"))
    a = argparse.Namespace(lanes=1, depth=2, pool=TR.POOL, trace_mb=64, grammar=False, fit_check=False)
    mesh, m, be, info = TR.open_target(a)
    assert seen["be"] == (1, 2, True, False) and seen["dev"]["paged_shared_blocks"] is None
    assert seen["dev"]["max_ctx"] == core.max_ctx_for(core.MAX_CTX - core.HEADROOM, 1) and info["resident_fit_mb"] is None


def test_backend_close_logs_the_expert_cache_totals(monkeypatch):
    """T2's close-time line (model code, NC95DeviceBackend.close): the cache path's summary as json; nothing with the
    cache off; a failing summary is logged, not raised"""
    from models.demos.blackhole.nc95.tools import nc95_vllm as nv
    from models.demos.blackhole.nc95.tt import serving as SV

    lines = []
    monkeypatch.setattr(nv.logger, "info", lambda fmt, *a: lines.append(fmt % a))
    monkeypatch.setattr(SV, "close_serving", lambda m: None)
    for path, want in ((SimpleNamespace(summary=lambda: {"cache": {"hits": 7, "dropped_misses": 0}}), '"hits":7'),
                       (None, None),
                       (SimpleNamespace(summary=lambda: 1 / 0), "summary failed: ZeroDivisionError")):
        lines.clear()
        be = nv.NC95DeviceBackend.__new__(nv.NC95DeviceBackend)
        be.m = SimpleNamespace(cache_path=path, release_traces=lambda force=False: None)
        be.cache, be.serving, be.stats = None, None, {}
        be.close()
        got = [x for x in lines if x.startswith("nc95 expert cache:")]
        assert (got == []) if want is None else (len(got) == 1 and want in got[0]), lines


def test_target_client_staggers_streams_against_a_fake_server(tmp_path):
    """tools/n38_target_client.main() against a local SSE server: the prompts as token ids, no sampling fields (the
    server's defaults) but a seed per stream, each next prompt sent after the previous one's first token + gap, per
    stream TTFT / gaps / tok/s, exit 0 when every stream ends with usage"""
    import http.server
    import threading
    import time as _t

    from models.demos.blackhole.nc95.tools import n38_target_client as TC

    bodies, lock = [], threading.Lock()

    class H(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                bodies.append((_t.time(), body))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            _t.sleep(0.05 * len(body["prompt"]) / 8)  # "prefill"
            n = 6
            for i in range(n):
                ev = {"choices": [{"text": f"t{i} ", "finish_reason": "length" if i == n - 1 else None}]}
                self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                self.wfile.flush()
                _t.sleep(0.01)
            self.wfile.write(f"data: {json.dumps({'choices': [], 'usage': {'completion_tokens': n}})}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")

        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        out = tmp_path / "c.json"
        rc = TC.main(["--url", f"http://127.0.0.1:{srv.server_address[1]}", "--prompts", _prompts(tmp_path, [8, 16, 8]),
                      "--out", str(out), "--max-new", "6", "--gap-s", "0.02"])
    finally:
        srv.shutdown()
    r = json.loads(out.read_text())
    assert rc == 0 and r["ok"]
    assert [b["prompt"][0] for _, b in bodies] == [1, 2, 3] and len({b["seed"] for _, b in bodies}) == 3
    assert not {"temperature", "top_p", "min_p", "top_k"} & set(bodies[0][1])
    st = {s["id"]: s for s in r["streams"]}
    assert st["p1"]["sent"] >= st["p0"]["first"] + 0.02 and st["p2"]["sent"] >= st["p1"]["first"] + 0.02
    ps = r["summary"]["per_stream"]
    assert all(ps[k]["tokens"] == 6 and ps[k]["finish"] == "length" and ps[k]["ttft_s"] > 0 for k in ps)
    assert all("max_gap_while_loading_ms" in ps[k] and ps[k]["decode_tok_s"] > 0 for k in ps)


class _Ctl:
    def __init__(self):
        self.reads = 0

    def read(self):
        self.reads += 1
        _spin_us(300)  # the device's tail + the readback
        return "rec"


class _Dec:
    """a decoder as the backend steps it: _exec replays the pass (its cuts serviced inside), then ctl.read"""

    def __init__(self, m):
        self.m, self.ctl, self.execs = m, _Ctl(), 0

    def _exec(self, key, fn):
        self.execs += 1
        return fn()


def _spin_us(us):
    import time

    t = time.perf_counter_ns() + int(us * 1e3)
    while time.perf_counter_ns() < t:
        pass


class _TracedBackend(_Backend):
    """spec_step through a decoder's _exec / ctl.read, appending the replayer's cut records as segments.py does"""

    def __init__(self, m, lanes, eos_at):
        super().__init__(m, lanes, eos_at)
        self.one = [_Dec(m) for _ in range(lanes)]
        self.multi_n = {n: _Dec(m) for n in range(2, lanes + 1)}

    def _multis(self):
        return [self.multi_n[n] for n in sorted(self.multi_n)]

    def spec_step(self, steps):
        import time

        from models.demos.blackhole.nc95.tt import segments as SG

        lanes = sorted(steps)
        d = self.one[0] if len(lanes) == 1 else self.multi_n[len(lanes)]
        _spin_us(100)  # host: params, inputs

        def replay():
            rt = self.m.cache_path.replayer
            clock = time.perf_counter_ns
            for layer in (9, 10):  # two cuts: segment, window, read, kernel, write
                r = [0] * len(SG.CUT_TRACE_FIELDS)
                r[0], r[1], r[2] = layer, 3 * len(lanes), clock()
                r[3] = r[4] = clock()
                _spin_us(200)
                r[5] = r[6] = clock()
                _spin_us(50)
                r[7] = r[8] = r[9] = clock()
                _spin_us(10)
                r[10] = r[11] = clock()
                r[12] = 3
                if rt.cut_trace is not None:
                    rt.cut_trace.append(r)
            _spin_us(20)  # the segments after the last cut enqueued

        d._exec(("step_s", 64), replay)
        d.ctl.read()
        out = super().spec_step(steps)
        _spin_us(40)  # host accept
        return out


def test_cut_trace_splits_each_step_off_the_cards(tmp_path, monkeypatch):
    """--cut-trace: every step's split (pre / cuts / enqueue / tail / post, the cut sums) adds up to the step and the
    wrappers leave the decoders' calls as they were"""
    box = []

    def open_target(a):
        m = SimpleNamespace(mesh="mesh", cache_path=_Path(), evict_log=[])
        m.cache_path.replayer.cut_trace = None
        be = _TracedBackend(m, a.lanes, {})
        box.append(be)
        return "mesh", m, be, {"seg": SEG}

    _fake_open(monkeypatch, [], {})
    monkeypatch.setattr(TR, "open_target", open_target)
    out = tmp_path / "out.json"
    rc = TR.main(["--prompts", _prompts(tmp_path, [8, 20]), "--out", str(out), "--lanes", "2", "--max-new", "12",
                  "--gap-steps", "3", "--cut-trace"])
    r = json.loads(out.read_text())
    assert rc == 0 and r["ok"]
    be = box[0]
    assert sum(d.execs for d in be.one + be._multis()) == len(r["steps"]) == sum(
        d.ctl.reads for d in be.one + be._multis())
    for st in r["steps"]:
        sp = st["split"]
        assert sp["n_cuts"] == 2 and len(sp["records"]) == 2 and sp["passes"] == ["step_s"]
        parts = sum(sp[f] for f in ("pre", "cuts", "enqueue", "tail", "between", "post"))
        assert abs(parts - sp["total"]) < 0.05 and abs(sp["total"] - st["ms"]) < 0.5, (sp, st["ms"])
        assert sp["pre"] >= 0.09 and sp["tail"] >= 0.29 and sp["cut_read"] >= 0.39 and sp["cut_kernel"] >= 0.09
        assert sp["cuts"] >= sp["cut_read"] + sp["cut_kernel"] and sp["enqueue"] >= 0.019
    s = r["summary"]["per_live"]
    assert s and all("split_median" in v and v["split_median"]["tail"] >= 0.29 for v in s.values()), s
