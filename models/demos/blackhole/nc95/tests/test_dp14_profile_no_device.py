# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tools/dp14_profile.main() off the cards, both modes (fakes for the target open, the backend, the labeller's ttnn
hook and the profiler read: the point schedule, the lanes, the packing, the capacity check, the weight names and the
json are the tool's own), and tools/dp14_analyze on the prof output (cuts, the part after the last cut, the weight
names in a cached layer, growth with the streams, the reconcile with the time output)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tools import dp14_analyze as DA  # noqa: E402
from models.demos.blackhole.nc95.tools import dp14_profile as DP  # noqa: E402
from models.demos.blackhole.nc95.tools import n4_profile as N4  # noqa: E402
from models.demos.blackhole.nc95.tools import n38_target_run as TR  # noqa: E402

SEG = 8
VERIFY = "_step_units_s/_verify_s|model.forward_x"
HEAD = "_step_units_s/_verify_s|model.sample_rows"


class GDPLayer:
    def __init__(self):
        self.wqkvz, self.wdb, self.wo = object(), object(), object()


class MoELayer:
    def __init__(self):
        self.gate, self.down, self.up, self.sw1, self.sw2 = object(), object(), object(), object(), object()


def _model():
    layers = {0: {"kind": "gdp", "ffn": "moe", "mixer": GDPLayer(), "ffn_mod": MoELayer()},
              1: {"kind": "gdp", "ffn": "moe", "mixer": GDPLayer(), "ffn_mod": MoELayer()}}
    cp = SimpleNamespace(
        layers={7: layers[1]["ffn_mod"]},  # block 1's MoE is the cached one
        manager=SimpleNamespace(policy=SimpleNamespace(total=SimpleNamespace(hits=0, misses=0, admissions=0, evictions=0,
                                                                              upload_ms=0.0)), dropped_misses=0, passes=0),
        cpu_calls=0, cpu_pairs=0, cpu_ns=0,
        replayer=SimpleNamespace(counters=SimpleNamespace(cuts=0, enqueue_ns=0, read_ns=0, routed_ns=0, write_ns=0),
                                 cut_trace=[]),
        streamer=None, config=SimpleNamespace(slots=128, cached=(7,)))
    return SimpleNamespace(mesh="mesh", layers=layers, cache_path=cp, W={}, mtp=None)


def _program_plan(m, n):
    """(op, comp, site, layer, unit, weight or None, segment) of one step at n lanes: block 0 resident (DP13 order
    down and gate / up / shared expert), block 1 cached (down and gate before the mixer, two cuts), one resid program per lane
    (a per-stream program), the head"""
    L0, L1 = m.layers[0], m.layers[1]
    g0, f0, g1, f1 = L0["mixer"], L0["ffn_mod"], L1["mixer"], L1["ffn_mod"]
    lin = lambda layer, w, seg: ("ttnn.matmul", "gdp", "dsmm.linear", layer, VERIFY, w, seg)  # noqa: E731
    pair = lambda layer, seg: ("ttnn.generic_op", "gdp", "linears.run", layer, VERIFY, None, seg)  # noqa: E731  wqkvz and wdb
    two = lambda layer, seg: ("ttnn.generic_op", "moe", "linears.run", layer, VERIFY, None, seg)  # noqa: E731  the MoE's down and gate
    shared = lambda layer, seg: ("ttnn.generic_op", "moe", "shared_expert.run", layer, VERIFY, None, seg)  # noqa: E731  sw1 and sw2
    plan = [pair(0, 0), lin(0, g0.wo, 0),
            ("ttnn.generic_op", "gdp", "gdp_step.run", 0, VERIFY, None, 0),
            two(0, 0), ("ttnn.generic_op", "moe", "experts_idx.run", 0, VERIFY, None, 0),
            lin(0, f0.up, 0), shared(0, 0)]
    plan += [("ttnn.generic_op", "resid", "resid.run", 0, VERIFY, None, 0)] * n
    plan += [two(1, 0), ("ttnn.generic_op", "moe", "moe_route.run", 1, VERIFY, None, 0),
             pair(1, 1), lin(1, g1.wo, 1),
             ("ttnn.generic_op", "gdp", "gdp_step.run", 1, VERIFY, None, 1),
             ("ttnn.generic_op", "moe", "experts_idx.run", 1, VERIFY, None, 1), shared(1, 1),
             lin(1, f1.up, 2), ("ttnn.matmul", "head", "head.__call__", -1, HEAD, None, 2)]
    return plan


class _Backend:
    def __init__(self, m, lanes):
        self.m, self.lanes, self.seg, self.packed = m, lanes, SEG, lanes > 2
        self.held, self.loading, self.calls = {}, {}, []
        self.last_n = 0

    def prefill_chunk(self, lane, prompt, stop):
        assert stop % SEG == 0 and stop < len(prompt) and lane not in self.held
        assert self.loading.get(lane, 0) == stop - SEG
        self.loading[lane] = stop

    def prefill(self, lane, prompt, params, spec, logits):
        assert spec and not logits and params.min_p == 0.005 and params.top_p == 1.0 and params.temperature == 1.0
        assert self.loading.pop(lane, 0) == (len(prompt) - 1) // SEG * SEG
        assert lane == len(self.held), "packed: the next lane"
        self.held[lane] = prompt[0]
        self.calls.append(("prefill", lane, len(prompt)))
        return 100 + prompt[0], None, [1, 2]

    def spec_step(self, steps):
        lanes = sorted(steps)
        assert lanes == list(range(len(lanes))) and set(lanes) == set(self.held)
        self.m.cache_path.manager.policy.total.hits += 10 * len(lanes)
        self.last_n = len(lanes)
        self.calls.append(("step", len(lanes)))
        return {l: ([5, 6], [8, 9]) for l in lanes}

    def release(self, lane, emitted=(), raw=(), verify=None):
        assert lane == max(self.held), "released from the top"
        assert list(raw) == list(emitted) and verify is not None and verify[1] == 1  # the last step's (pos, accepted)
        del self.held[lane]
        self.calls.append(("release", lane))

    def close(self):
        self.calls.append(("close",))


class _Records:
    """the labeller's records for the fake plan (as the open's capture would have made them)"""

    labs: list = []


def _install(monkeypatch, box, support=None, overflow=False):
    def open_target(a):
        m = _model()
        be = _Backend(m, a.lanes)
        box.append(be)
        for lab in _Records.labs:  # the capture during the open: one record per planned program (any n)
            recs = []
            base = 1000
            for n in range(1, 5):
                for j, (op, comp, site, layer, unit, w, seg) in enumerate(_program_plan(m, n)):
                    recs.append((base + 100 * n + j, op, comp, site, layer, unit, id(w) if w is not None else None))
            lab.records.extend(recs)
        return "mesh", m, be, {"seg": SEG, "packed": be.packed, "cache": {"cached": [7]}}

    class FakeLabeler(DP.Labeler):
        def __enter__(self):
            _Records.labs.append(self)
            return self

        def __exit__(self, *exc):
            pass

    def read_programs(mesh):
        be = box[0]
        n = be.last_n
        if n == 0:
            return []
        rows = []
        for chip in (0, 1):
            t = 1000
            for j, (op, comp, site, layer, unit, w, seg) in enumerate(_program_plan(be.m, n)):
                gap = 4000 if j and seg != _program_plan(be.m, n)[j - 1][6] else 100  # the cut's wait: 4 us
                t += gap
                rows.append({"chip": chip, "base_id": 1000 + 100 * n + j, "trace_id": 10 + seg, "trace_counter": 3,
                             "kernel_ns": 2000, "start": t, "end": t + 2000, "cores": 8})
                t += 2000
        if overflow:
            rows *= 40
        be.last_n = 0
        return rows

    _Records.labs = []
    monkeypatch.setattr(TR, "open_target", open_target)
    monkeypatch.setattr(TR, "close_target", lambda mesh, m, be: be.close())
    monkeypatch.setattr(DP, "Labeler", FakeLabeler)
    monkeypatch.setattr(N4, "read_programs", read_programs)
    monkeypatch.setenv("TT_METAL_DEVICE_PROFILER", "1")
    if support:
        monkeypatch.setenv(DP.SUPPORT_ENV, str(support))


def _prompts(tmp_path):
    ps = [{"id": i, "tokens": [k + 1] * n} for k, (i, n) in enumerate(zip(DP.CTX_IDS, (9, 20, 33, 41)))]
    near = [{"id": i, "tokens": [k + 11] * 9} for k, i in enumerate(DP.NEAR_IDS)]
    f, g = tmp_path / "p.json", tmp_path / "n.json"
    f.write_text(json.dumps(ps))
    g.write_text(json.dumps(near))
    return str(f), str(g)


def _run(tmp_path, mode, extra=()):
    p, n = _prompts(tmp_path)
    out = tmp_path / f"{mode}.json"
    rc = DP.main(["--mode", mode, "--prompts", p, "--near-prompts", n, "--out", str(out), "--warm", "3", "--reps", "5",
                  "--steps", "2", *extra])
    return rc, json.loads(out.read_text())


def test_time_mode_runs_every_point_in_order(tmp_path, monkeypatch):
    box = []
    _install(monkeypatch, box)
    rc, r = _run(tmp_path, "time")
    assert rc == 0 and r["error"] is None
    assert [p["point"] for p in r["points"]] == list(DP.POINTS)
    assert [p["ids"] for p in r["points"]] == [["t8k"], ["t8k", "t32k"], ["t8k", "t32k", "t120k"], list(DP.CTX_IDS),
                                              ["t8k", "n8_t32k"], ["t8k", "n8_t32k", "n8_t120k"], ["t8k", *DP.NEAR_IDS]]
    be = box[0]
    # ctx:4 -> near8k:2 releases lanes 3, 2, 1 (from the top: lanes stay packed), then loads the near prompts
    rel = [c for c in be.calls if c[0] == "release"]
    assert rel == [("release", 3), ("release", 2), ("release", 1)]
    assert [c[2] for c in be.calls if c[0] == "prefill"] == [9, 20, 33, 41, 9, 9, 9]
    for p in r["points"]:
        assert len(p["warm_ms"]) == 3 and len(p["steps"]) == 5 and all(s["d"]["hits"] == 10 * p["n"] for s in p["steps"])
        assert all(len(s["pos"]) == p["n"] for s in p["steps"])
    assert be.calls[-1] == ("close",) and "labels" not in r


def test_prof_mode_packs_programs_with_weight_names_and_segments(tmp_path, monkeypatch):
    box = []
    _install(monkeypatch, box, support=6000)
    rc, r = _run(tmp_path, "prof", ["--points", "ctx:1", "ctx:2", "near8k:2"])
    assert rc == 0 and r["error"] is None and r["cached_blocks"] == [1]
    assert [p["point"] for p in r["points"]] == ["ctx:1", "ctx:2", "near8k:2"]
    assert r["profiler_dram_mb_per_card"] == pytest.approx(6000 * 48 * 800 / 1e6)
    for p in r["points"]:
        assert p["capacity"]["fits"] and p["capacity"]["same_count"] and p["capacity"]["support"] == 6000
        for s in p["steps"]:
            assert len(s["programs"]) == len(s["trace"]) == 2 * len(_program_plan(_model(), p["n"]))
    lw = dict(zip(map(tuple, r["labels"]), r["label_w"]))
    assert {w for w in r["label_w"] if w} == {"gdp_wo", "moe_up"}
    assert lw[("ttnn.matmul", "gdp", "dsmm.linear", 1, "gdp+moe", VERIFY)] is not None

    # the analysis on it
    res, gr, rec = DA.main([str(tmp_path / "prof.json")])
    one = next(x for x in res if x["point"] == "ctx:1")
    assert one["cuts"]["n"] == 2 and one["cuts"]["gap_ms"] == pytest.approx(2 * 4000 / 1e6, rel=1e-6)
    assert one["after_last_cut"]["programs"] == 2  # the up linear and the head after the resume cut
    # positional names differ only in the cached layer (down / gate first)
    assert one["name_check"]["resident"]["differ"] == 0 and one["name_check"]["cached"]["differ"] > 0
    fam = one["families"]
    assert fam["resid"]["n"] == 1 and fam["ds_linear"]["n"] == 4 and fam["gdp_linears"]["n"] == fam["moe_linears"]["n"] == fam["moe_shared"]["n"] == 2
    assert gr["ctx"]["resid"]["programs"] == "per stream" and gr["ctx"]["ds_linear"]["programs"] == "batched"


def test_prof_mode_records_base_ids_and_csv_ranges(tmp_path, monkeypatch):
    """NX1: every measured step keeps its programs' base ids (pack order) and the byte range of the device CSV its read
    appended (TT_METAL_PROFILER_DIR/.logs/profile_log_device.csv), so zones can be joined to programs"""
    box = []
    _install(monkeypatch, box, support=6000)
    logs = tmp_path / "prof" / ".logs"
    logs.mkdir(parents=True)
    monkeypatch.setenv("TT_METAL_PROFILER_DIR", str(tmp_path / "prof"))
    inner = N4.read_programs
    reads = []

    def read_programs(mesh):
        rows = inner(mesh)
        reads.append(len(reads))
        with open(logs / "profile_log_device.csv", "a") as f:
            f.write(f"read {reads[-1]} rows {len(rows)}\n")
        return rows

    monkeypatch.setattr(N4, "read_programs", read_programs)
    rc, r = _run(tmp_path, "prof", ["--points", "ctx:1", "ctx:2"])
    assert rc == 0
    text = (logs / "profile_log_device.csv").read_bytes()
    last = -1
    for p in r["points"]:
        for s in p["steps"]:
            a, b = s["csv"]
            assert a > last and b > a
            last = a
            line = text[a:b].decode()
            assert line.startswith("read ") and line.count("\n") == 1 and f"rows {len(s['programs'])}" in line
            n = p["n"]
            plan = len(_program_plan(_model(), n))
            assert s["base_ids"] == [1000 + 100 * n + j for j in range(plan)] * 2  # pack order: chip, then start


def test_prof_mode_stops_on_marker_capacity(tmp_path, monkeypatch):
    box = []
    _install(monkeypatch, box, support=100, overflow=True)
    rc, r = _run(tmp_path, "prof", ["--points", "ctx:1", "ctx:2"])
    assert rc == 3 and [p["point"] for p in r["points"]] == ["ctx:1"] and not r["points"][0]["capacity"]["fits"]


def test_reconcile_with_the_time_output(tmp_path, monkeypatch):
    box = []
    _install(monkeypatch, box, support=6000)
    _run(tmp_path, "prof", ["--points", "ctx:1", "ctx:2"])
    box.clear()
    _run(tmp_path, "time", ["--points", "ctx:1", "ctx:2"])
    t = json.loads((tmp_path / "time.json").read_text())
    for p in t["points"]:  # a host split as StepClock gives it
        for s in p["steps"]:
            s["split"] = {"pre": 0.5, "cuts": 10.0, "enqueue": 0.2, "tail": 3.0, "between": 0.0, "post": 0.3,
                          "total": 14.0, "cut_read": 4.0, "cut_kernel": 1.0, "cut_host": 0.5}
    (tmp_path / "time.json").write_text(json.dumps(t))
    res, gr, rec = DA.main([str(tmp_path / "prof.json"), "--time", str(tmp_path / "time.json")])
    v = rec["ctx:1"]
    assert v["device_part_host_ms"] == pytest.approx(13.2) and v["host_outside_ms"] == pytest.approx(0.8)
    assert v["unexplained_ms"] == pytest.approx(13.2 - res[0]["span_ms"], abs=1e-3)


def test_solo_points_run_one_stream_alone(tmp_path, monkeypatch):
    """DS3: solo:N (named only) releases every lane, then loads CTX_IDS[N - 1] alone into lane 0; after the others"""
    box = []
    _install(monkeypatch, box)
    rc, r = _run(tmp_path, "time", ["--points", "solo:4", "ctx:2", "solo:2", "solo:3"])
    assert rc == 0 and r["error"] is None
    assert [p["point"] for p in r["points"]] == ["ctx:2", "solo:2", "solo:3", "solo:4"]
    assert [p["ids"] for p in r["points"]] == [["t8k", "t32k"], ["t32k"], ["t120k"], ["t250k"]]
    assert all(p["n"] == 1 for p in r["points"][1:])
    be = box[0]
    assert [c for c in be.calls if c[0] == "release"] == [("release", 1), ("release", 0), ("release", 0), ("release", 0)]
    assert [c[2] for c in be.calls if c[0] == "prefill"] == [9, 20, 20, 33, 41]
    assert DP.plan_points(["solo:3"]) == [("solo", 3)]
    with pytest.raises(ValueError):
        DP.plan_points(["solo:1"])


def test_arguments_are_checked():
    with pytest.raises(SystemExit):
        DP.main(["--mode", "time", "--prompts", "x", "--out", "y", "--points", "near8k:2"])  # no --near-prompts
    with pytest.raises(ValueError):
        DP.plan_points(["ctx:5"])
    assert DP.plan_points(["near8k:3", "ctx:1"]) == [("ctx", 1), ("near8k", 3)]
    assert DP.profiler_dram_mb(6000) == pytest.approx(230.4)


def test_recover_comp_rules():
    """run 1's labels carry comp "dp14_profile.<module>": the DSA / AR / experts split is recovered from program order"""
    DA.install()
    P = "dp14_profile.<module>"
    labels = [["ttnn.generic_op", P, "fused.run", 3, "dsa+moe", "-"],  # 0 score / translate / q_rows / o_rows / unshard
              ["ttnn.experimental.topk_large_indices", P, "dsa_select.topk", 3, "dsa+moe", "-"],  # 1
              ["ttnn.transformer.sparse_sdpa", P, "sparse_attend.attend", 3, "dsa+moe", "-"],  # 2
              ["ttnn.generic_op", P, "line_gather.launch", 4, "gdp+moe", "-"],  # 3 unshard, experts, unshard
              ["ttnn.generic_op", P, "resid.run", 3, "dsa+moe", "-"]]  # 4
    seq = [(0, 50), (1, 25), (0, 10), (0, 7), (2, 45), (0, 15), (4, 30), (0, 9), (4, 30),
           (3, 5), (4, 30), (3, 160), (4, 30), (3, 6)]
    t, progs = 0, []
    for li, dur in seq:
        progs.append([0, t, t + dur, dur, 0, li])
        t += dur + 1
    lab, out = DA.recover_comp(labels, [progs])
    fam = [DA.family(*[lab[p[5]][i] for i in (0, 1, 2, 4)]) for p in out[0]]
    assert fam == ["dsa_scoregather", "dsa_topk", "dsa_scoregather", "dsa_qo_rows", "dsa_sparse_attend", "dsa_qo_rows",
                   "resid", "ar_unshard", "resid", "ar_gather", "resid", "experts_idx", "resid", "ar_gather"]
    assert all(not str(lab[p[5]][1]).startswith("dp14_profile") for p in out[0])
