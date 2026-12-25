# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""N38 soak run 1 (12-25): a first-use capture held its eager step's outputs while residency took the table it keeps
after a capture (tt/residency State.ref). When the step returned, those outputs were freed. The next eager section
(release, prefill_chunk, prefill) then saw entry blocks gone, which counts as freed_unexpected and releases every
trace; every key was recorded again, and the cycle repeated (freed_unexpected 4, captures 8 -> 18). The freed blocks
were a plain lane's host-draw logits (fp32 [1, 1, 32, V/tp]: 2,097,152 B per bank) and its hidden (bf16
[1, 1, 32, 3072]: 24,576 B per bank). The lane's plain decoder had no persistent logits tile: open_serving makes one
only for plain[0].

The real capture sites run here on tt/residency over a fake mesh (tests/n54_fake_residency):
decode.Decoder.step, decode.SpecDecoder._exec and lanes._Traced._exec. A fake device tensor frees its block when its
last Python reference goes, as a ttnn device tensor does. The serving case: a host-sampled request joins live lanes
(its plain decoder's first "h" step is eager, then captured), then a release, two prefill chunks and a prefill run as
eager sections, then the plain step replays. Expected: 0 freed_unexpected, 0 mismatches, 0 evictions, no forced
release, and exactly one recording beyond the open's (the plain form's first use). On the code before this fix every
case fails: the eager outputs were alive at the capture.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.nc95.tests import n54_fake_residency as FR
from models.demos.blackhole.nc95.tt import decode as Dc
from models.demos.blackhole.nc95.tt import lanes as LN
from models.demos.blackhole.nc95.tt import residency as RS

LOGITS_B = 2_097_152 * FR.BANKS  # fp32 [1, 1, 32, 131072] (V / tp): run 1's 2,097,152 B per bank
HIDDEN_B = 24_576 * FR.BANKS  # bf16 [1, 1, 32, 3072]: run 1's 24,576 B per bank


class DevTensor(FR.FakeTensor):
    """a device tensor that frees its DRAM block when its last reference goes (ttnn's buffer ownership)"""

    def __init__(self, mesh, size):
        t = mesh.allocate_tensor_on_device((size // 2,), "bf16", "tile", mesh)
        super().__init__(t.addr, t.size)
        self.mesh = mesh

    def __del__(self):
        self.mesh.deallocate(self)


class Tracer:
    """segments.Tracer's surface: capture runs the body once more (its outputs are the trace's) and takes region"""

    def __init__(self, mesh):
        self.mesh, self.replays = mesh, 0

    def capture(self, fn, label=None, on_begin=None):
        tid = self.mesh.capture(12.0)
        if on_begin is not None:
            on_begin(tid)
        return tid, fn()

    def replay(self, tid):
        self.replays += 1

    def release(self, tid):
        self.mesh.release(tid)


@pytest.fixture
def m(monkeypatch):
    mesh = FR.install(monkeypatch)
    forced = []
    m = SimpleNamespace(mesh=mesh, serving={"open": True}, decoders=[], emb=torch.zeros(16, 4),
                        kv_grow=lambda st, n: None, forced=forced)
    m.release_traces = lambda force=False: forced.append(force) if force else None
    m.tracer = Tracer(mesh)
    from models.demos.blackhole.nc95.tt import gdp

    monkeypatch.setattr(gdp, "settle", lambda states: None)
    monkeypatch.setattr(Dc, "gdp_states", lambda m_, st: [], raising=False)
    monkeypatch.setattr(Dc, "step_bucket", lambda n, smax: 4096)
    monkeypatch.setattr(Dc, "trace_mb", lambda mesh: 0.0)
    monkeypatch.setattr(LN, "trace_mb", lambda mesh: 0.0)
    host = SimpleNamespace(get_device_tensors=lambda t: [t], to_torch=lambda t: torch.zeros(1, 4))
    monkeypatch.setattr(Dc, "ttnn", host)
    monkeypatch.setattr(LN, "ttnn", host)
    return m


def _open(m, n_records=8):
    """the open: persistent buffers made, the sampled steps recorded, the table taken (serving.open_serving)"""
    s = RS.state(m)
    for i in range(n_records):
        FR.capture_unit(m, SimpleNamespace(traces={}), ("step_s", i), mb=12.0)
    s.ref = RS.snapshot(m.mesh)
    RS.opened(m)
    return s.stats["captures"]


def _plain(m, persistent_tile):
    """a lane's plain decoder (decode.Decoder) whose step runs the real step() with a fake _run: the "h" form returns
    the logits (the persistent tile, or a fresh output as plain[1..3] had in run 1) and the hidden"""
    d = object.__new__(Dc.Decoder)
    d.m, d.st, d.rows, d.smax, d.use_trace = m, {}, 1, 262144, True
    d.traces, d.capture_s, d.trace_mb, d.samp = {}, {}, {}, None
    d.inp = SimpleNamespace(set=lambda x, p: None)
    d.lg_h = DevTensor(m.mesh, LOGITS_B) if persistent_tile else None

    def run(Sp, kind="g"):
        h = DevTensor(m.mesh, HIDDEN_B)
        return (d.lg_h if d.lg_h is not None else DevTensor(m.mesh, LOGITS_B)), h

    d._run = run
    d._token = lambda pair, kind, params, pos0: torch.tensor([3])
    return d


HOST = SimpleNamespace(greedy=False, device_ok=False)  # a host-sampled row (logprobs / penalties)


def _sections(m):
    """the eager sections after the plain lane joined: a release, two prefill chunks (a transient inside), a prefill"""
    with RS.section(m, "release"):
        pass
    for _ in range(2):
        with RS.section(m, "prefill_chunk"):
            t = DevTensor(m.mesh, 1 << 20)
            del t
    with RS.section(m, "prefill"):
        pass


@pytest.mark.parametrize("persistent_tile", [True, False], ids=["tile", "fresh_logits"])
def test_a_host_sampled_lane_joining_leaves_no_entry_block_behind(m, persistent_tile):
    opened = _open(m)
    d = _plain(m, persistent_tile)
    m.decoders.append(d)
    assert d.step([5], 100, params=HOST).tolist() == [3]  # first use: eager, then captured
    _sections(m)
    assert d.step([6], 101, params=HOST).tolist() == [3]  # replays
    st = RS.state(m).stats
    assert st.get("freed_unexpected", 0) == 0 and st["mismatch"] == 0, st.get("last")
    assert st["evicted"] == 0 and not m.forced
    assert st["captures"] == opened + 1 and m.tracer.replays == 1


def _unit(m, cls):
    d = object.__new__(cls)
    d.m, d.use_trace, d.warm, d.cur = m, True, True, 4096
    d.traces, d.capture_s, d.trace_mb = {}, {}, {}
    return d


@pytest.mark.parametrize("cls", [Dc.SpecDecoder, LN.LaneSpecDecoder], ids=["spec", "lanes"])
def test_a_unit_capture_leaves_no_entry_block_behind(m, cls):
    opened = _open(m)
    d = _unit(m, cls)
    out = d._exec(("verify", 4096), lambda: DevTensor(m.mesh, HIDDEN_B))  # eager run, then captured
    assert out is not None and out.t.shape == (1, 4)
    _sections(m)  # (right after the capture: a later capture would retake the table and hide a leftover, as in run 1)
    assert d._exec(("draft_s", 4096), lambda: None) is None  # a unit without an output read
    _sections(m)
    st = RS.state(m).stats
    assert st.get("freed_unexpected", 0) == 0 and st["mismatch"] == 0, st.get("last")
    assert st["captures"] == opened + 2 and not m.forced


def test_the_negative_control_still_fails(m):
    """an output kept alive across the capture and freed afterwards is still caught (the rule is not weakened)"""
    _open(m)
    keep = DevTensor(m.mesh, HIDDEN_B)
    d = _unit(m, Dc.SpecDecoder)
    d._exec(("verify", 4096), lambda: DevTensor(m.mesh, HIDDEN_B))
    del keep  # made before the capture, alive at it, freed before the next section
    with RS.section(m, "release"):
        pass
    assert RS.state(m).stats.get("freed_unexpected", 0) == 1 and m.forced == [True]


def test_every_lanes_plain_decoder_gets_its_logits_tile_before_the_open(monkeypatch):
    """plain[1..] get the persistent host-draw tile before open_serving runs (its fit check sees them); plain[0]'s is
    open_serving's own"""
    from models.demos.blackhole.nc95.tools import nc95_vllm as NV

    src = open(NV.__file__).read()
    i = src.index("for d in self.plain[1:]:")
    j = src.index("self.serving = _open(")
    assert i < j and "host_logits_buf()" in src[i:j]


def test_one_recording_line_per_capture(m, capsys):
    """N38 soak: residency.capturing prints one "nc95 recording: {...}" line per recording (the soak client fails a
    (decoder, key) recorded twice without an eviction for room); make_room's evictions are named in the line"""
    import json

    _open(m, n_records=2)
    capsys.readouterr()
    d = _unit(m, Dc.SpecDecoder)
    m.decoders.append(d)
    d._exec(("verify", 4096), lambda: DevTensor(m.mesh, HIDDEN_B))
    d.release_key(("verify", 4096))
    RS.state(m).sizes[RS.size_key(d, ("verify", 4096))] = 1e4  # bigger than the region: the LRU must evict
    other = _unit(m, LN.LaneSpecDecoder)
    m.decoders.append(other)
    other._exec(("step_s", 4096), lambda: None)
    RS.state(m).sizes.clear()
    RS.state(m).sizes[RS.size_key(d, ("verify", 4096))] = 1e4
    d._exec(("verify", 4096), lambda: DevTensor(m.mesh, HIDDEN_B))
    lines = [json.loads(x.split("nc95 recording: ", 1)[1]) for x in capsys.readouterr().out.splitlines()
             if x.startswith("nc95 recording: {")]
    assert [(x["dec"], x["key"], x["since_open"]) for x in lines] == [
        ("SpecDecoder#0", "('verify', 4096)", 1), ("LaneSpecDecoder#1", "('step_s', 4096)", 2),
        ("SpecDecoder#0", "('verify', 4096)", 3)]
    assert lines[2]["evicted"] == [["LaneSpecDecoder#1", "('step_s', 4096)"]] and lines[0]["evicted"] == []
    assert all(x["s"] >= 0 and "trace_mb" in x and x["n"] == x["since_open"] + 2 for x in lines)
