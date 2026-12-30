# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 S5 streamed prefill, host side: the pass protocol (tt/stream.Plan), the streamed-block selection and the
configuration switch. No device."""

import pytest

from models.demos.blackhole.nc95.tt import expert_cache as EC
from models.demos.blackhole.nc95.tt import stream as ST


def _pass(plan, order):
    plan.begin()
    for o in order:
        plan.weights(o)
        plan.done(o)


def test_one_pass_double_buffers_and_waits_for_each_buffers_last_reader():
    order = [9, 10, 11, 12, 13]
    p = ST.Plan(order)
    _pass(p, order)
    assert p.log == [
        ("upload", 0, 0, False), ("upload", 1, 1, False),
        ("wait_upload", 0), ("free", 0), ("upload", 2, 0, True),
        ("wait_upload", 1), ("free", 1), ("upload", 3, 1, True),
        ("wait_upload", 2), ("free", 0), ("upload", 4, 0, True),
        ("wait_upload", 3), ("free", 1),
        ("wait_upload", 4), ("free", 0),
    ]


def test_every_layer_is_uploaded_once_per_pass_into_buffer_j_mod_2():
    order = list(range(9, 23))
    p = ST.Plan(order)
    for _ in range(3):
        p.log.clear()
        _pass(p, order)
        ups = [a for a in p.log if a[0] == "upload"]
        assert [a[1] for a in ups] == list(range(14)) and all(a[2] == a[1] % 2 for a in ups)
        # an upload is enqueued before its layer's wait, and every upload but the pass's first two waits for a reader
        for j in range(14):
            assert p.log.index(("upload", j, j % 2, ups[j][3])) < p.log.index(("wait_upload", j))
        assert all(a[3] for a in ups[2:])


def test_second_pass_waits_for_the_previous_pass_readers():
    """Odd layer count: buffer 1 still holds layer 1 (not re-uploaded); buffer 0's upload waits for its last reader."""
    order = [9, 10, 11]
    p = ST.Plan(order)
    _pass(p, order)
    p.log.clear()
    p.begin()
    assert p.log == [("upload", 0, 0, True)]
    p.log.clear()
    q = ST.Plan([9, 10, 11, 12])
    _pass(q, [9, 10, 11, 12])
    q.log.clear()
    q.begin()
    assert q.log == [("upload", 0, 0, True), ("upload", 1, 1, True)]


def test_two_or_fewer_layers_stay_resident_in_the_buffers():
    p = ST.Plan([9, 10])
    _pass(p, [9, 10])
    p.log.clear()
    _pass(p, [9, 10])
    assert [a for a in p.log if a[0] in ("upload", "wait_upload")] == []


def test_an_unannounced_pass_uploads_at_the_layer():
    """No begin() (a > 16-row forward the model did not announce): the layer's upload is enqueued at its weights."""
    order = [9, 10, 11]
    p = ST.Plan(order)
    p.weights(9)
    assert p.log == [("upload", 0, 0, False), ("wait_upload", 0)]


def test_streamed_blocks_follow_the_config():
    blocks = [{"ffn": "moe" if i not in (0, 1, 2, 6, 11, 16, 21, 26, 31, 35) else "dense"} for i in range(38)]
    mb = EC.moe_blocks(blocks)
    cfg = EC.config_from_env({"NC95_EXPERT_CACHE": "on"})
    assert cfg.stream and EC.streamed_blocks(cfg, blocks) == {mb[o] for o in cfg.cached}
    assert len(EC.streamed_blocks(cfg, blocks)) == 14
    assert EC.streamed_blocks(None, blocks) == set()
    assert EC.streamed_blocks(EC.config_from_env({"NC95_EXPERT_CACHE": "on", "NC95_EXPERT_CACHE_PROBE": "1"}), blocks) == set()
    off = EC.config_from_env({"NC95_EXPERT_CACHE": "on", "NC95_EXPERT_CACHE_STREAM": "0"})
    assert not off.stream and EC.streamed_blocks(off, blocks) == set()


def test_buffer_bytes_match_the_ledger():
    from models.demos.blackhole.nc95.tt import banked_host as BH

    assert ST.STREAM_BUFFERS == EC.STREAM_BUFFERS
    for bits in (4, 8):
        per_card = ST.STREAM_BUFFERS * sum(BH.half_layout(k, bits=bits).image_bytes for k in ST.KINDS)
        assert per_card / 1e9 == pytest.approx(EC.STREAM_BUFFERS * EC.layer_gb(bits), rel=1e-3)


class _Ev:
    def __init__(self, n):
        self.n = n


def _fake_streamer(monkeypatch, nonblocking, order=(9, 10, 11, 12), breaks=None):
    """A Streamer without a device: buffers / host tensors are names, ttnn's queue calls are logged."""
    import ttnn

    log, n = [], [0]

    def copy(host, dev, cq_id=None, blocking=True):
        log.append(("copy", host, dev, cq_id, blocking))

    def record(mesh, cq_id=0):
        n[0] += 1
        log.append(("record", cq_id, n[0]))
        return _Ev(n[0])

    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", copy)
    monkeypatch.setattr(ttnn, "record_event", record)
    monkeypatch.setattr(ttnn, "wait_for_event", lambda cq, ev: log.append(("wait", cq, ev.n)))
    monkeypatch.setattr(ttnn, "event_synchronize", lambda ev: log.append(("sync", ev.n)))
    monkeypatch.setattr(ttnn, "deallocate", lambda t: log.append(("free_t", t)))
    monkeypatch.setattr(ST, "nonblocking_upload_supported", lambda: True)
    monkeypatch.setenv(ST.BREAK_ENV, breaks or "")
    s = ST.Streamer.__new__(ST.Streamer)
    s.mesh, s.tp, s.cq = object(), 2, 1
    s.plan = ST.Plan(order)
    s.buffers = [{k: type("B", (), {"t": f"buf{b}.{k}"})() for k in ST.KINDS} for b in range(2)]
    s.host = {o: {k: f"host{o}.{k}" for k in ST.KINDS} for o in order}
    s._init_state(nonblocking)
    return s, log


def _walk(s, order, passes=2):
    s.prepin()
    for _ in range(passes):
        s.begin()
        for o in order:
            s.weights(o)
            s.done(o)


def test_nonblocking_walk_equals_the_blocking_one(monkeypatch):
    """q38fn PU1b: the same records, waits, copies and fences in the same order; only the copies' blocking differs."""
    order = (9, 10, 11, 12, 13)
    a, la = _fake_streamer(monkeypatch, False, order)
    _walk(a, order)
    b, lb = _fake_streamer(monkeypatch, True, order)
    _walk(b, order)
    assert a.nonblocking is False and b.nonblocking is True
    strip = lambda log: [e[:4] if e[0] == "copy" else e for e in log]  # noqa: E731
    assert strip(la) == strip(lb)
    assert all(e[4] is True for e in la if e[0] == "copy") and all(e[4] is False for e in lb if e[0] == "copy")


def test_each_pass_ends_with_a_fence_and_close_fences_then_releases(monkeypatch):
    order = (9, 10, 11)
    s, log = _fake_streamer(monkeypatch, True, order)
    _walk(s, order, passes=1)
    assert log[-1][0] == "sync" and s.fences == 2  # prepin + the pass
    # every upload's event is waited on by queue 0 before its layer, and each upload into a used buffer waits on cq 1
    waits0 = [e for e in log if e[0] == "wait" and e[1] == 0]
    waits1 = [e for e in log if e[0] == "wait" and e[1] == 1]
    assert len(waits0) == s.uploads and len(waits1) == 1  # pass: 3 uploads (layer 1 stayed), 1 into a used buffer
    log.clear()
    s._last_up = _Ev(99)
    s.close()
    assert log[0] == ("sync", 99) and s.host == {} and [e[0] for e in log[1:]] == ["free_t"] * 4


def test_break_controls_drop_exactly_one_wait(monkeypatch):
    order = (9, 10, 11, 12)
    base, lb = _fake_streamer(monkeypatch, True, order)
    _walk(base, order)
    up, lu = _fake_streamer(monkeypatch, True, order, breaks="upload")
    _walk(up, order)
    fr, lf = _fake_streamer(monkeypatch, True, order, breaks="free")
    _walk(fr, order)
    w = lambda log, cq: [e for e in log if e[0] == "wait" and e[1] == cq]  # noqa: E731
    assert w(lu, 0) == [] and len(w(lu, 1)) == len(w(lb, 1)) > 0
    assert w(lf, 1) == [] and len(w(lf, 0)) == len(w(lb, 0)) > 0


def test_pinned_cache_covers_the_streamed_layers():
    b = ST.pinned_cache_bytes(14)
    assert b == 27 << 30 == 16 * 4 * 452_984_832  # 14 layers + 2 margin, both cards, w1 + w2
    assert ST.host_bytes_for(23, 2, 8) == 23 * 4 * 855_638_016 <= ST.pinned_cache_bytes(23, bits=8) == 80 << 30


@pytest.mark.parametrize("bits,one,buffers,host_gb", [(4, 905_969_664, 1.812, 25.37), (8, 1_711_276_032, 3.423, 47.92)])
def test_summary_sizes_the_device_layouts_the_streamer_holds(bits, one, buffers, host_gb):
    """Streamer.lay holds fused.xlayout.Layout (no image_bytes); summary() (n38_probe_check / n38_tf_rows / serving
    logs) sized it through banked_host's math and crashed at the end of a streamed run (sim S5 arm B, 2026-12-25).
    Per card with bf4: two buffer pairs of one layer's w1 + w2 = 2 x 0.906 GB; host: 14 layers x 2 cards."""
    pytest.importorskip("ttnn")
    from models.demos.blackhole.nc95.tt import banked_host as BH
    from models.demos.blackhole.nc95.tt import cache_manager as CM
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    s = ST.Streamer.__new__(ST.Streamer)
    s.tp, s.cq, s.plan = 2, 1, ST.Plan(list(range(14)))
    s.lay = {k: CM.device_layout(k, BH.ALL_EXPERTS, bits) for k in ST.KINDS}
    assert all(isinstance(v, XL.Layout) for v in s.lay.values())
    s._init_state(False)
    assert one == sum(BH.matrix_layout(k, bits=bits).image_bytes for k in ST.KINDS)
    assert s.bytes_per_card() == 2 * one and s.host_bytes() == 14 * 2 * one
    sm = s.summary()
    assert sm["buffers_gb_per_card"] == buffers and sm["host_gb"] == host_gb and sm["uploads"] == 0
