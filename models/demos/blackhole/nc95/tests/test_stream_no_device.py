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

    per_card = ST.STREAM_BUFFERS * sum(BH.matrix_layout(k).image_bytes for k in ST.KINDS)
    assert ST.STREAM_BUFFERS == EC.STREAM_BUFFERS
    assert per_card / 1e9 == pytest.approx(EC.STREAM_BUFFERS * EC.LAYER_GB, rel=1e-3)
