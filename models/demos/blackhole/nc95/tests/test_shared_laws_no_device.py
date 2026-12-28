# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N45b: the shared lane-major draft-law store (tt/fused/samp_ctl.SharedLaws) and its host tracking, with the device
buffers faked (no device): a lane's B=1 SampCtl addresses slots lane * K; `invalidate(lanes)` clears only those lanes'
slots; `keep` holds only for exactly the noted drafts / params / position; `forget` and another decoder's note end it.
Plus a source check that the kernels count every draft-law index from qbase (their first_law)."""

import re
from pathlib import Path
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import sampling as S  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import samp_ctl as SC  # noqa: E402

FUSED = Path(__file__).resolve().parents[1] / "tt" / "fused"


@pytest.fixture
def fake(monkeypatch):
    """qbuf as a host list of 64 words; device writes land in it"""
    store = {}

    def u32(mesh, n):
        t = SimpleNamespace(words=[0] * n)
        return t

    monkeypatch.setattr(SC, "_u32", u32)
    monkeypatch.setattr(SC, "_qcache", lambda mesh, vocab, tp: SimpleNamespace())
    monkeypatch.setattr(SC.ttnn, "ReplicateTensorToMesh", lambda mesh: None)
    monkeypatch.setattr(SC.ttnn, "from_torch", lambda x, **kw: x)
    monkeypatch.setattr(SC.resid, "cores_for", lambda mesh, n: [None] * n)

    def h2d(x, t):
        t.words = [int(v) & 0xFFFFFFFF for v in x.reshape(-1).tolist()]

    monkeypatch.setattr(SC.ttnn, "copy_host_to_device_tensor", h2d)
    monkeypatch.setattr(SC.SampCtl, "read_qbuf", lambda self: __import__("torch").tensor(self.qbuf.words))
    return store


def ctl(B, k):
    return SimpleNamespace(mesh=None, B=B, R=k + 1, k=k)


def test_qbase_and_lane_clear(fake):
    k = 2
    laws = SC.SharedLaws(None, 1024, 2, 2, k)
    multi = SC.SampCtl(ctl(2, k), 1024, 2, laws=laws)
    one = [SC.SampCtl(ctl(1, k), 1024, 2, laws=laws, lane=l) for l in range(2)]
    assert multi.qbase == 0 and [o.qbase for o in one] == [0, k]
    assert all(o.qbuf is laws.qbuf for o in [multi, *one])
    laws.qbuf.words = list(range(1, 65))  # both lanes' slots "valid"
    one[1].invalidate()  # lane 1's B=1 decoder: its slots k .. 2k-1 only
    w = laws.qbuf.words
    assert w[: k * 8] == list(range(1, k * 8 + 1)) and w[k * 8 : 2 * k * 8] == [0] * (k * 8)
    assert w[2 * k * 8 :] == list(range(2 * k * 8 + 1, 65))
    multi.invalidate([0])
    assert laws.qbuf.words[: k * 8] == [0] * (k * 8)


def test_keep_exact_and_ownership(fake):
    k = 2
    laws = SC.SharedLaws(None, 1024, 2, 2, k)
    multi = SC.SampCtl(ctl(2, k), 1024, 2, laws=laws)
    one1 = SC.SampCtl(ctl(1, k), 1024, 2, laws=laws, lane=1)
    p = S.RECOMMENDED
    dm, d1 = object(), object()  # decoder identities
    multi.note(1, dm, [5, 6], p, 100)
    assert one1.keep(0, [5, 6], p, 100)  # lane 1's B=1 decoder sees the two-lane decoder's laws for lane 1
    assert not one1.keep(0, [5, 7], p, 100) and not one1.keep(0, [5, 6], p, 101)
    assert not one1.keep(0, [5, 6], S.SamplingParams(temperature=1.0, min_p=0.005, seed=2), 100)
    assert not multi.keep(0, [5, 6], p, 100)  # lane 0 holds nothing
    assert multi.owner_is(1, dm) and not one1.owner_is(0, d1)
    one1.note(0, d1, [8, 9], p, 103)
    assert multi.keep(1, [8, 9], p, 103) and not multi.owner_is(1, dm)
    one1.forget(0)
    assert not multi.keep(1, [8, 9], p, 103)
    multi.note(0, dm, None, p, 7)  # greedy lane: no laws
    assert not multi.keep(0, [], p, 7)


def test_unshared_unchanged(fake):
    sc = SC.SampCtl(ctl(1, 2), 1024, 2)
    assert sc.qbase == 0 and sc.laws is None and sc.owner_is(0, object())
    assert not sc.keep(0, [1, 2], S.RECOMMENDED, 3)
    sc.qbuf.words = [1] * 64
    sc.invalidate([])  # nothing to clear
    assert sc.qbuf.words == [1] * 64
    sc.invalidate([0])  # unshared: the whole buffer (pre-N45b)
    assert sc.qbuf.words == [0] * 64


def test_kernels_index_laws_with_the_first_one():
    """every place of a lane's draft among the laws is counted from first_law (qbase)"""
    code = {n: "\n".join(l.split("//")[0] for l in (FUSED / n).read_text().splitlines()) for n in ("head_sample/kernels/rows.rs", "head_sample/kernels/residual.rs", "samp_ctl/kernels/ctl.rs")}
    for name in ("head_sample/kernels/rows.rs", "head_sample/kernels/residual.rs"):
        places = re.findall(r"(\S+ \+ )?lane \* DRAFTS \+", code[name])
        assert places and all(x.endswith("first_law + ") for x in places), name
    control = code["samp_ctl/kernels/ctl.rs"]
    assert "let law = |draft| (a.first_law + own + draft) * LAW;" in control and "own, start) = (lane * ROWS, lane * DRAFTS," in control
    assert set(re.findall(r"[^\w.]laws\[([^\]]*)\]", control)) == {"q", "q + 1", "q + 2", "q + 3", "i"} and "law(*i))" in control and "zip([1, all as u32" in control


def test_drop_ends_one_lanes_record(fake):
    """N34: SharedLaws.drop(lane) after a lane's state is rewritten outside its decoders (prefix-cache restore / rollback
    / reset / prefill): an identical (drafts, params, position) on the new history must not `keep` the old history's
    laws; the other lane's record stays. LaneDriver._state_changed (the prefix cache's DeviceOps hook) calls it, and so
    does the vLLM backend's (N35)."""
    from types import SimpleNamespace

    from models.demos.blackhole.nc95.tt.lanes import LaneDriver
    from models.demos.blackhole.nc95.tt.prefix_cache import DeviceOps

    laws = SC.SharedLaws(None, 1024, 2, 2, 3)
    params = S.SamplingParams(temperature=1.0, top_p=1.0, min_p=0.005)
    laws.own = [((5, 6), params, 900), ((7, 8), params, 1200)]
    laws.writer = [11, 22]
    sc = SC.SampCtl.__new__(SC.SampCtl)
    sc.laws, sc.lane0 = laws, 1
    assert sc.keep(0, [7, 8], params, 1200)
    laws.drop(1)
    assert not sc.keep(0, [7, 8], params, 1200) and laws.writer[1] is None
    assert laws.own[0] == ((5, 6), params, 900) and laws.writer[0] == 11
    drv = LaneDriver.__new__(LaneDriver)  # the prefix cache's change hook drops the lane through it
    drv.laws = laws
    drv.multi = SimpleNamespace(_dev_next=(1, (7, 8), 1200))
    drv.one = [SimpleNamespace(_dev_next=None), SimpleNamespace(_dev_next=(1, (7, 8), 1200))]
    ops = DeviceOps.__new__(DeviceOps)
    ops.on_change = drv._state_changed
    laws.own[1], laws.writer[1] = ((7, 8), params, 1200), 22
    ops._changed(1)
    assert laws.own[1] is None and laws.writer[1] is None and laws.own[0] is not None
    assert drv.multi._dev_next is None and drv.one[1]._dev_next is None
