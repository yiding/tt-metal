# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 (12-25) serving.open_serving keeps the device embedding table in place (serving.keep_table) only with trace
residency on and the largest free block >= the pass need + KEEP_TABLE_RESERVE_GB: then no release before the warm, no
place_embedding (upload / release / upload) and no released-budget measure at the end, the table's address unchanged,
both budgets the resident one, program_dram_mb without the table, the decision recorded. Otherwise the N33 path
(release, place, measure) as before. Fakes only: the table is a fake DevEmbedding that logs every release / upload."""

from types import SimpleNamespace

import pytest

from models.demos.blackhole.nc95.tt import model as M
from models.demos.blackhole.nc95.tt import residency as RS
from models.demos.blackhole.nc95.tt import runtime as RT
from models.demos.blackhole.nc95.tt import serving as SV

TABLE_GB = 0.805


class FakeTable:
    """DevEmbedding's release / upload / resident / moved; uploads land at `next_addr` (a move if it differs)"""

    def __init__(self, log, addr=1000):
        self.log, self.addr, self.next_addr, self.moved, self._res = log, addr, addr, False, True

    @property
    def resident(self):
        return self._res

    def release(self):
        self.log.append("release")
        self._res = False

    def upload(self):
        self.log.append("upload")
        self.moved = self.next_addr != self.addr
        self.addr, self._res = self.next_addr, True


def _open(monkeypatch, resident, largest_gb, moves=False):
    log = []
    emb = FakeTable(log)
    if moves:
        emb.next_addr = 2000
    mesh = SimpleNamespace(set_program_cache_misses_allowed=lambda v: None)
    m = SimpleNamespace(cache_path=None, mesh=mesh, max_ctx=262144, lanes=2, serve_seg=None, serving=None, emb_dev=emb,
                        release_traces=lambda force=False: None, row_mask=lambda F, x: None,
                        samp_host=lambda: None, make_constants=lambda: {}, reset_state=lambda st: None,
                        masks=SimpleNamespace(clear=lambda: None), prefill_seg=lambda: 8192, cache_rows=lambda: 8192,
                        _budget_mb=None)
    # the free view: the table's 0.805 GB comes back as its own block when released (it never merges here)
    view = lambda mesh: {"free_gb": 1.8 + (0.0 if emb.resident else TABLE_GB), "allocated_gb": 30.0,  # noqa: E731
                         "largest_free_gb": largest_gb}
    n = [0, None]

    def snap(mesh):  # "before", "after_prefill", "after": the table counts later only if it was released at "before"
        n[0] += 1
        if n[0] == 1:
            n[1] = emb.resident
        extra = 150e6 + (0.0 if n[1] else TABLE_GB * 1e9) if n[0] >= 2 else 0.0
        return {"entries": 10 * (n[0] >= 2), "dram_bytes": extra, "l1_small_bytes": 0}

    monkeypatch.setattr(SV, "serve_forms", lambda m, seg: [seg])
    monkeypatch.setattr(SV, "snap", snap)
    monkeypatch.setattr(SV, "warm_prefill", lambda m, st, seg, info: log.append(("warm", emb.resident)))
    monkeypatch.setattr(SV, "warm_decoder", lambda m, d, sampled: 0)
    monkeypatch.setattr(SV, "warm_masks", lambda m, flat: 0)
    monkeypatch.setattr(SV, "record_resident", lambda m, decs: {})
    monkeypatch.setattr(SV, "ring_record", lambda mesh: {})
    seen = {}
    monkeypatch.setattr(SV, "prefill_margin", lambda m, seg, info, rel: seen.setdefault("released", rel))
    monkeypatch.setattr(RT, "dram_view", view)
    monkeypatch.setattr(M, "prefill_need_mb", lambda rows, *a: 1048.6)
    monkeypatch.setattr(RS, "RESIDENT", resident)
    monkeypatch.setattr(RS, "region_mb", lambda mesh: (0.0, 192.0))
    monkeypatch.setattr(RS, "table_offset", lambda mesh: 0)
    monkeypatch.setattr(RS, "snapshot", lambda mesh: {})
    monkeypatch.setattr(RS, "state", lambda m: SimpleNamespace(ref=None))
    info = SV.open_serving(m, [{}], [SimpleNamespace()], seg=8192, forbid=True)
    return info, log, emb, m, seen


def test_kept_with_residency_and_room_no_move_anywhere(monkeypatch):
    largest = 1.0486 + SV.KEEP_TABLE_RESERVE_GB + 0.5  # probe run 3: 1.987 GB before open_serving
    info, log, emb, m, seen = _open(monkeypatch, True, largest, moves=True)
    k = info["table_kept"]
    assert k["kept"] and k["resident"] and k["reserve_gb"] == SV.KEEP_TABLE_RESERVE_GB
    assert k["largest_before_gb"] == round(largest, 4) and "largest_after_gb" in k
    assert "release" not in log and "upload" not in log  # no release before the warm, no place, no measure
    assert ("warm", True) in log  # the warm ran with the table resident
    assert emb.addr == 1000 and not emb.moved and emb.resident
    assert info["emb_moved_end"] is False
    rb = M.PREFILL_SEG_FRAC * largest * 1e3
    assert m._budget_mb == (pytest.approx(rb), pytest.approx(rb))
    assert seen["released"] is None
    assert info["program_dram_mb"] == pytest.approx(150.0)  # nothing subtracted for a table that was in both snaps


def test_not_kept_with_residency_off_takes_the_n33_path(monkeypatch):
    info, log, emb, m, seen = _open(monkeypatch, False, 1.9867)
    k = info["table_kept"]
    assert not k["kept"] and "residency off" in k["why"]
    assert log[0] == "release" and ("warm", False) in log
    assert log.count("upload") == 3 and log.count("release") == 3  # before the warm; place (upload, release, upload); end
    assert seen["released"] is not None and len(info["budget_mb"]) == 2


def test_not_kept_when_only_the_reserve_is_missing(monkeypatch):
    largest = 1.0486 + SV.KEEP_TABLE_RESERVE_GB - 0.01  # the pass fits, the open's own allocations might not
    info, log, emb, m, seen = _open(monkeypatch, True, largest)
    k = info["table_kept"]
    assert not k["kept"] and "reserve" in k["why"]
    assert log[0] == "release" and ("warm", False) in log and log.count("upload") == 3


def test_the_out_of_memory_message_names_the_case(monkeypatch):
    import inspect

    src = inspect.getsource(SV.open_serving)
    assert 'how = "resident (kept in place)" if keep["kept"] else "released"' in src
    assert "with the embedding table {how}" in src


# ------------------------------------------------------------------------------------------- MoELayer load check
class _PastCheck(Exception):
    pass


def _moe(W, streamed):
    from models.demos.blackhole.nc95.tt.moe import MoELayer

    ops = SimpleNamespace(tp=2, mesh=None)
    d = SimpleNamespace(n_experts=512, topk_experts=10, routed_scale=1.0)
    ck = SimpleNamespace(f32=lambda name: (_ for _ in ()).throw(_PastCheck(name)))  # the first step after the check
    return MoELayer(ops, W, "L7.moe", ck, "layers.7.", d, streamed=streamed)


def _weights(drop=()):
    from models.demos.blackhole.nc95.tt.moe import MoELayer

    return {"L7.moe" + s: object() for s in MoELayer.WEIGHTS if s not in drop}


def test_moe_load_check_cache_off_names_the_layer_and_the_weight():
    with pytest.raises(ValueError, match=r"L7\.moe: weights not loaded: \['L7\.moe\.w1'\]"):
        _moe(_weights(drop=(".w1",)), streamed=False)
    with pytest.raises(ValueError, match=r"L7\.moe\.gate"):
        _moe(_weights(drop=(".gate",)), streamed=True)  # streamed only excuses w1 / w2


def test_moe_load_check_streamed_layer_without_full_experts_passes_and_with_them_fails():
    with pytest.raises(_PastCheck):
        _moe(_weights(drop=(".w1", ".w2")), streamed=True)
    with pytest.raises(_PastCheck):
        _moe(_weights(), streamed=False)
    with pytest.raises(ValueError, match="must not hold its full expert weights"):
        _moe(_weights(), streamed=True)


def test_model_passes_streamed_only_for_the_streamed_blocks():
    import inspect

    src = inspect.getsource(M.NC95Device.__init__)
    assert "streamed = expert_cache.streamed_blocks(self._xcfg, d.blocks)" in src
    assert 'MoELayer(ops, W, f"L{mi}.moe", ck, pre, d, expert_ck, streamed=bi in streamed)' in src
    assert 'MoELayer(ops, W, "mtp.moe", ck, p, d, expert_ck)' in src  # the drafter's MoE is never streamed
