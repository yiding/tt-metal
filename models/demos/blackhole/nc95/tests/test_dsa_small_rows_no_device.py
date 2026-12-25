# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35: the prefill write of the small tile K / V caches (DSA._write_rows_kvp) and the failed-prefill cleanup.

1. A pass with pos < small < pos + T writes its small K / V rows with kv_write.tile_rows (position and row count are
   runtime args), never ttnn.slice + fill_cache: those programs depended on small - pos, one per continuation start,
   never warmed (post2 g_gate262 fronts, 2026-12-22: SliceDeviceOperation miss). keep_front still runs first on front
   rows; the ik cache and passes that end inside the small caches keep fill_cache (with the N25 padding zeroing).
2. model.release_failed_pass drops the finished frames' locals of a failed prefill before the table upload.
3. The vLLM backend refuses a prefix cache when the DSA key cache is shorter than topk (dense continuation path,
   never warmed under SELECT >= 2).
Opens no device: the ttnn calls are recorded.
"""

import gc
import weakref

import pytest

from models.demos.blackhole.nc95.tt import dsa as DS
from models.demos.blackhole.nc95.tt.dsa import PrefillPos
from models.demos.blackhole.nc95.tt.fused import kv_write


class _T:
    def __init__(self, name, rows, w=256, dtype=DS.ttnn.bfloat16):
        self.name, self.shape, self.dtype = name, (1, 1, rows, w), dtype


@pytest.fixture
def rec(monkeypatch):
    log = []
    monkeypatch.setattr(DS.ttnn, "multiply", lambda x, m: _T(x.name + "*m", x.shape[-2], x.shape[-1], x.dtype))
    monkeypatch.setattr(DS.ttnn, "slice", lambda *a, **k: log.append(("slice",)) or _T("s", 0))
    monkeypatch.setattr(DS.ttnn, "fill_cache", lambda c, x, b, update_idx: log.append(("fill", c.name, x.name, int(update_idx))))
    monkeypatch.setattr(DS.ttnn, "fill_implicit_tile_padding", lambda x, v: log.append(("padzero", x.name)))
    monkeypatch.setattr(DS.ttnn, "update_cache", lambda c, x, p: log.append(("update", c.name)))
    monkeypatch.setattr(DS.ttnn, "deallocate", lambda x: None)
    monkeypatch.setattr(kv_write, "keep_front", lambda x, c, pos, front: log.append(("front", c.name, x.name, int(pos), front)))
    monkeypatch.setattr(kv_write, "tile_rows", lambda x, c, pos, rows: log.append(("tile_rows", c.name, x.name, int(pos), rows)))
    monkeypatch.setattr(kv_write, "chunk_rows", lambda k, v, kvp, pos, T, lo=0: log.append(("chunk", int(pos), T, lo)))
    return log


def _layer():
    L = object.__new__(DS.DSALayer)
    L.hd = 256
    return L


def _st(small=2048, smax=262144):
    return {"k": _T("K", small), "v": _T("V", small), "ik": _T("IK", smax, 128), "kvp": _T("KVP", smax, 512)}


def _write(L, st, pos, T, front=0, mask=True):
    k, v, ki = _T("k", T), _T("v", T), _T("ki", T, 128)
    p = PrefillPos(pos, T, 2048, rowmask=_T("m", T, 1) if mask else None, front=front)
    L._write_rows_kvp(st, p, k, v, ki)


@pytest.mark.parametrize("pos,T,front", [(32, 2048, 0), (32, 2048, 1), (672, 1536, 28), (1984, 256, 16), (0, 4096, 0)])
def test_small_rows_past_the_cache_end_use_tile_rows(rec, pos, T, front):
    _write(_layer(), _st(), pos, T, front)
    assert ("slice",) not in rec
    tiles = [e for e in rec if e[0] == "tile_rows"]
    assert tiles == [("tile_rows", "K", "k*m", pos, 2048 - pos), ("tile_rows", "V", "v*m", pos, 2048 - pos)]
    assert [e for e in rec if e[0] == "fill"] == [("fill", "IK", "ki*m", pos)]  # the index-key cache keeps fill_cache
    fronts = [e for e in rec if e[0] == "front"]
    assert fronts == ([("front", n, x, pos, front) for n, x in (("IK", "ki*m"), ("K", "k*m"), ("V", "v*m"))] if front else [])
    for c in ("K", "V"):  # front rows are kept before the copy reads x
        assert rec.index(("tile_rows", c, c.lower() + "*m", pos, 2048 - pos)) > (
            rec.index(("front", c, c.lower() + "*m", pos, front)) if front else -1)


def test_passes_inside_the_small_caches_keep_fill_cache(rec):
    _write(_layer(), _st(), 0, 1024)
    _write(_layer(), _st(), 1024, 1024, front=3)
    fills = [e for e in rec if e[0] == "fill"]
    assert fills == [("fill", c, x, p) for p in (0, 1024) for c, x in (("IK", "ki*m"), ("K", "k*m"), ("V", "v*m"))]
    assert not [e for e in rec if e[0] in ("tile_rows", "slice")]


def test_passes_past_the_small_caches_write_only_ik(rec):
    _write(_layer(), _st(), 2048, 1024)
    assert [e[1] for e in rec if e[0] == "fill"] == ["IK"] and not [e for e in rec if e[0] == "tile_rows"]


def test_tile_rows_refuses_unaligned_or_overlong(monkeypatch):
    class D:
        def __init__(self, rows, w=256):
            self.dtype, self.layout = DS.ttnn.bfloat16, DS.ttnn.TILE_LAYOUT
            self.padded_shape = (1, 1, rows, w)

        def memory_config(self):
            return DS.ttnn.DRAM_MEMORY_CONFIG

        def is_sharded(self):
            return False

    for pos, rows in ((16, 32), (32, 48), (2016, 64), (0, 0)):
        with pytest.raises(ValueError):
            kv_write.tile_rows(D(4096), D(2048), pos, rows)


def test_release_failed_pass_frees_the_pass_locals():
    from models.demos.blackhole.nc95.tt.model import release_failed_pass

    class Buf:
        pass

    ref = []

    def failing_pass():
        b = Buf()  # a pass intermediate
        ref.append(weakref.ref(b))
        raise RuntimeError("miss")

    class Masks(dict):
        pass

    masks = Masks(a=1)
    try:
        failing_pass()
    except RuntimeError as e:
        assert ref[0]() is not None  # held by the traceback's frame
        release_failed_pass(e, masks)
        gc.collect()
        assert ref[0]() is None and not masks


def test_prefix_cache_refused_below_topk(monkeypatch):
    from models.demos.blackhole.nc95.tools import nc95_vllm as NV
    from models.demos.blackhole.nc95.tt import serving as SV

    class Layer:
        topk = 2048

        @staticmethod
        def smax(st):
            return st["n"]

    class M:
        layers = {0: {"kind": "gdp"}, 3: {"kind": "dsa", "mixer": Layer()}}

    monkeypatch.setattr(SV, "CONTINUE", True)
    monkeypatch.setattr(SV, "PREFILL_SELECT", 2)
    with pytest.raises(ValueError, match="max-model-len"):
        NV.refuse_short_cache_continuations(M(), {"layers": {3: {"n": 1024}}})
    NV.refuse_short_cache_continuations(M(), {"layers": {3: {"n": 2048}}})
    monkeypatch.setattr(SV, "PREFILL_SELECT", 1)
    NV.refuse_short_cache_continuations(M(), {"layers": {3: {"n": 1024}}})


def test_pad_rows_are_zeroed_by_a_bf16_multiply_only(rec):
    """padding audit: the row mask zeroes a fixed form's pad rows with x * 0. In bf16 that is 0 for any x (FPU, or the
    LLK's 16-bit-dest rule); an fp32 multiply is the IEEE SFPU product, so 0 * NaN / inf would reach the caches. The
    write refuses an fp32 input instead of passing a non-finite pad row on."""
    L, st = _layer(), _st()
    k, v, ki = _T("k", 256, dtype=DS.ttnn.float32), _T("v", 256), _T("ki", 256, 128)
    p = PrefillPos(32, 256, 2048, rowmask=_T("m", 256, 1), front=0)
    with pytest.raises(AssertionError):
        L._write_rows_kvp(st, p, k, v, ki)
