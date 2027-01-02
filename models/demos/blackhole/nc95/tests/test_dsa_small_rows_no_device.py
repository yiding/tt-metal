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
4. The serving open warms every cache write a served prefill can make, for every segment size (2026-12-27).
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
        self.name, self.shape, self.padded_shape, self.dtype = name, (1, 1, rows, w), (1, 1, rows, w), dtype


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


# ---------------------------------------------------------------- the open warms every write a served prefill can make
SEGS = [32, 256, 512, 1024, 1536, 2048, 2560, 4096, 8192]  # NC95_PREFILL_SEG takes any multiple of 32; "auto" below


def _open_warm(monkeypatch, seg, max_ctx, paged, mtp):
    """serving.warm_prefill on fakes whose DSA layers do only their real cache writes (_write_rows_kvp).
    Returns (model, state, layer, programs): programs() = the write programs since the last call, by what their key
    holds: tile_rows / keep_front the width and the paged form (positions and rows are runtime args), fill_cache the
    shapes of both tensors."""
    from types import SimpleNamespace as NS

    from models.demos.blackhole.nc95.tt import serving as SV
    from models.demos.blackhole.nc95.tt.fused import row_pick

    log = set()
    tn = DS.ttnn
    w = lambda t: t.shape[-1]  # noqa: E731

    def tile_rows(x, c, pos, rows, pv=None):
        assert pos % 32 == 0 and rows % 32 == 0 and 0 < rows <= x.shape[-2]
        assert pos + rows <= (max_ctx if pv is not None else c.shape[-2])
        log.add(("tile_rows", w(c), pv is not None))

    monkeypatch.setattr(kv_write, "tile_rows", tile_rows)
    monkeypatch.setattr(kv_write, "keep_front", lambda x, c, pos, front, pv=None: log.add(("keep_front", w(c), pv is not None)))
    monkeypatch.setattr(kv_write, "chunk_rows", lambda *a, **k: log.add(("chunk_rows",)))
    monkeypatch.setattr(tn, "fill_cache", lambda c, x, b, update_idx: log.add(("fill", x.shape, c.shape)))
    monkeypatch.setattr(tn, "slice", lambda *a, **k: pytest.fail("a slice: one program per start"))
    monkeypatch.setattr(tn, "multiply", lambda x, m: x)
    monkeypatch.setattr(tn, "fill_implicit_tile_padding", lambda x, v: None)
    monkeypatch.setattr(tn, "deallocate", lambda x: None)
    monkeypatch.setattr(tn, "synchronize_device", lambda m: None)
    monkeypatch.setattr(tn, "ReplicateTensorToMesh", lambda m: None)
    monkeypatch.setattr(tn, "from_torch", lambda t, **k: _T("x", t.shape[-2], t.shape[-1]))
    monkeypatch.setattr(row_pick, "run", lambda h, n: h)
    monkeypatch.setattr(SV.R, "card_tensors", lambda *a, **k: None)
    monkeypatch.setattr(SV, "CONTINUE", True)

    class Layer(DS.DSALayer):
        def __init__(self):
            self.hd, self.ihd, self.topk = 256, 128, 2048

        def smax(self, st):
            return max_ctx

        def write(self, st, a, F, front=0):
            p = PrefillPos(a, F, 8192, rowmask=_T("m", F, 1), front=front)
            self._write_rows_kvp(st, p, _T("k", F), _T("v", F), _T("ki", F, 128))

        def __call__(self, x, st, pos, masks, parts=None):
            self.write(st, int(pos), x.shape[-2], getattr(pos, "front", 0))

        def project(self, x):
            return ("t",) * 6

        def select_programs(self, st, pos, T):  # no two alike: nothing is left out
            return ((id(st), int(pos), T),)

        def prefill_select(self, *a, **k):
            pass

    L = Layer()

    def state():
        s = _st(min(max_ctx, 2048), max_ctx)
        return {**s, "pv": object()} if paged else s

    st = {"layers": {1: state()}, "mtp": state()}
    fwd = lambda x, s, pos, own_x=False: L.write(s["layers"][1], int(pos), x.shape[-2]) or x  # noqa: E731
    m = NS(layers={0: {"kind": "gdp"}, 1: {"kind": "dsa", "mixer": L}}, mtp={"dsa": L} if mtp else None, mesh=None,
           d=NS(dim=8), masks={}, vocab_ar=None, cache_rows=lambda: max_ctx, reset_state=lambda s: None,
           pass_pos=lambda a, n, F, s: a, embed=lambda toks: _T("x", len(toks), 8), warm_forward=fwd, forward_x=fwd,
           head_top1=lambda *a: None, sample_first=lambda *a: None, row_mask=lambda *a, **k: _T("m", 32, 1),
           mtp_x=lambda e, h, s, pos, own_e=False: L.write(s["mtp"], int(pos), e.shape[-2]) or e)
    SV.warm_prefill(m, st, seg, {})

    def programs():
        out = set(log)
        log.clear()
        return out

    return SV, m, st, L, programs


@pytest.mark.parametrize("mtp", [False, True])
@pytest.mark.parametrize("paged", [False, True])
@pytest.mark.parametrize("max_ctx", [1024, 2048, 2304, 16384])  # 2304: no form above 2048 fits, whatever the segment
@pytest.mark.parametrize("seg", SEGS)
def test_the_open_warms_every_cache_write_of_a_served_prefill(monkeypatch, seg, max_ctx, paged, mtp):
    """Every pass a prefill can run (serve_passes: any start, any form; front rows too) writes the DSA caches with
    programs that the open ran. Failed for segments of 2048 rows or less, and for a 2304-row context with any segment:
    the first continuation across row 2048 (kv_write.tile_rows; n34_card_gate fronts --seg 2048, 2026-12-27)."""
    SV, m, st, L, programs = _open_warm(monkeypatch, seg, max_ctx, paged, mtp)
    warmed = programs()
    for a, F in sorted(SV.serve_passes(m, seg)):
        for front in (0, 5):
            for s in [st["layers"][1]] + ([st["mtp"]] if mtp else []):
                L.write(s, a, F, front)
            new = programs() - warmed
            assert not new, (seg, a, F, front, new)


def test_auto_segment_falls_back_to_a_segment_the_warm_covers(monkeypatch):
    """NC95_PREFILL_SEG=auto with too little free DRAM for its choices: 2048 rows, one of SEGS"""
    from models.demos.blackhole.nc95.tt import model as M

    monkeypatch.setattr(M, "PREFILL_SEG", None)
    monkeypatch.setattr(M.R, "dram_view", lambda mesh: {"free_gb": 0.1, "largest_free_gb": 0.1})
    m = object.__new__(M.NC95Device)
    m.mesh, m.max_ctx, m.lanes = None, 262144, 1
    assert m.prefill_seg() == M.PREFILL_SEG_MIN == 2048
    assert {M.PREFILL_SEG_MIN, M.PREFILL_SEG_FIXED, *M.PREFILL_SEG_CHOICES} <= set(SEGS)


def test_small_rows_warm_once_per_width_and_not_without_packed_rows(monkeypatch):
    SV, m, st, L, programs = _open_warm(monkeypatch, 2048, 16384, True, True)
    programs()
    assert SV.warm_small_rows(m, st, True) == [256] and programs() == {("tile_rows", 256, False)}
    flat = {k: v for k, v in st["layers"][1].items() if k in ("k", "v", "ik")}  # no such state since NC95_DSA_KVP went
    assert SV.warm_small_rows(m, {"layers": {1: flat}, "mtp": flat}, True) == [] and programs() == set()
