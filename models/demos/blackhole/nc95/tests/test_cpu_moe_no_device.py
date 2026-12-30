# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 CPU expert kernel (``cpu/``, N37), no device: bfp4 tile packing vs nc95's quantizer, kernel vs the torch fp32
reference with the device's rounding points and vs the dev_bf4 oracle, every R, R = 0, duplicate ids, miss masks,
thread counts / caller-idle / unit widths / row blocking (bitwise), determinism, API contracts, close races.

Port of ``qwen38_flash_next/tests/test_cpu_moe_no_device.py`` (adapted: nc95 math and layout; the ring tile map,
pair layout and packed readback tests have no nc95 counterpart). The real-layer tests read the nc95 checkpoint and the
device weight cache (``config.cache_dir(2)``) and skip when either is missing.
"""

import os
import threading
import time

import pytest
import numpy as np
import torch

from models.demos.blackhole.nc95.cpu import reference as ref
from models.demos.blackhole.nc95.cpu.moe import (
    LAT,
    CacheFormatError,
    Nc95CpuMoE,
    default_threads,
    default_units,
    expert_bytes,
    expert_shards,
    layer_files,
)
from models.demos.blackhole.nc95.reference import numerics as nx

NE = 8  # distinct synthetic experts (global expert e uses buffer e % NE)


class _Synthetic:
    def __init__(self, seed=0, n=NE, absent=(), bits=4):
        self.bits = bits
        g = torch.Generator().manual_seed(seed)
        self.bufs, self.vals = [], []
        for i in range(n):
            # magnitudes like nc95's (latent ~N(0, 1) bf16, h ~ +-10: the clamp's tanh bends, relu^2 up to ~150)
            a = torch.randn(768, 4096, generator=g) * (0.02 + 0.03 * i / n)
            b = torch.randn(4096, 768, generator=g) * 0.02
            a[:, :32] *= 8.0  # a few large h columns (tanh saturation)
            pa, pb = ref.pack_tiles(a, bits), ref.pack_tiles(b, bits)
            self.bufs += [pa, pb]
            self.vals.append((ref.unpack_tiles(pa, 768, 4096, bits), ref.unpack_tiles(pb, 4096, 768, bits)))
        self.absent = set(absent)
        self.w1 = [None if e in self.absent else self.bufs[2 * (e % n)].data_ptr() for e in range(512)]
        self.w2 = [None if e in self.absent else self.bufs[2 * (e % n) + 1].data_ptr() for e in range(512)]
        self.n = n

    def expert(self, e):
        return self.vals[e % self.n]

    def engine(self, threads=8, **kw):
        return Nc95CpuMoE.from_pointers([(self.w1, self.w2)], threads=threads, bits=self.bits, **kw)


@pytest.fixture(scope="module", params=[4, 8], ids=["bf4", "bf8"])
def syn(request):
    return _Synthetic(bits=request.param)


@pytest.fixture(scope="module")
def eng(syn):
    e = syn.engine(threads=8)
    yield e
    e.close()


def _routing(g, rows, pool=512, shared=0):
    first = torch.randperm(pool, generator=g)[:10]
    out = [first]
    for _ in range(rows - 1):
        keep = first[:shared]
        rest = torch.randperm(pool, generator=g)
        rest = rest[~torch.isin(rest, keep)][: 10 - shared]
        out.append(torch.cat([keep, rest]))
    w = torch.rand(rows, 10, generator=g) * 0.6 + 0.02
    return torch.stack(out).to(torch.int32), w


def _lat(g, rows, dtype=torch.bfloat16):
    return torch.randn(rows, 768, generator=g).to(dtype)


def _err(out, r):
    d = (out.double() - r.double()).abs()
    return float(d.max()), float(d.max() / r.double().abs().max().clamp_min(1e-30))


def _close(out, r, rel=2e-3, med=1e-5):
    """Kernel vs a reference with the same rounding points: the bf16 roundings of h / a may flip on a different fp32
    sum order (one bf16 ulp of one hidden unit), so a small max error, and a tiny median error."""
    mx, rl = _err(out, r)
    d = (out.double() - r.double()).abs()
    assert rl <= rel, (mx, rl)
    assert float(d.median()) <= med * float(r.double().abs().max()), float(d.median())


# ---------------------------------------------------------------------------------------------- packing
@pytest.mark.parametrize("bits", [4, 8])
def test_pack_unpack_is_bfp_round(bits):
    g = torch.Generator().manual_seed(1)
    w = torch.randn(64, 96, generator=g) * torch.exp2(torch.randint(-20, 4, (64, 1), generator=g).float())
    w[3] = 0.0
    w[5, 17] = -1e-30
    p = ref.pack_tiles(w, bits)
    assert p.numel() == 2 * 3 * {4: 576, 8: 1088}[bits]
    assert torch.equal(ref.unpack_tiles(p, 64, 96, bits), nx.bfp_round(w, bits - 1))


# ---------------------------------------------------------------------------------------------- accuracy
@pytest.mark.parametrize("rows", [1, 2, 3, 6, 12, 32, 128])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_kernel_matches_reference(syn, eng, rows, dtype):
    g = torch.Generator().manual_seed(rows)
    lat = _lat(g, rows, dtype)
    idx, w = _routing(g, rows, shared=min(5, rows - 1) if rows > 1 else 0)
    out = eng.routed(0, lat, idx, w)
    _close(out, ref.routed_reference(lat, idx, w, None, syn.expert))
    _close(out, ref.routed_float64(lat, idx, w, None, syn.expert).float())


def test_every_row_count_1_to_128(syn, eng):
    g = torch.Generator().manual_seed(7)
    for rows in range(1, 129):
        lat = _lat(g, rows)
        idx, w = _routing(g, rows, pool=48)
        _close(eng.routed(0, lat, idx, w), ref.routed_reference(lat, idx, w, None, syn.expert))


def test_zero_rows(eng):
    out = eng.routed(0, torch.zeros(0, 768, dtype=torch.bfloat16), torch.zeros(0, 10, dtype=torch.int32), torch.zeros(0, 10))
    assert out.shape == (0, LAT)


def test_duplicate_expert_in_a_row_is_summed(syn, eng):
    g = torch.Generator().manual_seed(3)
    lat = _lat(g, 3)
    idx, w = _routing(g, 3)
    idx[0, 3] = idx[0, 1]
    idx[1, :] = 17
    idx[2, 5:] = idx[2, :5]
    out = eng.routed(0, lat, idx, w)
    _close(out, ref.routed_reference(lat, idx, w, None, syn.expert))
    _close(out, ref.routed_float64(lat, idx, w, None, syn.expert).float())


# ---------------------------------------------------------------------------------------------- miss masks
def test_every_miss_mask_pattern_r1(eng):
    """All 1024 masks at R = 1: bitwise the full call with the other slots' weights zeroed (a pair's expert output does
    not depend on what else the call computes)."""
    g = torch.Generator().manual_seed(4)
    lat = _lat(g, 1)
    idx, w = _routing(g, 1)
    bits = (torch.arange(1024).unsqueeze(1) >> torch.arange(10)) & 1
    for m in bits:
        m = m.view(1, 10).to(torch.uint8)
        a = eng.routed(0, lat, idx, w, miss=m)
        b = eng.routed(0, lat, idx, w * m)
        assert torch.equal(a, b), m
        if int(m.sum()) == 0:
            assert torch.equal(a, torch.zeros(1, LAT))


@pytest.mark.parametrize("rows", [3, 6, 12])
def test_random_miss_masks(syn, eng, rows):
    g = torch.Generator().manual_seed(rows + 100)
    lat = _lat(g, rows)
    idx, w = _routing(g, rows, pool=64)
    for t in range(60):
        m = (torch.rand(rows, 10, generator=g) < [0.1, 0.5, 0.9][t % 3]).to(torch.uint8)
        a = eng.routed(0, lat, idx, w, miss=m)
        assert torch.equal(a, eng.routed(0, lat, idx, w * m))
    _close(a, ref.routed_reference(lat, idx, w, m, syn.expert))


def test_miss_mask_by_expert_and_layer_mask_agree(eng):
    """A per-call mask of an expert set (the cut's misses) == the q38fn layer mask of its complement (bitwise)."""
    g = torch.Generator().manual_seed(5)
    lat = _lat(g, 6)
    idx, w = _routing(g, 6, pool=40)
    missed = set(torch.unique(idx)[::3].tolist())
    m = torch.tensor([[int(e) in missed for e in row] for row in idx.tolist()], dtype=torch.uint8)
    a = eng.routed(0, lat, idx, w, miss=m)
    eng.set_layer_mask(0, [e for e in range(512) if e not in missed])
    try:
        b = eng.routed(0, lat, idx, w)
    finally:
        eng.set_layer_mask(0, None)
    assert torch.equal(a, b)


def test_absent_expert_fails_unless_masked():
    s = _Synthetic(seed=9, n=2, absent={7})
    with s.engine(threads=2) as e:
        lat = torch.randn(1, 768).to(torch.bfloat16)
        idx = torch.arange(10, dtype=torch.int32).view(1, 10)
        w = torch.full((1, 10), 0.1)
        with pytest.raises(ValueError, match="no weights"):
            e.routed(0, lat, idx, w)
        m = torch.ones(1, 10, dtype=torch.uint8)
        m[0, 7] = 0
        e.routed(0, lat, idx, w, miss=m)  # the device holds expert 7: fine


# ---------------------------------------------------------------------------------------------- schedule invariance
def _cases(g, rows_list, pool=512):
    out = []
    for rows in rows_list:
        lat = _lat(g, rows)
        idx, w = _routing(g, rows, pool=pool, shared=3 if rows > 1 else 0)
        m = (torch.rand(rows, 10, generator=g) < 0.6).to(torch.uint8)
        out.append((lat, idx, w, m))
    return out


def _run(e, cases):
    return [e.routed(0, lat, idx, w, miss=m).clone() for lat, idx, w, m in cases] + [
        e.routed(0, lat, idx, w).clone() for lat, idx, w, _ in cases
    ]


def test_bitwise_across_threads_idle_caller_widths_blocking(syn):
    g = torch.Generator().manual_seed(6)
    cases = _cases(g, [1, 2, 3, 5, 6, 11, 12, 13, 40])
    base_units = default_units()
    with syn.engine(threads=1) as e:
        base = _run(e, cases)
    try:
        for threads in (2, 5, 12, 24):
            with syn.engine(threads=threads) as e:
                for idle in (0, 10, 128):
                    e.set_caller_idle_rows(idle)
                    assert all(torch.equal(a, b) for a, b in zip(base, _run(e, cases))), (threads, idle)
                e.set_caller_idle_rows(10)
        with syn.engine(threads=7) as e:
            for fw1, fw2, cw1, cw2 in ((1, 1, 1, 1), (8, 6, 8, 6), (2, 3, 4, 2), (4, 2, 1, 3)):
                for fmax in (0, 3, 512):
                    e.set_units(fmax, fw1, fw2, cw1, cw2)
                    assert all(torch.equal(a, b) for a, b in zip(base, _run(e, cases))), (fmax, fw1, fw2, cw1, cw2)
            e.set_units(*base_units)
            for rb in (1, 2, 3, 5, 12):
                e.set_row_block(rb)
                assert all(torch.equal(a, b) for a, b in zip(base, _run(e, cases))), rb
            e.set_row_block(12)
            for sp in ((1, 1), (2, 2), (1, 3), (2, 6)):
                for cfg in ((0, 1, 1, 8, 6), (0, 1, 1, 2, 2), (512, 2, 3, 1, 1)):
                    e.set_units(*cfg)
                    e.set_spans(*sp)
                    assert all(torch.equal(a, b) for a, b in zip(base, _run(e, cases))), (sp, cfg)
            e.set_spans(1, 1)
            e.set_units(*base_units)
            for pf in (0, 1, 4):
                e.set_prefetch(pf)
                assert all(torch.equal(a, b) for a, b in zip(base, _run(e, cases))), pf
            e.set_prefetch(2)
    finally:  # the knobs are process-wide: back to the defaults
        with syn.engine(threads=1) as e:
            e.set_units(*base_units)
            e.set_row_block(12)
            e.set_prefetch(2)
            e.set_caller_idle_rows(10)
            e.set_spans(1, 1)


def test_unit_major_layout_is_bitwise_the_device_order(syn):
    """layout 1 (cpu_cache.py's unit-major copy of the same tiles) computes the same bits as the device TILE order."""
    um = [(ref.to_unit_major(syn.bufs[2 * i], "w1", syn.bits), ref.to_unit_major(syn.bufs[2 * i + 1], "w2", syn.bits)) for i in range(syn.n)]
    w1 = [um[e % syn.n][0].data_ptr() for e in range(512)]
    w2 = [um[e % syn.n][1].data_ptr() for e in range(512)]
    g = torch.Generator().manual_seed(13)
    cases = _cases(g, [1, 3, 6, 12, 13, 40])
    with syn.engine(threads=6) as a, Nc95CpuMoE.from_pointers([(w1, w2)], threads=6, bits=syn.bits) as b:
        b.set_layer_layout(0, 1)
        assert all(torch.equal(x, y) for x, y in zip(_run(a, cases), _run(b, cases)))
        for cfg in ((0, 1, 1, 8, 6), (512, 2, 3, 1, 1)):
            b.set_units(*cfg)
            assert all(torch.equal(x, y) for x, y in zip(_run(a, cases), _run(b, cases)))
        b.set_units(*default_units())


def _banked_pointers(syn):
    """syn's NE experts as one compact N16 banked image per matrix (tt/banked_host; bank stride = NE expert runs)."""
    from models.demos.blackhole.nc95.tt import banked_host as BH

    out, keep = {}, []
    for k, kind in enumerate(("w1", "w2")):
        lay = BH.matrix_layout(kind, syn.n, syn.bits)
        tiles = np.concatenate([syn.bufs[2 * i + k].numpy().view(np.uint8).reshape(-1) for i in range(syn.n)])
        img = torch.from_numpy(BH.banked_image(tiles, lay).reshape(-1).copy())
        keep.append(img)
        run = lay.U // BH.BANKS * lay.unit_bytes
        out[kind] = [img.data_ptr() + (e % syn.n) * run for e in range(512)]
        out[kind + "_bank"] = lay.bank_bytes
    assert out["w1_bank"] == out["w2_bank"]
    return out, keep


def test_banked_layout_is_bitwise_the_device_order(syn):
    """N38 S4: layout 2 (the N16 banked host images, the expert cache's upload source) computes the device order's bits,
    for every unit width and span."""
    p, keep = _banked_pointers(syn)
    g = torch.Generator().manual_seed(21)
    cases = _cases(g, [1, 2, 3, 6, 9, 12, 13, 40])
    with syn.engine(threads=6) as a, Nc95CpuMoE.from_pointers([(p["w1"], p["w2"])], threads=6, bits=syn.bits) as b:
        b.set_layer_layout(0, 2, p["w1_bank"])
        assert all(torch.equal(x, y) for x, y in zip(_run(a, cases), _run(b, cases)))
        try:
            for cfg in ((0, 1, 1, 8, 6), (512, 2, 3, 1, 1), (512, 8, 6, 8, 6)):
                b.set_units(*cfg)
                for spans in ((1, 1), (2, 6), (2, 3)):
                    b.set_spans(*spans)
                    assert all(torch.equal(x, y) for x, y in zip(_run(a, cases), _run(b, cases))), (cfg, spans)
        finally:
            b.set_units(*default_units())
            b.set_spans(1, 1)
    del keep


def test_banked_layout_rejects_bad_bank_stride(syn):
    with Nc95CpuMoE.from_pointers([(syn.w1, syn.w2)], threads=2, bits=syn.bits) as b:
        # a run of the other format too
        for bad in (0, 1000, expert_bytes(syn.bits) // 8 + 576, expert_bytes(12 - syn.bits) // 8):
            with pytest.raises(RuntimeError, match="bank_bytes"):
                b.set_layer_layout(0, 2, bad)
        with pytest.raises(RuntimeError):
            b.set_layer_layout(0, 3, expert_bytes(syn.bits) // 8)


def test_rows_are_independent_of_the_call(syn, eng):
    """A row's result does not depend on the other rows of its call (so callers may split or merge rows)."""
    g = torch.Generator().manual_seed(8)
    lat = _lat(g, 12)
    idx, w = _routing(g, 12, pool=64)
    full = eng.routed(0, lat, idx, w)
    for r in (0, 5, 11):
        assert torch.equal(full[r : r + 1], eng.routed(0, lat[r : r + 1], idx[r : r + 1], w[r : r + 1]))
    assert torch.equal(full[3:9], eng.routed(0, lat[3:9], idx[3:9], w[3:9]))


def test_deterministic_across_runs(syn, eng):
    g = torch.Generator().manual_seed(10)
    cases = _cases(g, [1, 3, 6, 12])
    first = _run(eng, cases)
    for _ in range(20):
        assert all(torch.equal(a, b) for a, b in zip(first, _run(eng, cases)))


@pytest.mark.parametrize("threads", [1, 5])
@pytest.mark.parametrize("rows", [1, 3, 10, 11])
def test_during_runs_while_the_workers_compute(syn, rows, threads):
    g = torch.Generator().manual_seed(rows)
    lat = _lat(g, rows)
    idx, w = _routing(g, rows)
    calls = []
    with syn.engine(threads=threads) as e:
        base = e.routed(0, lat, idx, w).clone()
        out = e.routed(0, lat, idx, w, during=lambda: calls.append(1))
        assert torch.equal(out, base)
    # the callback runs only for idle-caller calls (<= 10 rows, > 1 thread)
    assert len(calls) == (1 if rows <= 10 and threads > 1 else 0)


def test_late_worker_does_not_read_the_next_calls_width(syn, monkeypatch):
    """A worker held up after a call's last count must not go on with the next call's unit width (one distinct missed
    expert: 1 column group per unit, more: 2). Before the fix it computed a group too many: wrong sums, a moved buffer
    pointer ("free(): invalid next size", suite of 2026-12-29). The hold is compiled into this test's library only."""
    from models.demos.blackhole.nc95.cpu import build, moe

    g = torch.Generator().manual_seed(31)
    cases = []
    for pairs in (1, 4, 1, 2, 1, 7, 1, 3):
        lat = _lat(g, 3)
        idx, w = _routing(g, 3)
        m = torch.zeros(30, dtype=torch.uint8)
        m[torch.randperm(30, generator=g)[:pairs]] = 1
        cases.append((lat, idx, w, m.view(3, 10)))
    want = []
    for lat, idx, w, m in cases:  # one thread, an engine per call: no late worker, no call before
        with syn.engine(threads=1) as e:
            want.append(e.routed(0, lat, idx, w, miss=m).clone())
    lib = build.library_path(("-DNC95_MOE_TEST_HOLD_US=300",))
    assert lib != build.library_path()
    monkeypatch.setattr(moe, "library_path", lambda: lib)
    monkeypatch.setattr(moe, "_LIB", None)
    with syn.engine(threads=8) as e:
        for k in range(200):
            lat, idx, w, m = cases[k % len(cases)]
            assert torch.equal(e.routed(0, lat, idx, w, miss=m), want[k % len(cases)]), k


def test_a_call_ends_when_every_worker_is_late():
    """One worker (threads = 2, idle caller), held up after a call's last count, goes on with the next call's phase-2
    units: it has to run phase 1 itself, nobody else does. Before, the call never ended. In a process of its own: a call
    that hangs can't be interrupted. The hold is compiled into this test's library only."""
    import subprocess
    import sys

    code = """
import torch
from models.demos.blackhole.nc95.cpu import build, moe, reference as ref
lib = build.library_path(("-DNC95_MOE_TEST_HOLD_US=300",))
moe.library_path = lambda: lib
g = torch.Generator().manual_seed(32)
a, b = (ref.pack_tiles(torch.randn(*s, generator=g) * 0.02) for s in ((768, 4096), (4096, 768)))
lat, w = torch.randn(1, 768, generator=g), torch.rand(1, 10, generator=g)
idx = torch.randperm(512, generator=g)[:10].view(1, 10)
with moe.Nc95CpuMoE.from_pointers([([a.data_ptr()] * 512, [b.data_ptr()] * 512)], threads=2) as e:
    first = e.routed(0, lat, idx, w).clone()
    print("started", flush=True)
    assert all(torch.equal(e.routed(0, lat, idx, w), first) for _ in range(200))
print("ended", flush=True)
"""
    from models.demos.blackhole.nc95.cpu import build

    build.library_path(("-DNC95_MOE_TEST_HOLD_US=300",))  # compiled outside the time limit
    r = subprocess.run([sys.executable, "-c", code], env=dict(os.environ), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "ended" in r.stdout, r.stdout + r.stderr


# ---------------------------------------------------------------------------------------------- API / lifecycle
def test_api_contracts(eng):
    lat = torch.zeros(2, 768, dtype=torch.bfloat16)
    idx = torch.zeros(2, 10, dtype=torch.int32)
    w = torch.zeros(2, 10)
    with pytest.raises(KeyError):
        eng.routed(1, lat, idx, w)
    with pytest.raises(TypeError):
        eng.routed(0, lat.half(), idx, w)
    with pytest.raises(ValueError):
        eng.routed(0, lat[:, :700], idx, w)
    bad = idx.clone()
    bad[1, 4] = 512
    with pytest.raises(ValueError, match="outside"):
        eng.routed(0, lat, bad, w)
    bad[1, 4] = -1
    with pytest.raises(ValueError, match="outside"):
        eng.routed(0, lat, bad, w)
    with pytest.raises(ValueError):
        eng.routed(0, lat, idx, w, out=torch.empty(2, 768, dtype=torch.bfloat16))
    out = eng.routed(0, lat, idx, w)  # all-zero latent and weights
    assert torch.equal(out, torch.zeros(2, 768))
    big = torch.randn(300, 768).to(torch.bfloat16)  # > 128 rows: split into kernel calls
    bi = torch.randint(0, 512, (300, 10), dtype=torch.int64)
    bw = torch.rand(300, 10)
    o = eng.routed(0, big, bi, bw)
    assert torch.equal(o[:128], eng.routed(0, big[:128], bi[:128], bw[:128]))
    assert torch.equal(o[128:256], eng.routed(0, big[128:256], bi[128:256], bw[128:256]))


def test_default_threads_follows_affinity():
    cpus = os.sched_getaffinity(0)
    assert 1 <= default_threads() <= max(1, len(cpus) - 2) or default_threads() == 1


def test_close_while_another_thread_calls(syn):
    e = syn.engine(threads=4)
    g = torch.Generator().manual_seed(11)
    lat = _lat(g, 3)
    idx, w = _routing(g, 3)
    stop = threading.Event()
    errors = []

    def caller():
        while not stop.is_set():
            try:
                e.routed(0, lat, idx, w)
            except RuntimeError as ex:
                assert "closed" in str(ex)
                return
            except Exception as ex:  # pragma: no cover
                errors.append(ex)
                return

    t = threading.Thread(target=caller)
    t.start()
    time.sleep(0.05)
    e.close()
    stop.set()
    t.join(5)
    assert not t.is_alive() and not errors
    with pytest.raises(RuntimeError, match="closed"):
        e.routed(0, lat, idx, w)


def test_close_races_late_workers_stress(syn):
    g = torch.Generator().manual_seed(12)
    lat = _lat(g, 1)
    idx, w = _routing(g, 1)
    for i in range(30):
        e = syn.engine(threads=6, spin_us=0.0 if i % 2 else 50.0)
        e.routed(0, lat, idx, w)
        e.close()


# ---------------------------------------------------------------------------------------------- real layers
def _real():
    try:
        from models.demos.blackhole.nc95 import config as C
        from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint

        # The drafter's experts are bf4 in both
        caches = {b: C.expert_cache_dir(2, f"bf{b}") for b in (4, 8)}
        have = {b: c for b, c in caches.items() if os.path.exists(layer_files(c, "L5")[0])}
        if not have or not os.path.isdir(C.CHECKPOINT_DIR):
            return None
        return have, Checkpoint(C.CHECKPOINT_DIR)
    except Exception:
        return None


REAL = _real()
needs_real = pytest.mark.skipif(REAL is None, reason="nc95 checkpoint or TP2 weight cache missing")
REAL_LAYERS = (("L5", "layers.5."), ("L66", "layers.66."), ("mtp", "mtp_layers.0."))
BOTH = pytest.mark.parametrize("bits", [4, 8], ids=["bf4", "bf8"])


def real(bits):
    caches, ck = REAL
    if bits not in caches:
        pytest.skip(f"no bf{bits} experts (tools/n3_convert.py --experts bf{bits})")
    return caches[bits], ck


@needs_real
@pytest.mark.parametrize("layer,prefix,bits", [(*l, 4) for l in REAL_LAYERS] + [(*l, 8) for l in REAL_LAYERS[:2]])
def test_device_cache_bytes_are_the_nc95_quantizer(layer, prefix, bits):
    """The CPU reads the device cache's tiles; sampled experts (both cards) decode bitwise to nc95's bfp4 / bfp8 conversion of
    the checkpoint (tt/weights.py -> numerics.bfp_round along N), and re-pack to the same bytes."""
    import numpy as np

    cache, ck = real(bits)
    size = expert_bytes(bits)
    f1, f2 = layer_files(cache, layer)
    o1, o2 = expert_shards(f1, "w1", bits), expert_shards(f2, "w2", bits)
    with pytest.raises(CacheFormatError):  # never read as the other format
        expert_shards(f1, "w1", 12 - bits)
    m1, m2 = np.memmap(f1, np.uint8, mode="r"), np.memmap(f2, np.uint8, mode="r")
    g = torch.Generator().manual_seed(hash(layer) % 1000)
    for e in [0, 255, 256, 511] + torch.randint(0, 512, (4,), generator=g).tolist():
        W1t, W2t = ref.device_expert(ck, prefix + "experts.", e, bits)
        c, local = divmod(e, 256)
        b1 = torch.from_numpy(np.array(m1[o1[c] + local * size : o1[c] + (local + 1) * size]))
        b2 = torch.from_numpy(np.array(m2[o2[c] + local * size : o2[c] + (local + 1) * size]))
        assert torch.equal(ref.unpack_tiles(b1, 768, 4096, bits), W1t), e
        assert torch.equal(ref.unpack_tiles(b2, 4096, 768, bits), W2t), e
        assert torch.equal(ref.pack_tiles(W1t, bits), b1) and torch.equal(ref.pack_tiles(W2t, bits), b2), e


def real_inputs(ck, prefix, rows, seed):
    """Router-chosen top-10 ids / weights (nc95 reference ``NC95.route``) and the bf16 latent (``down`` GEMM, bf16) of
    random RMS-1 MoE inputs: realistic ids, weights and latent scale."""
    from models.demos.blackhole.nc95.reference.model import NC95

    g = torch.Generator().manual_seed(seed)
    xs = torch.randn(rows, 3072, generator=g)
    M = {"gate": ck.f32(prefix + "gate.weight"), "bias": ck.f32(prefix + "router_biases")}
    ids, wts = NC95.route(None, M, xs)
    lat = (xs @ ck.f32(prefix + "routed_expert_down_proj.weight").t()).to(torch.bfloat16)
    return lat, ids.to(torch.int32), wts.float()


@needs_real
def test_real_cpu_cache_is_bitwise_the_device_cache():
    """The unit-major CPU cache (cpu_cache.py), where built, computes the device cache's bits."""
    from models.demos.blackhole.nc95.cpu.cpu_cache import cpu_layer_files, default_dir

    cache, ck = real(4)
    cdir = default_dir(cache)
    layers = [l for l in ("L5", "L30", "L57") if cpu_layer_files(cdir, l)[0].exists()]
    if not layers:
        pytest.skip("no CPU cache layers built (python -m models.demos.blackhole.nc95.cpu.cpu_cache)")
    g = torch.Generator().manual_seed(14)
    with Nc95CpuMoE(cache, layers, threads=8, populate=False) as a, \
            Nc95CpuMoE(cdir, layers, threads=8, populate=False, unit_major=True) as b:
        for layer in layers:
            for rows in (1, 3, 12):
                lat = _lat(g, rows)
                idx, w = _routing(g, rows)
                assert torch.equal(a.routed(layer, lat, idx, w), b.routed(layer, lat, idx, w)), (layer, rows)


@needs_real
@BOTH
def test_real_banked_images_are_bitwise_the_device_cache(bits):
    """N38 S4: the banked host images (tt/banked_host, the expert cache's), where built, compute the device cache's bits
    through ``Nc95CpuMoE(banked=True)`` (both cards' images, global ids)."""
    from models.demos.blackhole.nc95.tt import banked_host as BH

    cache, ck = real(bits)
    root = BH.default_dir(cache)
    layers = [l for l in ("L25", "L18", "L64") if BH.image_path(root, f"{l}.moe.w2", 1).exists()][:2]
    if not layers:
        pytest.skip("no banked host images built (python -m models.demos.blackhole.nc95.tt.banked_host)")
    g = torch.Generator().manual_seed(22)
    with Nc95CpuMoE(cache, layers, threads=8, populate=False, bits=bits) as a, \
            Nc95CpuMoE(root, layers, threads=8, populate=False, banked=True, bits=bits) as b:
        for layer in layers:
            for rows in (1, 3, 12):
                lat = _lat(g, rows)
                idx, w = _routing(g, rows)
                assert torch.equal(a.routed(layer, lat, idx, w), b.routed(layer, lat, idx, w)), (layer, rows)


@needs_real
@pytest.mark.parametrize("layer,prefix", REAL_LAYERS[:2])
@pytest.mark.parametrize("rows", [1, 3, 6, 12])
@BOTH
def test_real_layer_matches_reference_and_dev_oracle(bits, layer, prefix, rows):
    cache, ck = real(bits)
    lat, idx, w = real_inputs(ck, prefix, rows, rows)
    cache_exp = {}

    def expert(e):
        if e not in cache_exp:
            cache_exp[e] = ref.device_expert(ck, prefix + "experts.", e, bits)
        return cache_exp[e]

    with Nc95CpuMoE(cache, [layer], threads=8, populate=False, bits=bits) as cpu:
        out = cpu.routed(layer, lat, idx, w)
        m = (torch.rand(rows, 10, generator=torch.Generator().manual_seed(rows)) < 0.5).to(torch.uint8)
        outm = cpu.routed(layer, lat, idx, w, miss=m)
    _close(out, ref.routed_reference(lat, idx, w, None, expert))
    _close(outm, ref.routed_reference(lat, idx, w, m, expert))
    oracle = ref.routed_dev_oracle(ck, prefix + "experts.", lat, idx, w, bits=bits)
    _close(out, oracle, rel=4e-3, med=2e-5)
    _close(outm, ref.routed_dev_oracle(ck, prefix + "experts.", lat, idx, w, m, bits), rel=4e-3, med=2e-5)


def test_no_ttnn_import():
    """The CPU kernel path (wrapper, references, a call) never imports ttnn (no device access); checked in a fresh
    interpreter, since other suites in the same pytest run may import it."""
    import subprocess
    import sys

    code = (
        "import sys, torch\n"
        "from models.demos.blackhole.nc95.cpu import moe, reference\n"
        "p = reference.pack_tiles(torch.ones(768, 4096) * 0.01); q = reference.pack_tiles(torch.ones(4096, 768) * 0.01)\n"
        "e = moe.Nc95CpuMoE.from_pointers([([p.data_ptr()] * 512, [q.data_ptr()] * 512)], threads=2)\n"
        "e.routed(0, torch.ones(1, 768), torch.arange(10).view(1, 10), torch.ones(1, 10)); e.close()\n"
        "assert 'ttnn' not in sys.modules, 'ttnn imported'\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, env=dict(os.environ))
