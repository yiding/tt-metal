# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of logit_mask in Rust (tt/fused/logit_mask/rust.py) and of the table of permitted tokens with all sets in
one tensor (tt/grammar.py). The kernels themselves: tools/n53_sim_mask.py, on the simulator or a card."""

import re
from types import SimpleNamespace

import numpy as np
import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.test_sample_rust_no_device import Tensor, library  # noqa: E402,F401
from models.demos.blackhole.nc95.tt import grammar as GR  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import logit_mask  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.logit_mask import rust as mask  # noqa: E402

VOCAB, TP = 262144, 2


def typed(shape, address, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
    t = Tensor(shape, address)
    t.dtype, t.layout = dtype, layout
    return t


# ------------------------------------------------------------------------------------------------ the table and logit_mask
@pytest.fixture
def cards(library, monkeypatch):  # noqa: F811
    """the tensors of a MaskTable: what the host writes to each, in order, with the programs between"""
    log, address = [], iter(range(16, 1 << 20, 16))

    def host(x, **kw):
        return SimpleNamespace(x=x.clone(), shape=tuple(x.shape))

    def to_device(h, mesh, memory_config=None):
        t = typed(h.shape, next(address), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
        t.x = h.x
        return t

    def copy(h, t):
        assert h.shape == t.shape
        t.x = h.x
        log.append(("write", t))

    monkeypatch.setattr(ttnn, "from_torch", host)
    monkeypatch.setattr(ttnn, "to_device", to_device)
    monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", copy)
    monkeypatch.setattr(ttnn, "ShardTensorToMesh", lambda mesh, dim: ("shard", dim))
    monkeypatch.setattr(ttnn, "ReplicateTensorToMesh", lambda mesh: "all")
    monkeypatch.setattr(ttnn, "generic_op", lambda io, d: log.append(("run", io, library.words(d))))
    library.log = log
    return library


def table(slots=16):
    from models.demos.blackhole.nc95.tests.test_sample_rust_no_device import MESH

    return GR.MaskTable(MESH, VOCAB, TP, slots=slots)


def a_set(*tokens):
    b = np.zeros(VOCAB, dtype=bool)
    b[list(tokens)] = True
    return np.packbits(b, bitorder="little").view(np.int32).copy()


def test_one_tensor_with_all_sets(cards):
    t = table()
    pages = VOCAB // TP // 32 // logit_mask.PAGE_WORDS
    assert t.pages == pages == 8 and t.sets.shape == (1, 1, 16 * pages, TP * 512) and t.new.shape == (1, 1, pages, TP * 512)
    # The program that stores a set was there before the first step; nobody has a set yet, and that isn't set 0
    assert [e[0] for e in cards.log] == ["write", "run"] and cards.built[0][0] == mask.STORE
    assert set(t.idx.x.flatten().tolist()) & {mask.NONE, -1} and t.now == [mask.NONE] * GR.INDEX_WORDS
    cards.log.clear()
    one, two = a_set(5), a_set(7, VOCAB - 1)
    t.set_rows([one, None, two, one])
    # Each new set: to the place where the host writes, then to its own; the index last
    assert [(e[0], e[1] if e[0] == "run" else [e[1]]) for e in cards.log] == [("write", [t.new]), ("run", [t.new, t.sets])] * 2 + [("write", [t.idx])]
    slots = [e[2][-1] for e in cards.log if e[0] == "run"]
    assert t.now[:5] == [slots[0], mask.NONE, slots[1], slots[0], mask.NONE] and len(set(slots)) == 2 and max(slots) < 16
    # On each card a set's words are contiguous: page g has the columns from 16384 * g on
    assert (t.new.x.view(pages, TP, 512).permute(1, 0, 2).reshape(-1).numpy().astype(np.int64) & 0xFFFFFFFF == two.astype(np.int64) & 0xFFFFFFFF).all()
    # The same sets again: nothing is written. Without sets: only the index
    cards.log.clear()
    t.set_rows([one, None, two, one])
    assert not cards.log
    t.set_rows([])
    assert [e[1] for e in cards.log] == [t.idx] and len(cards.built) == 1


def frozen(*tokens):
    a = a_set(*tokens)
    a.flags.writeable = False
    return a


def test_the_same_objects_as_last_time_are_not_looked_at(cards, monkeypatch):
    """set_rows by identity: only for the very rows of the last call, all of them read-only, and never after a failure"""
    seen, real = [], GR.as_words
    monkeypatch.setattr(GR, "as_words", lambda m, v: seen.append(1) or real(m, v))
    calls = lambda rows: (seen.clear(), t.set_rows(rows), len(seen))[-1]
    t = table(slots=4)
    a, b, c = frozen(1), frozen(2), frozen(3)
    assert calls([a, None, b]) == 2
    now, hits = list(t.now), t.cache.stats["hits"]
    cards.log.clear()
    assert calls([a, None, b]) == 0 and t.now == now and not cards.log and t.cache.stats["hits"] == hits + 2
    # anything else is looked at: another order, fewer rows, an equal copy, a row more
    for rows in ([b, None, a], [b, None], [frozen(2), None], [frozen(2), None, None], [a, None, b]):
        assert calls(rows) == sum(r is not None for r in rows)
        slot = {k: s for k, s in t.cache.of.items()}
        assert t.now[: len(rows)] == [mask.NONE if r is None else slot[r.tobytes()] for r in rows]
    # other steps in between took the slots away: the old objects get new ones
    before = t.cache.stats["evictions"]
    for i in range(10, 18, 4):
        t.set_rows([frozen(i + j) for j in range(4)])
    assert t.cache.stats["evictions"] > before and a.tobytes() not in t.cache.of
    assert calls([a, None, b]) == 2 and t.now[0] == t.cache.of[a.tobytes()]
    # a row somebody can write into is looked at each time
    w = a_set(9)
    t.set_rows([w])
    w[0] ^= 1
    assert calls([w]) == 1 and t.now[0] == t.cache.of[w.tobytes()]
    # a failed upload, or a failed write of the index: the next call does everything again
    t.set_rows([a, b])
    with monkeypatch.context() as m:
        m.setattr(ttnn, "generic_op", lambda *x: (_ for _ in ()).throw(RuntimeError("no")))
        with pytest.raises(RuntimeError):
            t.set_rows([a, frozen(77)])
    assert calls([a, b]) == 2
    with monkeypatch.context() as m:
        m.setattr(ttnn, "copy_host_to_device_tensor", lambda *x: (_ for _ in ()).throw(RuntimeError("no")))
        with pytest.raises(RuntimeError):
            t.set_rows([b, a])
    assert calls([b, a]) == 2 and calls([b, a]) == 0


def test_a_full_table_and_a_failed_upload(cards, monkeypatch):
    """every place of the tensor is used, a set in use is never written over, and none lies behind the tensor's end"""
    t = table(slots=4)
    for first in range(0, 40, 3):
        rows = [a_set(first + i) for i in range(4)]
        cards.log.clear()
        t.set_rows(rows)
        assert sorted(t.now[:4]) == [0, 1, 2, 3] and all(0 <= e[2][-1] < 4 for e in cards.log if e[0] == "run")
    now = list(t.now)
    monkeypatch.setattr(ttnn, "generic_op", lambda *a: (_ for _ in ()).throw(RuntimeError("no")))
    with pytest.raises(RuntimeError):
        t.set_rows([a_set(1000)])
    assert t.now == now and len(t.cache.free) == 1  # the index wasn't written, and the place has no known content


def test_the_mask(cards):
    t = table()
    cards.built.clear(), cards.log.clear()
    lg = typed((1, 1, 3, VOCAB // TP), 8)
    assert t.apply(lg) is lg and t.warmed == {3}
    ((source, constants, tensors, at, shared),) = cards.built
    assert source == mask.MASK and constants == dict(ROWS=3, CORES=64, TILES=64) and tensors == dict(logits=lg, index=t.idx, sets=t.sets) and shared is None
    assert [a["core"] for _, a in at] == list(range(64)) and cards.log[0][1] == [t.idx, t.sets, lg]
    t.apply(typed((1, 1, 3, VOCAB // TP), 9))
    t.apply(typed((1, 1, 12, VOCAB // TP), 9))
    assert [b[1]["ROWS"] for b in cards.built] == [3, 12]


def test_sources():
    """no unsafe code, and the numbers that the host and a kernel have to agree on"""
    text = {p: open(p).read() for p in (mask.MASK, mask.STORE)}
    assert all("#![forbid(unsafe_code)]" in t and "unsafe" not in t.replace("#![forbid(unsafe_code)]", "") for t in text.values())
    assert "const NONE: u32 = u32::MAX;" in text[mask.MASK] and mask.NONE == 0xFFFFFFFF
    assert int(re.search(r"const PAGE: u32 = (\d+);", text[mask.MASK])[1]) == logit_mask.PAGE_WORDS
    assert f"Line<U32, {GR.INDEX_WORDS}>" in text[mask.MASK] and f"Line<U32, {logit_mask.PAGE_WORDS}>" in text[mask.STORE]
    # A row without a set is known before its set is looked for
    t = text[mask.MASK]
    assert t.index("*set != NONE") < t.index("t.sets.numbers")
