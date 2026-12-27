# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of head_unshard and logit_mask in Rust (tt/fused/head_unshard/rust.py, tt/fused/logit_mask/rust.py) and of the table
of permitted tokens with all sets in one tensor (tt/grammar.py). The kernels themselves: tools/unshard_rust_check.py and
tools/n53_sim_mask.py with NC95_SAMPLER_RUST=mask, on the simulator or a card."""

import re
from types import SimpleNamespace

import numpy as np
import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.test_sample_rust_no_device import Library, Tensor, library  # noqa: E402,F401
from models.demos.blackhole.nc95.tt import grammar as GR  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import head_unshard, logit_mask, sampler_rust  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.head_unshard import rust as unshard  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.logit_mask import rust as mask  # noqa: E402

VOCAB, TP = 262144, 2


def typed(shape, address, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT):
    t = Tensor(shape, address)
    t.dtype, t.layout = dtype, layout
    return t


# ------------------------------------------------------------------------------------------------ head_unshard
def test_unshard(library, monkeypatch):  # noqa: F811
    monkeypatch.setenv(sampler_rust.SWITCH, "unshard")
    cores = [SimpleNamespace(x=i % 11, y=i // 11) for i in range(47)]
    monkeypatch.setattr(head_unshard, "shard_layout", lambda y: (cores, 22, 1024))
    ys, lg = [typed((1, 1, 3, 32768), 8 * i) for i in range(4)], typed((1, 1, 3, 131072), 100)
    assert head_unshard.run(ys, [0, 1024, 2048, 3072], lg) is lg
    ((source, constants, tensors, at, shared),) = library.built
    assert source == unshard.KERNEL and constants == dict(ROWS=3, CHUNKS=4) and tensors == dict(ys=ys, logits=lg)
    # Each core has its own shard, in the order of the shards; the last one is the one that isn't full
    assert at == [((c.x, c.y), dict(shard=i)) for i, c in enumerate(cores)] and shared == dict(start=[0, 1024, 2048, 3072])
    assert library.ran[0] == ([*ys, lg], [[0, 8, 16, 24, 100, 0, 1024, 2048, 3072]] * 3)
    # Other tensors and other places: the same program. Another number of rows or chunks: another
    head_unshard.run([typed((1, 1, 3, 32768), 200 + 8 * i) for i in range(4)], [4, 5, 6, 7], lg)
    assert len(library.built) == 1 and library.ran[1][1][0] == [200, 208, 216, 224, 100, 4, 5, 6, 7]
    head_unshard.run(ys[:1], [0], lg)
    head_unshard.run(ys, [0, 1024, 2048, 3072], typed((1, 1, 12, 131072), 100))
    assert [b[1] for b in library.built[1:]] == [dict(ROWS=3, CHUNKS=1), dict(ROWS=12, CHUNKS=4)]
    assert sampler_rust.RAN["unshard"] == {"rust": 4, "cpp": 0, "cpp_because": {}}


def test_a_core_without_columns_gets_no_kernel(library, monkeypatch):  # noqa: F811
    monkeypatch.setenv(sampler_rust.SWITCH, "unshard")
    monkeypatch.setattr(head_unshard, "shard_layout", lambda y: ([SimpleNamespace(x=i, y=0) for i in range(8)], 22, 100))
    head_unshard.run([typed((1, 1, 1, 3200), 0)], [0], typed((1, 1, 1, 3200), 8))
    assert [a["shard"] for _, a in library.built[0][3]] == [0, 1, 2, 3, 4]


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
    monkeypatch.setattr(ttnn, "generic_op", lambda io, d: log.append(("run", io, [list(k.common_runtime_args) for k in d.kernels][0])))
    library.log = log
    return library


def table(slots=16):
    from models.demos.blackhole.nc95.tests.test_sample_rust_no_device import MESH

    return GR.MaskTable(MESH, VOCAB, TP, slots=slots)


def a_set(*tokens):
    b = np.zeros(VOCAB, dtype=bool)
    b[list(tokens)] = True
    return np.packbits(b, bitorder="little").view(np.int32).copy()


def test_one_tensor_with_all_sets(cards, monkeypatch):
    monkeypatch.setenv(sampler_rust.SWITCH, "mask")
    t = table()
    pages = VOCAB // TP // 32 // logit_mask.PAGE_WORDS
    assert t.numbered and t.pages == pages == 8 and [x.shape for x in t.slot] == [(1, 1, 16 * pages, TP * 512)] and t.new.shape == (1, 1, pages, TP * 512)
    # The program that stores a set was there before the first step; nobody has a set yet, and that isn't set 0
    assert [e[0] for e in cards.log] == ["write", "run"] and cards.built[0][0] == mask.STORE
    assert set(t.idx.x.flatten().tolist()) & {mask.NONE, -1} and t.now == [mask.NONE] * GR.INDEX_WORDS
    cards.log.clear()
    one, two = a_set(5), a_set(7, VOCAB - 1)
    t.set_rows([one, None, two, one])
    # Each new set: to the place where the host writes, then to its own; the index last
    assert [(e[0], e[1] if e[0] == "run" else [e[1]]) for e in cards.log] == [("write", [t.new]), ("run", [t.new, t.slot[0]])] * 2 + [("write", [t.idx])]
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


def test_a_full_table_and_a_failed_upload(cards, monkeypatch):
    """every place of the tensor is used, a set in use is never written over, and none lies behind the tensor's end"""
    monkeypatch.setenv(sampler_rust.SWITCH, "mask")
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


def test_the_mask(cards, monkeypatch):
    monkeypatch.setenv(sampler_rust.SWITCH, "mask")
    t = table()
    cards.built.clear(), cards.log.clear()
    lg = typed((1, 1, 3, VOCAB // TP), 8)
    assert t.apply(lg) is lg and t.warmed == {3}
    ((source, constants, tensors, at, shared),) = cards.built
    assert source == mask.MASK and constants == dict(ROWS=3, CORES=64, TILES=64) and tensors == dict(logits=lg, index=t.idx, sets=t.slot[0]) and shared is None
    assert [a["core"] for _, a in at] == list(range(64)) and cards.log[0][1] == [t.idx, t.slot[0], lg]
    t.apply(typed((1, 1, 3, VOCAB // TP), 9))
    t.apply(typed((1, 1, 12, VOCAB // TP), 9))
    assert [b[1]["ROWS"] for b in cards.built] == [3, 12] and sampler_rust.RAN["mask"] == {"rust": 3, "cpp": 0, "cpp_because": {}}


def test_a_table_belongs_to_its_kernel(cards, monkeypatch):
    """the C++ kernel takes addresses, the Rust kernel numbers: a table never goes to the other kernel"""
    monkeypatch.setenv(sampler_rust.SWITCH, "mask")
    numbered = table()
    monkeypatch.setenv(sampler_rust.SWITCH, "0")
    lg = typed((1, 1, 3, VOCAB // TP), 8)
    with pytest.raises(AssertionError, match="the table was made with"):
        numbered.apply(lg)
    cards.log.clear()
    t = table(slots=4)
    assert not t.numbered and len(t.slot) == 4 and t.now == [0] * GR.INDEX_WORDS and not cards.log
    t.set_rows([a_set(1), None])
    assert t.now[0] in [s.address for s in t.slot] and t.now[1] == 0 and [e[0] for e in cards.log] == ["write", "write"]
    monkeypatch.setenv(sampler_rust.SWITCH, "mask")

    class Cpp(Exception):
        pass

    def cpp(*a, **kw):
        raise Cpp

    monkeypatch.setattr(logit_mask.F, "accessor_args", lambda t: [])
    monkeypatch.setattr(logit_mask.F, "reader", cpp)
    monkeypatch.setattr(ttnn, "CoreRange", lambda *a: a)
    monkeypatch.setattr(ttnn, "CoreRangeSet", list)
    with pytest.raises(Cpp):
        t.apply(lg)
    assert sampler_rust.RAN["mask"]["cpp_because"] == {"a table made without the switch": 1}


def test_sources():
    """no unsafe code, and the numbers that the host and a kernel have to agree on"""
    text = {p: open(p).read() for p in (unshard.KERNEL, mask.MASK, mask.STORE)}
    assert all("#![forbid(unsafe_code)]" in t and "unsafe" not in t.replace("#![forbid(unsafe_code)]", "") for t in text.values())
    assert "const NONE: u32 = u32::MAX;" in text[mask.MASK] and mask.NONE == 0xFFFFFFFF
    assert int(re.search(r"const PAGE: u32 = (\d+);", text[mask.MASK])[1]) == logit_mask.PAGE_WORDS
    assert f"Line<U32, {GR.INDEX_WORDS}>" in text[mask.MASK] and f"Line<U32, {logit_mask.PAGE_WORDS}>" in text[mask.STORE]
    # A row without a set is known before its set is looked for
    t = text[mask.MASK]
    assert t.index("*set != NONE") < t.index("t.sets.numbers")
