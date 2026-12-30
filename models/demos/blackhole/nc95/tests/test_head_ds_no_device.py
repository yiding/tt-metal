# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the LM head (tt/head.py): how its chunks lie and what they take of the DRAM, the calls of tt/fused/linears that work out the logits, and that every head call site goes
through Ops.linear (so the chunked head serves them all and open_serving warms it through the decoders' own units). Imports ttnn; opens no device."""

import os
import re
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import dsmm  # noqa: E402
from models.demos.blackhole.nc95.tt import head as H  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import linears  # noqa: E402

K, VC = 3072, 131072
TT = os.path.join(os.path.dirname(__file__), "..", "tt")


class Dram:
    """The ttnn calls of ChunkedHead, with DRAM as our cards' banks give it out: each tensor in the first gap that is large enough. In pages of a bank"""

    def __init__(self, monkeypatch):
        self.there, self.log = [], []
        for name in ("slice", "to_memory_config", "allocate_tensor_on_device", "deallocate"):
            monkeypatch.setattr(ttnn, name, getattr(self, name))

    def tensor(self, pages, **more):
        at = 0
        for t in sorted(self.there, key=lambda t: t.at):
            if t.at - at >= pages:
                break
            at = t.at + t.pages
        self.there.append(SimpleNamespace(at=at, pages=pages, dtype=ttnn.bfloat8_b, device=lambda: "mesh", **more))
        return self.there[-1]

    def slice(self, w, begin, end):
        return self.tensor((end[0] - begin[0]) // 32 * (end[1] - begin[1]) // 32 // 8, columns=(begin[1], end[1]))

    def to_memory_config(self, x, config):
        rows, columns = config.shard_spec.shape
        return self.tensor(rows // 32 * columns // 32, columns=x.columns)

    def allocate_tensor_on_device(self, shape, dtype, layout, mesh, config):
        return self.tensor(shape[0] // 32 * shape[1] // 32 // 8)

    def deallocate(self, t):
        self.there.remove(t)


def test_the_chunks_take_the_room_that_the_weights_behind_them_are_used_to(monkeypatch):
    """The other weights lie where they lay when ttnn's matmul had the head in shards of 129 columns: a hole of the interleaved head and one chunk, then 4 such shards"""
    dram = Dram(monkeypatch)
    head = H.ChunkedHead(dram.tensor(96 * VC // 32 // 8, shape=(K, VC)))
    assert [c.columns for c in head.chunks] == [(i * H.CHUNK, (i + 1) * H.CHUNK) for i in range(4)] and sorted(t.at for t in dram.there) == sorted(t.at for t in [*head.chunks, head.unused])
    hole = 96 * (512 + 128)
    assert [c.at for c in head.chunks] == [hole + i * 96 * 128 for i in range(4)] and head.unused.at == hole + 4 * 96 * 128
    assert head.unused.at + head.unused.pages == hole + 4 * 96 * 129
    assert dram.tensor(hole).at == 0 and dram.tensor(1).at == hole + 4 * 96 * 129


def test_form():
    """2 rows of the weight in a block: ttnn's for the interleaved head, so its bits. All banks have as many columns, without padding"""
    f = linears.form(H.plan(K), ttnn.bfloat8_b, ttnn.float32)
    assert f.constants == dict(ROWS=2, GROUP=2, COLUMNS=16, WIDTH=4, WEIGHT_BITS=8, OUT_BITS=32, AHEAD=3, HOLD=3, WHOLE=0, SPREAD=0, OUTS=1, FIDELITY=4)
    assert (f.bank_tiles, f.readers, f.banks) == (128, 8, 8) and f.bank_tiles * 8 * 32 == H.CHUNK
    assert H.plan(K).activation_memory_config() == dsmm.act_config(K, 8)


def test_a_call_writes_all_columns_of_one_tensor(monkeypatch):
    done = []
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", lambda shape, dtype, *a: SimpleNamespace(shape=tuple(shape), dtype=dtype))
    monkeypatch.setattr(ttnn, "deallocate", lambda t: done.append(("freed", t)))
    monkeypatch.setattr(dsmm, "shard_x", lambda x, plan: "shard")
    monkeypatch.setattr(linears, "run", lambda x, w, plans, dtypes, into: done.append((x, w, plans, dtypes, into)))
    head = object.__new__(H.ChunkedHead)
    head.plan, head.vc, head.chunks = H.plan(K), VC, ["a", "b", "c", "d"]
    x = SimpleNamespace(shape=(1, 1, 12, K), device=lambda: "mesh")
    for xs in (None, "theirs"):  # a shard that the caller has stays
        done.clear()
        lg = head(x, ttnn.float32, "ck", xs)
        assert lg.shape == (1, 1, 12, VC) and lg.dtype == ttnn.float32
        assert done == [(xs or "shard", [w], [head.plan], [ttnn.float32], [(lg, i * H.CHUNK)]) for i, w in enumerate("abcd")] + ([] if xs else [("freed", "shard")])


def test_every_head_call_goes_through_ops_linear():
    # W["head"] is a ChunkedHead: only Ops.linear knows how to run it
    for name in os.listdir(TT):
        if not name.endswith(".py") or name in ("weights.py", "head.py"):
            continue
        src = open(os.path.join(TT, name)).read()
        for m in re.finditer(r'W\["head"\]', src):
            line = src[src.rfind("\n", 0, m.start()) + 1: src.find("\n", m.end())]
            assert "ops.linear(" in line or '"head" in W' in line, (name, line)


def test_ops_linear_dispatches_chunked_head(monkeypatch):
    from models.demos.blackhole.nc95.tt import ops as O

    calls = []
    head = object.__new__(H.ChunkedHead)
    monkeypatch.setattr(H.ChunkedHead, "__call__", lambda self, x, dtype, ck: calls.append((x, dtype, ck)) or "lg")
    ops = object.__new__(O.Ops)
    ops.mm_ck, ops._ds_att = "ck", {}
    monkeypatch.setattr(O.Ops, "bf16", staticmethod(lambda x: x))
    assert ops.linear("x", head, dtype="fp32") == "lg"
    assert calls == [("x", "fp32", "ck")]


def test_ops_linear_hands_the_head_an_attached_shard_once(monkeypatch):
    from models.demos.blackhole.nc95.tt import ops as O

    calls, freed = [], []
    head = object.__new__(H.ChunkedHead)
    head.plan = H.plan(K)
    assert H.plan_of(dict(head=head)) is head.plan and H.plan_of(dict(head="interleaved")) is None
    monkeypatch.setattr(H.ChunkedHead, "__call__", lambda self, x, dtype, ck, xs=None: calls.append((x, xs)) or "lg")
    monkeypatch.setattr(O.ttnn, "deallocate", freed.append)
    ops = object.__new__(O.Ops)
    ops.mm_ck, ops._ds_att = "ck", {}
    x, other = SimpleNamespace(dtype=ttnn.bfloat16), SimpleNamespace(dtype=ttnn.bfloat16)
    ops.ds_attach(x, "shard", K, 8)
    for h in (other, x, x):  # another tensor doesn't take it, and the second call of x makes its own again
        assert ops.linear(h, head, dtype="fp32") == "lg"
    assert calls == [(other, None), (x, "shard"), (x, None)] and freed == ["shard"] and not ops._ds_att


def test_chunk_bounds_any_rank():
    # the model's W["head"] is rank 2 ([K, Vc]); the tools' heads are rank 4
    assert H.chunk_bounds((3072, 131072), 2, 32768) == ([0, 65536], [3072, 98304])
    assert H.chunk_bounds((1, 1, 3072, 131072), 0, 8192) == ([0, 0, 0, 0], [1, 1, 3072, 8192])
