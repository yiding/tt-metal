# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the bf4 copy of the LM head for the draft passes (tt/draft_head.py): who reads it, and where it comes to lie. Imports ttnn; opens no device."""

import os
import re
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.test_head_ds_no_device import TT, Dram  # noqa: E402
from models.demos.blackhole.nc95.tt import draft_head as DH  # noqa: E402
from models.demos.blackhole.nc95.tt import dsmm  # noqa: E402
from models.demos.blackhole.nc95.tt import head as H  # noqa: E402
from models.demos.blackhole.nc95.tt import model as M  # noqa: E402
from models.demos.blackhole.nc95.tt import serving as V  # noqa: E402
from models.demos.blackhole.nc95.tt import weights as W  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import head_argmax, head_sample, linears  # noqa: E402

K, PAGE = 3072, 576
BANK = 10_000_000 // 64 * 64


class Banks(Dram):
    """Dram in bytes of a bank, for place()"""

    def __init__(self, monkeypatch, holes, gives=None):
        super().__init__(monkeypatch)
        self.end = max(b for _, b in holes)
        at = 0
        for a, b in sorted(holes):  # all but the holes is taken
            if a > at:
                self.there.append(SimpleNamespace(at=at, pages=a - at))
            at = b
        self.before = list(self.there)
        monkeypatch.setattr(ttnn, "load_tensor", lambda p: SimpleNamespace(path=p, dtype=ttnn.bfloat4_b, shape=(K, H.CHUNK)))
        monkeypatch.setattr(ttnn, "to_device", self.to_device)
        monkeypatch.setattr(ttnn, "zeros", lambda shape, **kw: self.tensor(64 * 12 * 12))
        monkeypatch.setattr(ttnn, "get_memory_view", lambda *a: SimpleNamespace(largest_contiguous_bytes_free_per_bank=gives or self.largest()))

    def tensor(self, pages, **more):
        t = super().tensor(pages, **more)
        assert t.at + t.pages <= self.end, "out of memory"
        t.dtype, t.buffer_address = ttnn.bfloat4_b, lambda: t.at
        return t

    def largest(self):
        ends = [0] + [t.at + t.pages for t in self.there]
        return max(min([t.at for t in self.there if t.at >= e] + [self.end]) - e for e in ends)

    def to_device(self, t, mesh, memory_config):
        rows, columns = memory_config.shard_spec.shape
        return self.tensor(rows // 32 * columns // 32 * PAGE, path=t.path)

    def allocate_tensor_on_device(self, shape, dtype, layout, mesh, config):
        assert shape[0] == 32 and shape[1] % 256 == 0
        return self.tensor(shape[1] // 256 * PAGE)


def model(dram, monkeypatch):
    monkeypatch.setattr(W, "make_missing", lambda names, tp, cache, ck: [])
    ran = []
    full = object.__new__(H.ChunkedHead)
    full.plan = H.plan(K)
    ops = SimpleNamespace(linear=lambda x, w, dtype: ran.append((w, [t.path for t in w.chunks])) or dram.tensor(1000))
    return SimpleNamespace(W=dict(head=full), d=SimpleNamespace(vocab=2 * 4 * H.CHUNK, dim=K), tp=2, cache_dir="/folder", ck=None, draft_head=None, ops=ops, mesh="mesh"), ran


def test_a_model_has_none_until_it_is_placed_and_then_one():
    assert M.NC95Device.draft_head is None
    assert DH.place(SimpleNamespace(draft_head="there")) is None  # opened a second time: it stays


@pytest.mark.parametrize("rest", (0, 64, 512))  # of a page at the hole's end
def test_the_copy_lies_at_the_end_of_the_largest_hole(monkeypatch, rest):
    size = 96 * 128 * PAGE
    begin, end = 40_000_000, 40_000_000 + 8 * size + rest
    dram = Banks(monkeypatch, [(1_000_000, 3_000_000), (begin, end)])
    m, ran = model(dram, monkeypatch)
    info = DH.place(m)
    d = m.draft_head
    assert isinstance(d, H.ChunkedHead) and d.plan == m.W["head"].plan and (d.k, d.vc) == (K, 4 * H.CHUNK) and d.dtype == ttnn.bfloat4_b
    assert [t.path for t in d.chunks] == [f"/folder/draft_head.{i}.tensorbin" for i in range(4)]
    assert info["end"] <= end < info["end"] + PAGE and [t.at for t in d.chunks] == [info["end"] - (4 - i) * size for i in range(4)] == info["at"]
    assert [t for t in dram.there if t not in d.chunks] == dram.before  # and nothing else stays
    assert len(ran) == 1 and ran[0][1] == ["/folder/draft_head.0.tensorbin"]  # its program is there before misses are forbidden


def test_no_room_or_another_place_is_an_error(monkeypatch):
    size = 96 * 128 * PAGE
    m = model(Banks(monkeypatch, [(0, 6 * size)]), monkeypatch)[0]
    assert DH.bank_bytes(m) == 4 * size
    with pytest.raises(RuntimeError, match=r"no room for the draft passes' LM head.* 340 MB.* 226 MB .* 150 MB .*NC95_KV_POOL_TOKENS"):
        DH.place(m, need_mb=150)
    assert m.draft_head is None
    DH.place(m, need_mb=100)
    dram = Banks(monkeypatch, [(0, 9 * size)], gives=7 * size)  # the filler isn't as large as the hole
    m = model(dram, monkeypatch)[0]
    with pytest.raises(RuntimeError, match="not at the end"):
        dram.there.append(SimpleNamespace(at=3 * size, pages=size))
        DH.place(m)
    assert m.draft_head is None


def test_smaller_holes_below_are_filled_for_the_moment(monkeypatch):
    size = 96 * 128 * PAGE
    dram = Banks(monkeypatch, [(0, 2 * size + 9), (3 * size, 4 * size), (5 * size, 12 * size)])
    m, _ = model(dram, monkeypatch)
    assert DH.place(m)["at"] == [(8 + i) * size for i in range(4)] == [t.at for t in m.draft_head.chunks]
    assert [t.path for t in m.draft_head.chunks] == [f"/folder/draft_head.{i}.tensorbin" for i in range(4)]
    assert [t for t in dram.there if t not in m.draft_head.chunks] == dram.before


def test_only_the_draft_pass_reads_it(monkeypatch):
    seen = []
    monkeypatch.setattr(head_argmax, "run", lambda lg, ar: ("pair", lg))
    monkeypatch.setattr(head_sample, "rows", lambda lg, pair, *a, **kw: seen.append((lg, pair, kw["draft"], kw["qc"])) or "rows")
    m = object.__new__(M.NC95Device)
    m.W, m.tp, m.vocab_ar = dict(head="bf8"), 1, None
    m.ops = SimpleNamespace(linear=lambda h, w, dtype: SimpleNamespace(w=w, shape=(1, 1, 4, 8)))
    for there, draft, want in ((None, False, "bf8"), (None, True, "bf8"), ("bf4", False, "bf8"), ("bf4", True, "bf4")):
        m.draft_head = there
        lg, pair, _ = m.sample_rows("h", "sp", None, [], 1, 4, 3, draft=draft, qc="laws")
        # the sampler draws the drafts and writes their laws in one program from these logits
        assert lg.w == want and pair == ("pair", lg) and seen[-1] == (lg, pair, draft, "laws")


def test_the_draft_passes_of_a_step_say_so():
    """`draft` is given in the steps' draft passes alone (one alike in decode.py and lanes.py, for both passes)"""
    at = {n: len(re.findall(r"draft=True", open(os.path.join(TT, n)).read())) for n in os.listdir(TT) if n.endswith(".py")}
    assert {n: c for n, c in at.items() if c} == {"decode.py": 1, "lanes.py": 1}, at


def test_the_form():
    f, g = (linears.form(H.plan(K), d, ttnn.float32) for d in (ttnn.bfloat8_b, ttnn.bfloat4_b))
    assert g.constants == dict(f.constants, WEIGHT_BITS=4, FIDELITY=3) and f.constants["FIDELITY"] == 4
    assert g[:-1] == f[:-1]


def test_the_weights_come_from_the_master_and_only_the_missing_are_made(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    columns = 2 * W.HEAD_CHUNK
    master = torch.arange(2 * columns * 2, dtype=torch.float32).reshape(2 * columns, 2)  # [V, K] with K 2
    d = SimpleNamespace(vocab=2 * columns, blocks=[])
    monkeypatch.setattr(W.Specs, "_dsa", lambda *a: None)
    monkeypatch.setattr(W.Specs, "_moe", lambda *a: None)
    monkeypatch.setattr(W.C, "load_dims", lambda: d)
    items, ck = W.Specs(d, 2).items, SimpleNamespace(get=lambda name: {"output.weight": master}[name])
    names = W.draft_head_names(columns)
    assert names == ["draft_head.0", "draft_head.1"] == [n for n in items if n.startswith("draft")] and W.HEAD_CHUNK == H.CHUNK
    for card in (0, 1):
        assert torch.equal(torch.cat([items[n][1](ck, card) for n in names], 1), items["head"][1](ck, card))
    assert {items[n][0] for n in names} == {"bf4"} and items["head"][0] == "bf8"
    made = []
    monkeypatch.setattr(W, "convert_one", lambda name, dtype, build, tp, cache, ck: made.append((name, dtype, tp, cache)) or {})
    (tmp_path / "draft_head.0.tensorbin").write_bytes(b"x")
    assert W.make_missing(names, 2, str(tmp_path), ck) == ["draft_head.1"] and made == [("draft_head.1", "bf4", 2, str(tmp_path))]


def test_a_table_that_stays_leaves_room_for_the_copy(monkeypatch):
    """The embedding table stays through the opening only if the pass, the reserve and the copy fit beside it"""
    from models.demos.blackhole.nc95.tt import residency as RS

    monkeypatch.setattr(RS, "RESIDENT", True)
    monkeypatch.setattr(V.M, "prefill_need_mb", lambda rows: 1000.0)
    monkeypatch.setattr(V.R, "dram_view", lambda mesh: dict(largest_free_gb=1.5))
    m = SimpleNamespace(mesh=None, cache_rows=lambda: 8192)
    assert [V.keep_table(m, 8192, SimpleNamespace(resident=True), x)["kept"] for x in (0.0, 0.19, 0.21)] == [True, True, False]
