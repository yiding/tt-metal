# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Every card has half of the hidden columns of every expert: how a resident layer's weights get there at load, and that a model on one
card is refused before it reads anything. (The streamed and cached layers' way, from the banked files, is in test_banked_host_no_device.py.)"""

from types import SimpleNamespace

import numpy as np
import pytest

ttnn = pytest.importorskip("ttnn")
torch = pytest.importorskip("torch")

from models.demos.blackhole.nc95.tt import banked_host as BH  # noqa: E402
from models.demos.blackhole.nc95.tt import model as M  # noqa: E402
from models.demos.blackhole.nc95.tt import moe as MOE  # noqa: E402


class _Cards:
    """A tensor on two cards: a list of host tensors"""

    def __init__(self, cards):
        self.cards = cards

    def device(self):
        return "mesh"


@pytest.mark.parametrize("kind", ["w1", "w2"])
def test_the_cards_exchange_halves_at_load(monkeypatch, kind):
    """Card c ends with columns c * 2048 on of all experts, in the order of their numbers, as the banked files' halves; what was loaded and
    what is between is freed. Values are (expert, row, column) of the whole matrix, 3 experts per card, one value per tile."""

    lay = BH.matrix_layout(kind, 3)
    whole = torch.arange(6 * lay.KT * lay.NT).reshape(1, 6, lay.KT, lay.NT)
    freed, banked = [], []
    dims = {"all_gather": [], "mesh_partition": []}

    def all_gather(t, dim, memory_config):
        dims["all_gather"].append(dim)
        return _Cards([torch.cat(t.cards, dim)] * 2)

    def mesh_partition(t, dim, memory_config):
        dims["mesh_partition"].append(dim)
        return _Cards([x.chunk(2, dim)[c] for c, x in enumerate(t.cards)])

    def relayout(t, bw, ks, order):
        banked.append(t)
        return t, SimpleNamespace(BW=bw, KS=ks, order=order)

    monkeypatch.setattr(MOE.ttnn, "deallocate", freed.append)
    monkeypatch.setattr(MOE.xlayout, "relayout", relayout)
    layer = MOE.MoELayer.__new__(MOE.MoELayer)
    layer.ops = SimpleNamespace(cc=SimpleNamespace(all_gather=all_gather, mesh_partition=mesh_partition))
    loaded = _Cards(list(whole.chunk(2, 1)))
    out = layer._halves(loaded, kind)
    half = BH.half_layout(kind, 6)
    assert (out.layout.BW, out.layout.KS, out.layout.order) == (half.BW, half.KS, half.order)
    want = whole.chunk(2, 3 if kind == "w1" else 2)
    for c in range(2):
        assert tuple(out.t.cards[c].shape) == (1, 6, half.KT, half.NT) and torch.equal(out.t.cards[c], want[c])
    assert freed[0] is loaded and freed[-1] is banked[0] and len(freed) == 3
    assert dims == {"all_gather": [1], "mesh_partition": [3 if kind == "w1" else 2]}


def _open(monkeypatch, tp, **kw):
    """NC95Device's start on a mesh of so many cards; reading a weight raises"""

    def read(*a, **k):
        raise LookupError("weights")

    monkeypatch.setattr(M, "Ops", lambda mesh: SimpleNamespace(tp=tp))
    monkeypatch.setattr(M, "Checkpoint", lambda path: None)
    monkeypatch.setattr(M.Wt, "load", read)
    return M.NC95Device("mesh", **kw)


def test_one_card_is_refused_before_a_weight_is_read(monkeypatch):
    blocks = M.C.load_dims().blocks
    moe = next(i for i, b in enumerate(blocks) if b["ffn"] == "moe")
    dense = next(i for i, b in enumerate(blocks) if b["ffn"] == "dense")
    for kw in ({}, {"load_mtp": False}, {"blocks": [dense, moe], "load_mtp": False}, {"blocks": [dense], "load_mtp": True}):
        with pytest.raises(ValueError, match="needs two cards"):
            _open(monkeypatch, 1, **kw)
    with pytest.raises(LookupError):  # a block without experts is built on one card
        _open(monkeypatch, 1, blocks=[dense], load_mtp=False)
    with pytest.raises(LookupError):
        _open(monkeypatch, 2)
    with pytest.raises(ValueError, match="two cards"):
        MOE.MoELayer(SimpleNamespace(tp=1), {}, "L7.moe", None, "layers.7.", None)
