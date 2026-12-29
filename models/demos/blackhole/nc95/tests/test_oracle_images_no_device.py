# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The CPU oracle's image rows (reference/model.py): which places take them, in the target and in the drafter's input
that is shifted by one. The layers are replaced by stand-ins, no checkpoint is read."""

import pytest
import torch

from models.demos.blackhole.nc95.reference import model as M


@pytest.fixture
def oracle(monkeypatch):
    monkeypatch.setattr(M, "D", 4)
    m = M.NC95.__new__(M.NC95)
    m.p = M.Precision()
    m.emb = (torch.arange(20.0)[:, None] + torch.tensor([0, 0.25, 0.5, 0.75])).to(torch.bfloat16)
    m.L, m.readout, m.final_norm = [], None, None
    m.read = lambda S, *a: S[:, 0]
    return m


TOKENS = [10, 10, 12, 10, 13, 7, 10, 13]
ROWS = -torch.arange(1.0, 17).view(4, 4)


def want(m, tokens, rows):
    out, k = [], 0
    for t in tokens:
        out.append(rows[k] if t == 10 else m.emb[t].float())
        k += t == 10
    return torch.stack(out)


def test_rows_go_to_the_img_places_only(oracle):
    st = [{"pos": 0, "layers": []} for _ in range(3)]
    a, b, c = oracle.forward_multi([(TOKENS, st[0], ROWS), ([5, 10, 6], st[1]), (TOKENS[3:], st[2], ROWS[2:])])
    assert torch.equal(a, want(oracle, TOKENS, ROWS))
    assert torch.equal(b, oracle.emb[torch.tensor([5, 10, 6])].float())
    assert torch.equal(c, a[3:])
    assert [s["pos"] for s in st] == [8, 3, 5]


def test_the_token_s_own_embedding_as_rows_changes_nothing(oracle):
    t = torch.tensor(TOKENS)
    assert torch.equal(oracle.embed(t, oracle.emb[10].expand(4, -1)), oracle.embed(t))


@pytest.mark.parametrize("n", [3, 5])
def test_a_wrong_number_of_rows_is_refused(oracle, n):
    with pytest.raises(AssertionError):
        oracle.embed(torch.tensor(TOKENS), torch.zeros(n, 4))


@pytest.mark.parametrize("first", [0, 2, 5])
def test_drafter_takes_the_rows_of_the_next_token(oracle, first):
    """first: a sequence that starts with an image, inside one, and with text."""
    seen = []

    class Stop(Exception):
        pass

    def pre(next_tokens, hidden, images=None):
        seen.append(oracle.embed(next_tokens, images))
        raise Stop

    oracle.mtp = {}
    oracle._mtp_pre = pre
    toks = TOKENS[first:]
    rows = ROWS[TOKENS[:first].count(10) :]
    with pytest.raises(Stop):
        oracle.mtp_chain(toks, torch.zeros(len(toks), 4), images=rows)
    assert torch.equal(seen[0], want(oracle, toks, rows)[1:])
