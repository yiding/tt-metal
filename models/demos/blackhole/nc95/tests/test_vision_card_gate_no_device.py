# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tools/vision_card_gate.Places without a device: does the check of an image's places see what it is there to see?"""

import pytest
import torch

from models.demos.blackhole.nc95.tools.vision_card_gate import IMG, Places
from models.demos.blackhole.nc95.tt.image_ids import ImageRows, PromptImage, PromptImages, embed_rows, place_ids

D, V = 8, 32
TABLE = torch.randn(V, D, generator=torch.Generator().manual_seed(0))
A, B = (torch.randn(n, D, generator=torch.Generator().manual_seed(n)) for n in (9, 7))
PLAIN = [1, 5] + [IMG] * 9 + [13, 6] + [IMG] * 7 + [13, 7, 8]
T0 = 11


class Pos(int):
    def __new__(cls, a, front, nreal):
        p = super().__new__(cls, a)
        p.front, p.nreal = front, nreal
        return p


def truth():
    t = torch.tensor(PLAIN)
    x = TABLE[t].clone()
    x[t == IMG] = torch.cat([A, B])
    return x


def run(rows=(A, B), start=0, ends=(16, len(PLAIN)), shift=0, rewrite=False, card=None, skip=False):
    """the passes of a prompt as NC95Device._prefill_fixed makes them, on a stand-in for the model"""
    toks = list(PLAIN)
    at = [i for i, t in enumerate(toks) if t == IMG]
    ids = place_ids(1, 9) + place_ids(2, 7)
    for i, v in zip(at, ids):
        toks[i] = v
    images = PromptImages([PromptImage(n, bytes([n]), p, lambda x=x: x) for n, p, x in ((1, at[:9], rows[0]), (2, at[9:], rows[1]))])
    live = ImageRows()

    class Model:
        def embed(self, tokens):
            return embed_rows(TABLE, tokens, live)

        def forward_x(self, x, st, pos, **k):
            pass

        def mtp_x(self, e, h, st, pos, **k):
            pass

    m, P = Model(), len(toks)
    pl = Places(TABLE, lambda t: [t.clone(), t.clone() if card is None else card(t.clone())])
    pl.install(m)
    rec = pl.now = pl.prompt("x", truth())
    with live.using(images):
        if rewrite:
            f = (start - 1) % 4
            m.mtp_x(m.embed([0] * f + [toks[start]] + [0] * (3 - f)), None, None, Pos(start - 1 - f, f, f + 1))
        s = start
        for b in ends:
            f = s % 4
            F = -(-(f + b - s) // 4) * 4
            pos, pad = Pos(s - f, f, f + b - s), [0] * (F - f - (b - s))
            if not (skip and b == ends[0]):
                m.forward_x(m.embed([0] * f + toks[s:b] + pad), None, pos)
            nxt = (toks + [T0])[s + 1 + shift : b + 1 + shift]
            m.mtp_x(m.embed([0] * f + nxt + [T0] * (b - s - len(nxt)) + pad), None, None, pos)
            s = b
    return pl.end(rec, start, rewrite)


@pytest.mark.parametrize("start", [0, 2, 5, 11, 12, 13, 15])
@pytest.mark.parametrize("rewrite", [False, True])
def test_right_rows_pass(start, rewrite):
    r = run(start=start, rewrite=rewrite and start > 0)
    assert r["ok"], r
    assert r["wrong"] == {"target": 0, "drafter": 0}


def swapped(x):
    x = x.clone()
    x[[2, 5]] = x[[5, 2]]
    return x


@pytest.mark.parametrize("rows,wrong", [((A.roll(1, 0), B), 9), ((swapped(A), B), 2), ((B.repeat(2, 1)[:9], A[:7]), 16)])
def test_the_planted_errors_of_the_gate_are_seen(rows, wrong):
    r = run(rows=rows)
    assert not r["ok"] and r["wrong"] == {"target": wrong, "drafter": wrong}, r


@pytest.mark.parametrize("shift", [-1, 1])
def test_a_drafter_input_shifted_by_one_is_seen(shift):
    r = run(shift=shift)
    assert not r["ok"] and r["wrong"]["target"] == 0 and r["wrong"]["drafter"] > 0


def test_one_wrong_value_on_the_second_card_is_seen():
    def card(t):
        t[3, 1] += 1e-6 + t[3, 1].abs() * 1e-6
        return t

    assert not run(card=card)["ok"]


def test_a_pass_that_never_ran_is_seen():
    r = run(skip=True)
    assert r["wrong"]["target"] == 0 and not r["all_given_once"] and not r["ok"]
