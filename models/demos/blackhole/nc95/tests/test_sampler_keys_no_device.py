# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N45: the sampler's draw keys carry no lane. A request draws the same whether it runs alone (the B=1 decoder) or on
lane 0 or 1 of the two-lane decoder, for the target, accept, draft and residual domains; lane 0's keys (and so every
B=1 / lane-0 ref) are the pre-N45 ones. Checks the host mirror (tt/sampling.py) by recording every hash key it uses,
pins lane-0 mirror outputs computed with the pre-N45 module (q38fn/nc95-int 190930de), and checks that the device
kernels' tag rows carry no lane term. Pure numpy / torch: no ttnn, no device."""

import re
from pathlib import Path

import numpy as np
import pytest
import torch

from models.demos.blackhole.nc95.tt import sampling as S

TP, CORES, V = 2, 3, 2 * 384
FUSED = Path(__file__).resolve().parents[1] / "tt" / "fused"


def _W(x, p):
    x = np.asarray(x, dtype=np.float32)
    return S.weights(S.f32_bits(x), int(S.f32_bits(np.array([x.max()], np.float32))[0]), p)


def _cases():
    """deterministic spec cases (same generator as the N45 pin script): accepts 2 / rejections at 0 and 1, valid
    draft laws and point-mass drafts"""
    out = []
    rng = np.random.default_rng(45)
    params = [S.RECOMMENDED, S.SamplingParams(temperature=0.8, min_p=0.02, seed=987654321),
              S.SamplingParams(temperature=1.3, seed=(1 << 63) + 77)]
    for i in range(12):
        p = params[i % 3]
        k = 2 + i % 2
        pos = int(rng.integers(0, 100000))
        Wqs = [_W(rng.standard_normal(V) * 3, p) for _ in range(k)]
        drafts = [S.draft_mirror(Wqs[j], p.seed, pos + 1 + j, 0, TP, CORES)[0] for j in range(k)]
        Wps = []
        for r in range(k + 1):
            x = rng.standard_normal(V) * (0.3 if i % 4 == 0 else 3)
            if r < k and i % 4 == 0:
                x[drafts[r]] += 6.0
            Wps.append(_W(x, p))
        if i % 3 == 2:
            Wqs = [None] * k
        out.append(dict(p=p, k=k, pos=pos, Wps=Wps, Wqs=Wqs, drafts=drafts))
    return out


# lane-0 spec_mirror outputs [drafts, emitted, a] of _cases() under the pre-N45 module (q38fn/nc95-int 190930de)
PINNED_LANE0 = [
    [[695, 439], [695, 439, 641], 2], [[677, 306, 474], [44], 0], [[164, 180], [560], 0],
    [[254, 670, 85], [592], 0], [[215, 752], [215, 752, 676], 2], [[743, 735, 494], [638], 0],
    [[187, 38], [187, 691], 1], [[1, 396, 336], [450], 0], [[183, 280], [183, 280, 646], 2],
    [[28, 583, 60], [123], 0], [[445, 146], [425], 0], [[436, 174, 47], [733], 0],
]


class _Keys:
    """records every (seed, pos, tag) the mirror hashes (draw / hash32 / hash64)"""

    def __init__(self, monkeypatch):
        self.log = []
        h32, h64 = S.hash32, S.hash64

        def rec32(seed, pos, tg, h0=0x2F6B1E35):
            if h0 == 0x2F6B1E35:
                self.log.append((seed, pos, tg))
            return h32(seed, pos, tg, h0)

        def rec64(seed, pos, tg):
            self.log.append((seed, pos, tg))
            return (h32(seed, pos, tg, 0x2F6B1E35) << 32) | h32(seed, pos, tg, 0x6A09E667)

        monkeypatch.setattr(S, "hash32", rec32)
        monkeypatch.setattr(S, "hash64", rec64)
        assert h64(1, 2, 3) == rec64(1, 2, 3)
        self.log.clear()

    def take(self):
        out, self.log = self.log, []
        return out


def _legacy_row(dom, lane, r, R):
    """the pre-N45 tag row: lane-major tile row for target / accept (verify rows), the lane for draft / residual"""
    return lane * R + r if dom in ("tgt", "acc") else lane


def test_lane0_outputs_pinned_to_int():
    got = []
    for c in _cases():
        em, a = S.spec_mirror(c["Wps"], c["Wqs"], c["drafts"], c["p"].seed, c["pos"], TP, CORES, lane=0)
        got.append([c["drafts"], em, a])
    assert got == PINNED_LANE0
    assert {g[2] for g in got} == {0, 1, 2}  # rejections at 0 and 1, all accepted


@pytest.mark.parametrize("lane", [1, 2, 7])
def test_spec_and_draft_lane_free(lane):
    for c in _cases():
        a0 = S.spec_mirror(c["Wps"], c["Wqs"], c["drafts"], c["p"].seed, c["pos"], TP, CORES, lane=0)
        al = S.spec_mirror(c["Wps"], c["Wqs"], c["drafts"], c["p"].seed, c["pos"], TP, CORES, lane=lane)
        assert a0 == al
        for j, w in enumerate(c["Wqs"]):
            if w is not None:
                assert S.draft_mirror(w, c["p"].seed, c["pos"] + 1 + j, lane, TP, CORES) == \
                    S.draft_mirror(w, c["p"].seed, c["pos"] + 1 + j, 0, TP, CORES)


def test_keys_identical_across_lanes_all_domains(monkeypatch):
    """the exact key sequence of every domain (target / bonus, accept, draft, residual) is the same on lanes 0 and 1,
    and lane 0's keys are the legacy (pre-N45) keys"""
    cases = _cases()  # before recording (the generator draws drafts)
    K = _Keys(monkeypatch)
    seen = set()
    for c in cases:
        R = c["k"] + 1
        keys = {}
        for lane in (0, 1):
            S.spec_mirror(c["Wps"], c["Wqs"], c["drafts"], c["p"].seed, c["pos"], TP, CORES, lane=lane)
            keys[("spec", lane)] = K.take()
            for j, w in enumerate(c["Wqs"]):
                if w is not None:
                    S.draft_mirror(w, c["p"].seed, c["pos"] + 1 + j, lane, TP, CORES)
            keys[("drf", lane)] = K.take()
        assert keys[("spec", 0)] == keys[("spec", 1)]
        assert keys[("drf", 0)] == keys[("drf", 1)]
        for kind in ("spec", "drf"):
            for _, pos, tg in keys[(kind, 0)]:
                dom, row = tg >> 28, (tg >> 20) & 0xFF
                name = {S.DOM_ACC: "acc", S.DOM_DRF: "drf", S.DOM_DRF_CORE: "drf", S.DOM_DRF_CARD: "drf",
                        S.DOM_RES: "res", S.DOM_RES_CORE: "res", S.DOM_RES_CARD: "res"}.get(dom, "tgt")
                seen.add(name)
                r = pos - c["pos"] - 1 if name in ("tgt", "acc") else 0  # verify row r decides the token at p + r + 1
                assert row == _legacy_row(name, 0, r, R), (name, row, r)
                assert _legacy_row(name, 1, r, R) != row  # the pre-N45 lane-1 key differed
    assert seen == {"tgt", "acc", "drf", "res"}


def test_plain_rows_lane_free():
    """plain decode / prefill first token: host_pick of tile row l uses key row 0 (lanes.py), as the B=1 decoder"""
    p = S.RECOMMENDED
    rng = np.random.default_rng(7)
    W = _W(rng.standard_normal(V) * 3, p)
    tok, Sc, T = S.sample_mirror(W, p.seed, 1234, 0, TP, CORES, "tgt")
    st = torch.zeros(TP, 1, 2, 16)
    for lane in (0, 1):
        for c in range(TP):
            st[c, 0, lane, 1] = T[c]
            st[c, 0, lane, 2], st[c, 0, lane, 3] = Sc[c] & 0xFFFFFF, Sc[c] >> 24
    assert S.host_pick(st, 0, p.seed, 1234, S.DOM_TGT) == tok
    assert S.host_pick(st, 1, p.seed, 1234, S.DOM_TGT, krow=0) == tok
    assert S.key_row(0, 1) == S.key_row(1, 1) == 0
    assert [S.key_row(t, 3) for t in range(6)] == [0, 1, 2, 0, 1, 2]


def _tag_rows(path):
    src = "\n".join(l.split("//")[0] for l in Path(path).read_text().splitlines())  # code only
    return sorted(row.strip() for row in re.findall(r"\btag\([^,]+,\s*([^,]+),", src))


def test_device_kernels_tag_rows_lane_free():
    """the kernels' keys have the row within its lane: head_sample's rows, its residual draw (always 0) and samp_ctl"""
    sample, control = FUSED / "head_sample" / "kernels", FUSED / "samp_ctl" / "kernels" / "ctl.rs"
    rows = _tag_rows(sample / "rows.rs")
    assert rows and set(rows) == {"row % ROWS"}
    rows = _tag_rows(sample / "residual.rs")
    assert rows and set(rows) == {"0"}
    # accept: the draft's; a drafted token: 0; at the end the residual draw's 0, or that of the row behind the last accepted draft
    assert _tag_rows(control) == ["*i", "0", "0", "n.min(DRAFTS)"] and "let keeps = |i: &u32|" in control.read_text()
