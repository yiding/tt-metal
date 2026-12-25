# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N54 served test s5c: the block arithmetic of the idle-lane example on the real SharedBlockPool, with the growth calls
the model makes (tt/model.forward_x: kv_grow(pos + padded pass rows) per prefill pass of plan_continue; tt/decode
SpecDecoder.step: kv_grow(p + spec_rows_ahead(k)) per speculative step), before the cards.

Run 5b (12-25, 131,072-row pool = 64 blocks, two streams): two releases, both during a prefill, none during a decode.
Idle A held 49 blocks (100,000 tokens: the last pass 1,696 rows on the 2,048 form, end 100,352 = 49 x 2,048; its 64
decoded tokens stay inside), so C (26,900 + 3,000 decoded, peak 29,903 rows = 15 blocks) fit beside it: 49 + 15 = 64.
B cold and A from the host took lane 0 itself (its old holder's rows went to the host by the lane's own spill, not an
idle release). The releases came at A's follow-up (a 50th block: idle C) and at B's restore on lane 1 (idle A).
test_run_5b_events replays that order and must give exactly those two releases.

s5c (coordinator 12-25) needs a release DURING a decode step: C's prompt of 30,000 tokens (15 blocks: the last pass
5,424 rows on the 5,632 form, end 30,208) beside idle A's 49 leaves no free block; C's decode needs a 16th block
when a speculative step's rows reach 30,720 (p + 2k > 30,720 at k = 2), i.e. 714-720 tokens into C's reply (by
acceptance: the step that crosses), well
before its 3,000. test_s5c_growc_releases_idle_a_during_decode pins that step. Imports no ttnn.
"""

import json
from pathlib import Path

from models.demos.blackhole.nc95.tt import paged_pool as S
from models.demos.blackhole.nc95.tt.model import plan_continue, prefill_forms

BS, SEG, K = 2048, 8192, 2
POOL = 131_072
MAX_CTX = 119_904  # run 5 / 5b's open: max_ctx per lane at this pool
FORMS = prefill_forms(SEG)
PROMPTS_S5C = Path("/data/q38fn-ws/validation/nc95-n54-s2/prompts_s5c.json")
N_A = N_B = 100_000
N_C_5B, N_C = 26_900, 30_000
DECODE_C = 3000


class Sim:
    """two lanes on one SharedBlockPool, driven as the model drives it; releases logged with the phase"""

    def __init__(self):
        self.phase, self.releases = None, []
        self.pos = {}
        self.pool = S.SharedBlockPool(1 + POOL // BS, BS, MAX_CTX, lanes=2, release=self._release)

    def _release(self, lane):
        self.releases.append((lane, self.pos[lane], self.phase))
        return self.pos[lane]

    def prefill(self, lane, P, start=0):
        """a prompt of P tokens on `lane` from `start` (0: cold; the lane's history replaced, as the prefix cache's own
        spill when another history takes the lane)"""
        self.phase = "prefill"
        if start == 0 and lane in self.pool.lanes:
            self.pool.finish(lane)
        if lane not in self.pool.lanes:
            self.pool.admit(lane)
        self.pool.set_busy(lane)
        for a, _front, _n, F in plan_continue(P, start, SEG, MAX_CTX, FORMS):
            self.pool.ensure(lane, a + F)
        self.pos[lane] = P

    def decode(self, lane, tokens, accepted=2):
        """speculative steps of k = 2 accepting `accepted` drafts each (3 tokens a step at full acceptance): returns
        the decoded-token index of the step during which each release happened"""
        self.phase = "decode"
        at = []
        done = 1  # the prefill's own token
        while done < tokens:
            n0 = len(self.releases)
            self.pool.ensure(lane, self.pos[lane] + S.spec_rows_ahead(K))
            if len(self.releases) > n0:
                at.append(done)
            step = min(accepted + 1, tokens - done)
            self.pos[lane] += step
            done += step
        return at

    def idle(self, lane):
        self.pool.set_idle(lane)


def test_run_5b_events():
    s = Sim()
    s.prefill(0, N_A)
    s.decode(0, 64)
    s.idle(0)
    assert len(s.pool.lanes[0]) == 49  # 5b: A's 100,063 rows on 49 blocks
    s.prefill(1, N_C_5B)
    assert s.decode(1, 3000) == []  # C fits beside A: 49 + 15 = 64
    assert len(s.pool.lanes[1]) == 15 and not s.pool.free
    s.idle(1)
    s.prefill(0, N_B)  # B cold on lane 0 (A's rows to the host by the lane's own spill)
    s.decode(0, 64)
    s.idle(0)
    s.prefill(0, N_A, start=98_304)  # A from the host on lane 0 (B spilled)
    s.decode(0, 64)
    s.idle(0)
    assert s.releases == []
    s.prefill(0, N_A + 64 + 300, start=N_A + 63)  # A's follow-up continues lane 0: a 50th block, idle C goes
    assert [(r[0], r[2]) for r in s.releases] == [(1, "prefill")]
    s.decode(0, 64)
    s.idle(0)
    s.prefill(1, N_B, start=98_304)  # B from the host on lane 1: idle A goes
    assert [(r[0], r[2]) for r in s.releases] == [(1, "prefill"), (0, "prefill")]
    assert s.pool.stats["dry"] == 0
    s.pool.check()


def test_s5c_growc_releases_idle_a_during_decode():
    s = Sim()
    s.prefill(0, N_A)
    s.decode(0, 64)
    s.idle(0)
    s.prefill(1, N_C)
    assert len(s.pool.lanes[1]) == 15 and not s.pool.free  # the prompt fits beside A, no block left
    assert s.releases == []
    for acc in (2, 1, 0):  # full, partial and no acceptance: the step that reaches row 30,720
        t = Sim()
        t.prefill(0, N_A)
        t.decode(0, 64)
        t.idle(0)
        t.prefill(1, N_C)
        at = t.decode(1, DECODE_C, accepted=acc)
        assert len(at) == 1 and 714 <= at[0] <= 720, (acc, at)  # row 30,720 - 2k - 30,000 + 1 = 717, by step
        assert t.releases[0][0] == 0 and t.releases[0][2] == "decode" and t.releases[0][1] == N_A + 63
        assert len(t.pool.lanes[1]) == -(-(N_C + DECODE_C + 3) // BS) and t.pool.stats["dry"] == 0
        t.pool.check()


def test_s5c_load_beside_a_decoding_stream_fits():
    """(b): a short stream (ctx8k, 8,176 tokens, 400 decoded) on lane 0 while a 100k prompt loads in 8,192-token chunks
    on lane 1 (idle C's lane: its rows to the host by the lane's own spill): no idle release, no dry pool"""
    s = Sim()
    s.prefill(0, N_A)
    s.decode(0, 64)
    s.idle(0)
    s.prefill(1, N_C)
    s.decode(1, DECODE_C)
    s.idle(1)
    s.releases.clear()
    assert 0 not in s.pool.lanes  # A went to the host at C's release: lane 0 is empty
    s.prefill(0, 8176)
    s.decode(0, 50)
    s.prefill(1, N_B)  # chunked or whole, the same passes (8,192-row grid)
    s.decode(0, 350)
    s.decode(1, 64)
    assert s.releases == [] and s.pool.stats["dry"] == 0
    s.pool.check()


def test_prompts_file_matches():
    """the queue's prompts file (validation, make_prompts_s5c.py) has the sizes these tests assume"""
    if not PROMPTS_S5C.exists():
        import pytest

        pytest.skip(f"{PROMPTS_S5C} not present (validation tree)")
    P = {p["id"]: len(p["tokens"]) for p in json.load(open(PROMPTS_S5C))}
    assert P == {"idleA": N_A, "idleB": N_B, "growC": N_C, "dshort": 8176}
