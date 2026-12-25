# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""N38 soak run 4's pool-pressure plan on a host model of the target pool, before it goes to the cards (coordinator).

Run 3 pressed nothing: its PRESS prompts (40-token replies) ran one after another, so choose_lane put each new one on
the lane the previous one had just left (same host start on every lane, no empty lane: the lowest free index), and the
drain took over the biggest idle lane. The run 4 plan (tools/n38_soak_client PRESS / PRESS_WAIT / DRAIN / FOLLOW):

  1. PRESS: d120k_a, d120k_b, d120k_c, d100k together with long replies: four lanes busy at once;
  2. PRESS_WAIT d250k (cold) waits for vLLM's token account until two of them end, takes over one of their lanes, and
     must take back the other idle one (the pool's idle-lane release, the cache's spill to the host first);
  3. DRAIN d200k (from the host) goes to the lane that release emptied (prefer_empty) and must take back the idle lanes
     of the two later PRESS documents, the one used longest ago first;
  4. FOLLOW on the document released in step 2 restores from the host.

Model: the real SharedBlockPool, PrefixCache and choose_lane (prefer_empty, as the shared-pool backend), the host fake
PooledOps of test_n54_idle_lanes (a lane's device rows are poisoned when the pool takes it back), every size divided by
SCALE (blocks of 2048 / SCALE rows, the 524,288-row pool, prompt lengths of the soak's prompts file); vLLM admits a
waiting request when the running requests' tokens plus its prompt fit its account (pool less 2,558 rows per stream).
Replies end in admission order (equal max_tokens with ignore_eos). Lanes are not packed here (the cards swap lanes to
keep them packed), so the checks name documents, not lane numbers.

Run 4 on the cards released d120k_b, then d120k_c + d100k (one prefill), then d250k, not the order this plan predicts:
the server followed its policy (the idle lane used longest ago, only while free < need), but this model has no time:
on the cards a reply gets one decode step per 8192-row prefill chunk, so d120k_c's and d100k's 600-token replies ran
through d250k's 31-chunk cold load and ended just before it. The soak client therefore checks the policy per release
(from the reason the release line logs), not an order of documents; test_run4_replay replays the cards' event order.
"""

from models.demos.blackhole.nc95.tests.test_n54_idle_lanes_no_device import PooledOps
from models.demos.blackhole.nc95.tests.test_prefix_cache_no_device import SEG, _toks
from models.demos.blackhole.nc95.tools import n38_soak_client as SC
from models.demos.blackhole.nc95.tools.nc95_vllm_core import choose_lane
from models.demos.blackhole.nc95.tt import prefix_cache as PC

SCALE = 64
POOL, LANE_ROWS, BS, SLACK = 524_288 // SCALE, 262_144 // SCALE, 2048 // SCALE, -(-2558 // SCALE)
# the soak's prompt lengths (validation/nc95-n38/soak/soak_prompts.json, run 3)
SIZES = {"d120k_a": 122_859, "d120k_b": 122_563, "d120k_c": 122_512, "d100k": 99_269, "d200k": 199_549,
         "d250k": 249_020}


class Model:
    def __init__(self):
        self.ops = PooledOps(4, 1 + POOL // BS, bs=BS, room=LANE_ROWS)
        self.cache = PC.PrefixCache(self.ops, 4, SEG, budget=1 << 40)
        self.ops.cache = self.cache
        self.docs = {d: _toks(n // SCALE, 500 + i) for i, (d, n) in enumerate(SIZES.items())}
        self.running = {}  # doc -> (lane, prompt, gen)
        self.free = [0, 1, 2, 3]
        self.log = []  # (event, doc, lane, mode)
        self.owner = {}  # lane -> the document its history holds

    def start(self, doc, prompt=None, on=None):
        """on: the document whose idle lane the prompt takes (the cards' packing swaps decide which idle history sits
        on the lowest free lane; this model does not pack)"""
        prompt = prompt or self.docs[doc]
        if on is not None:
            lane = next(l for l, d in self.owner.items() if d == on)
            assert lane in self.free and choose_lane(self.cache, prompt, [lane], True, prefer_empty=True) == lane
        else:
            lane = choose_lane(self.cache, prompt, self.free, True, prefer_empty=True)
        self.free.remove(lane)
        if lane in self.ops.pool.lanes:
            self.ops.pool.set_busy(lane)
        n0 = len(self.ops.released)
        t0, _, d = self.cache.prefill(lane, prompt, mtp=True)
        for l, rows in self.ops.released[n0:]:
            self.log.append(("release", self.owner.get(l), l, rows))
            self.owner.pop(l, None)
        self.owner[lane] = doc
        self.running[doc] = (lane, prompt, [t0])
        self.log.append(("start", doc, lane, d.mode))
        return lane, d

    def finish(self, doc, n_new):
        lane, prompt, gen = self.running.pop(doc)
        gen += [5000 + (len(prompt) + i) % 900 for i in range(n_new - 1)]
        v = None
        for i in range(1, len(gen), 3):
            v = self.ops.decode(lane, gen[i: i + 3])
        self.cache.end_turn(lane, gen, gen, v)
        self.ops.pool.set_idle(lane)
        self.free.append(lane)
        self.free.sort()

    def account_ok(self, doc):
        used = sum(len(p) + len(g) for _, p, g in self.running.values())
        return used + len(self.docs[doc]) <= POOL - 4 * SLACK


def _traffic(m):
    """the traffic phase served every document once and its lanes moved on to short chats (the documents' points are
    host images: every PRESS prompt restores from the host, as on the cards in run 3)"""
    for doc in ("d200k", "d120k_a", "d120k_b", "d100k", "d120k_c"):
        m.start(doc)
        m.finish(doc, 3)
    for i in range(4):
        m.start(f"short{i}", _toks(40, 900 + i))
    for i in range(4):
        m.finish(f"short{i}", 3)
    m.log.clear()


def _plan():
    m = Model()
    _traffic(m)
    press = [e["prompt"] for e in SC.PRESS]
    for doc in press:
        m.start(doc)
    assert not m.account_ok(SC.PRESS_WAIT["prompt"]), "PRESS_WAIT must wait for the account"
    reply = max(1, SC.PRESS[0]["max"] // SCALE)
    assert all(e["max"] == SC.PRESS[0]["max"] and (e.get("body") or {}).get("ignore_eos") for e in SC.PRESS)
    m.finish(press[0], reply)
    assert not m.account_ok(SC.PRESS_WAIT["prompt"]), "PRESS_WAIT must still wait with one PRESS reply ended"
    m.finish(press[1], reply)
    assert m.account_ok(SC.PRESS_WAIT["prompt"])
    m.start(SC.PRESS_WAIT["prompt"])
    m.finish(SC.PRESS_WAIT["prompt"], 1)
    m.finish(press[2], reply)
    m.finish(press[3], reply)
    m.start(SC.DRAIN["prompt"])
    m.finish(SC.DRAIN["prompt"], 1)
    # (the client names the released document from the release line's rows, checked at real sizes below; here the
    # model's own record of each lane's document)
    tgt = next((doc for e, doc, _, _ in m.log if e == "release" and doc in press), None)
    if tgt is None:
        return m, press, tgt, None
    _, d = m.start("follow", m.docs[tgt])
    return m, press, tgt, d


def test_run4_press_plan_forces_idle_releases_in_the_expected_order():
    m, press, tgt, d = _plan()
    rel = [doc for e, doc, _, _ in m.log if e == "release"]
    starts = [(doc, lane) for e, doc, lane, _ in m.log if e == "start"]
    lanes = dict(starts)
    # the four PRESS documents on four lanes at once
    assert len({lanes[p] for p in press}) == 4, starts
    # PRESS_WAIT takes over the lowest free lane of the two ended ones and releases the other; DRAIN goes to the emptied
    # lane and releases PRESS_WAIT's (idle the longest: it ended before the later two PRESS replies)
    assert rel[0] in press[:2] and lanes[SC.PRESS_WAIT["prompt"]] in (lanes[press[0]], lanes[press[1]]), (rel, starts)
    assert lanes[SC.DRAIN["prompt"]] == lanes[rel[0]], (rel, starts)
    assert rel[:2] == [rel[0], SC.PRESS_WAIT["prompt"]], rel
    assert len(rel) >= SC.MIN_RELEASES
    assert rel[2:] == [press[2]], rel  # (the follow-up itself takes back the next idle lane: reported, not a rule)
    # (the client maps a release's rows to its document: at this scale the 120k documents are a few rows apart, so the
    # mapping is checked at real sizes below)
    # the follow-up on the document released first: from the host
    assert tgt == rel[0] and d.mode == "host" and d.start > 0
    assert m.ops.pool.stats["dry"] == 0 and m.ops.pool.stats["sync_spill"] == 0
    m.ops.pool.check()


def test_run3_press_plan_released_nothing():
    """run 3's plan (40-token replies, d200k waiting, d250k drain) on the same model: replies end before the next
    prompt, the drain takes over the biggest idle lane, no idle lane is taken back (as on the cards)"""
    m = Model()
    _traffic(m)
    for doc in ("d120k_a", "d120k_b", "d100k", "d120k_c", "d200k"):  # one after another (each ended in ~1 s)
        m.start(doc)
        m.finish(doc, 1)
    m.start("d250k")
    assert [mode for e, _, _, mode in m.log if e == "start"] == ["host"] * 5 + ["cold"], m.log
    assert not [e for e in m.log if e[0] == "release"], m.log


def test_release_rows_name_the_documents_at_real_sizes():
    """the client's rows -> document mapping (release_doc) at the soak's real prompt lengths: a lane's deepest point is
    the prompt end (P) or the turn end (P + max tokens with ignore_eos, the last one pending: P + max - 1); every
    candidate is far from every other document's"""
    docs = {e["prompt"]: (SIZES[e["prompt"]], e["max"]) for e in SC.PRESS}
    docs[SC.PRESS_WAIT["prompt"]] = (SIZES[SC.PRESS_WAIT["prompt"]], SC.PRESS_WAIT["max"])
    cands = [(d, r) for d, (P, mx) in docs.items() for r in (P, P + mx - 1, P + mx)]
    for d, r in cands:
        assert SC.release_doc([{"rows": r}], docs) == [d], (d, r)
    assert SC.release_doc([{"rows": 5}], docs) == [None]


def test_run4_replay_releases_as_the_cards_did():
    """run 4's order of events on the cards (client end times): the four PRESS documents from the host; d120k_b ends,
    then d120k_a; d250k (cold) is admitted on a's lane (as on the cards) and takes back the other idle lane (b's); d120k_c, d100k, d250k end
    in that order (c's and d100k's replies ran through d250k's chunked load); the drain d200k (host) takes back c's and
    d100k's lanes (oldest first, the second because the first was not enough); the follow-up on d120k_b (host) takes
    back d250k's lane. Same documents, same order as the cards' release lines."""
    m = Model()
    _traffic(m)
    for doc in ("d120k_b", "d120k_a", "d120k_c", "d100k"):
        m.start(doc)
    reply = max(1, SC.PRESS[0]["max"] // SCALE)
    m.finish("d120k_b", reply)
    m.finish("d120k_a", reply)
    assert m.account_ok("d250k")
    m.start("d250k", on="d120k_a")  # (the cards: a's history on the lowest free lane after packing; d250k has no
    # cached start, so any free lane ties)
    m.finish("d120k_c", reply)
    m.finish("d100k", reply)
    m.finish("d250k", 1)
    m.start("d200k")
    m.finish("d200k", 1)
    m.start("follow", m.docs["d120k_b"])
    rel = [doc for e, doc, _, _ in m.log if e == "release"]
    assert rel == ["d120k_b", "d120k_c", "d100k", "d250k"], m.log
    modes = {doc: mode for e, doc, _, mode in m.log if e == "start"}
    assert modes["d250k"] == "cold" and modes["d200k"] == "host" and modes["follow"] == "host", modes
    assert m.ops.pool.stats["dry"] == 0 and m.ops.pool.stats["sync_spill"] == 0
    m.ops.pool.check()
