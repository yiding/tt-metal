# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Images in the server, without a device (tt/image_ids, tools/nc95_vllm_vision, and their way through the adapter).

  - identity: two images never share a prefix key, whatever their digests or names have in common; the same image does;
    text keeps the keys it had; an id that doesn't fit is refused;
  - rows: the real adapter, backend, PrefixCache and NC95Device._prefill_fixed over the host fakes of the prefix cache and
    SP1 tests, with an embed() that notes every row the target and the drafter are given: a pass or a chunk that ends at
    any place in or beside an image gives the rows of the whole prompt;
  - the encoder runs only for images that the cached prefix doesn't cover; a cold retry, a failed copy, a preempted or
    cancelled prompt and a failed encoder leave nothing wrong behind;
  - the encoder's way to the CPU, and the request guard."""

from __future__ import annotations

import hashlib
import logging
from types import SimpleNamespace

import numpy as np
import pytest
import torch

nv = pytest.importorskip("models.demos.blackhole.nc95.tools.nc95_vllm")
from models.demos.blackhole.nc95.tests import test_n54_chunked_prefill_no_device as N54  # noqa: E402
from models.demos.blackhole.nc95.tests import test_sp1_prefill_join_no_device as SP1  # noqa: E402
from models.demos.blackhole.nc95.tests.test_prefix_cache_no_device import ROOM, SEG, _t0, _toks  # noqa: E402
from models.demos.blackhole.nc95.tools import nc95_vllm_core as core  # noqa: E402
from models.demos.blackhole.nc95.tools import nc95_vllm_guard as guard  # noqa: E402
from models.demos.blackhole.nc95.tools import nc95_vision_host as VH  # noqa: E402
from models.demos.blackhole.nc95.tools import nc95_vllm_vision as V  # noqa: E402
from models.demos.blackhole.nc95.tt import image_ids as IM  # noqa: E402
from models.demos.blackhole.nc95.tt import model as M  # noqa: E402
from models.demos.blackhole.nc95.tt import prefix as PX  # noqa: E402
from models.demos.blackhole.nc95.tt import prefix_cache as PC  # noqa: E402

DIM = 4
TABLE = torch.arange(1, 40001).float().view(-1, 1).repeat(1, DIM).contiguous()  # row t: t + 1 (never 0: 0 = no row)


def picture(salt: int, rows: int = 2, cols: int = 3) -> torch.Tensor:
    """as our processor hands it over: fp32's bits as int32"""
    x = torch.full((3, 28 * rows, 28 * cols), float(salt)) + torch.arange(28 * cols).float() / 1000
    return x.view(torch.int32)


def rows_of(x: torch.Tensor) -> torch.Tensor:
    """what the fake encoder makes of an image: values of its content and the place, below 0"""
    x = x.view(torch.float32) if x.dtype == torch.int32 else x  # a test's own picture
    n = (x.shape[1] // 28) * (x.shape[2] // 28)
    p = torch.arange(n).float().view(-1, 1)
    return -(x.double().sum().float() + p * torch.tensor([1.0, 3.0, 5.0, 7.0]))


class Encoder:
    device = "cpu"

    def __init__(self):
        self.calls, self.fail = 0, 0

    def encode(self, digest, image):
        self.calls += 1
        if self.fail:
            self.fail -= 1
            raise RuntimeError("out of memory")
        assert image.dtype == torch.float32, "the encoder is given pixels, not their bits"
        return rows_of(image)

    def stats(self):
        return {"calls": self.calls}


# ------------------------------------------------------------------------------------------------------- identity
def test_an_id_holds_the_number_and_the_place():
    ids = IM.place_ids(5, 3025)
    assert ids[0] == (1 << 62) + (5 << 14) and ids[-1] == ids[0] + 3024
    top = IM.place_ids((1 << 48) - 1, IM.MAX_PLACES)[-1]
    assert top == (1 << 63) - 1  # still a signed 64-bit id
    for bad in ((0, 4), (1 << 48, 4), (1, 0), (1, IM.MAX_PLACES + 1)):
        with pytest.raises(ValueError):
            IM.place_ids(*bad)


def test_digests_with_the_same_first_48_bits_get_different_numbers():
    n = IM.ImageNumbers()
    a, b = b"\x01" * 6 + b"\x02" * 26, b"\x01" * 6 + b"\x03" * 26
    assert n.number(a) != n.number(b) and n.number(a) == n.number(a)


def test_a_dropped_image_gets_a_new_number_and_no_number_is_used_twice():
    n = IM.ImageNumbers(limit=2)
    d = [bytes([i]) * 32 for i in range(4)]
    first = [n.number(x) for x in d]
    assert len(n.table) == 2 and n.number(d[3]) == first[3]
    assert n.number(d[0]) not in first
    n.next = 1 << 48
    with pytest.raises(IM.ImageRowsError):
        n.number(b"new")


def test_the_digest_covers_pixels_shape_and_dtype():
    x = torch.arange(24).float().view(2, 3, 4)
    y = x.clone()
    y[1, 2, 3] += 1e-5
    all_ = [x, y, x.view(2, 4, 3), x.view(4, 3, 2), x.double(), x.to(torch.bfloat16)]
    assert len({IM.image_digest(t) for t in all_}) == len(all_)
    assert IM.image_digest(x) == IM.image_digest(x.clone()) and len(IM.image_digest(x)) == 32
    part = torch.cat([x, x])[:2]
    assert IM.image_digest(part) == IM.image_digest(x)
    turned = x.permute(2, 1, 0)  # not contiguous
    assert IM.image_digest(turned) == IM.image_digest(turned.contiguous()) != IM.image_digest(x)


def test_text_keeps_its_keys_and_an_image_changes_them():
    t = _toks(300, 1)
    old = hashlib.blake2b(b"prev", digest_size=16)
    old.update(np.asarray(t[10:200], dtype="<u4").tobytes())
    assert PX.chain_hash(t, 200, b"prev", 10) == old.digest()
    assert PX.chain_hash(np.asarray(t), 200, b"prev", 10) == old.digest()
    a, b = [t[:50] + IM.place_ids(n, 6) + t[50:] for n in (1, 2)]
    ka, kb = PX.ChainKeys(a, 128), PX.ChainKeys(b, 128)
    assert ka.key(50) == kb.key(50) and ka.key(51) != kb.key(51) and ka.key(300) != kb.key(300)
    assert PC.PromptKeys(a, 128).key(300) == ka.key(300) and PC.PromptKeys(a, 128).tokens == a


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_the_cast_as_it_was_would_have_shared_them():
    """what the refusal is for: the same low 32 bits"""
    a, b = [IM.place_ids(n, 6) for n in (1, 1 + (1 << 20))]
    cut = [np.asarray(np.asarray(x), dtype="<u4").tobytes() for x in (a, b)]
    assert cut[0] == cut[1] and PX.chain_hash(a, 6) != PX.chain_hash(b, 6)


@pytest.mark.parametrize("bad", [-1, 1 << 32, (1 << 62) - 1, 1 << 63, 1.5, True])
def test_an_id_that_does_not_fit_is_refused(bad):
    if bad is True:
        t = np.array([True, False])
    else:
        t = [5, bad, 7]
    with pytest.raises(ValueError):
        PX.chain_hash(t, len(t))
    with pytest.raises(ValueError):
        PC.PromptKeys(t, 128)


# ------------------------------------------------------------------------------------------------ rows on the way
class RowOps(SP1.GroupOps):
    """The prefix cache's host fake, whose passes also go through NC95Device._prefill_fixed: `target` / `drafter` note
    the row that embed() gave for every position of the prompt that ran last on a lane."""

    def __init__(self, lanes):
        super().__init__(lanes)
        self.target, self.drafter = [{} for _ in range(lanes)], [{} for _ in range(lanes)]
        self.fail_cached = 0
        self.m = m = object.__new__(M.NC95Device)
        m.masks, m.max_ctx, m.emb = {}, ROOM, TABLE
        m.embed = lambda tokens: IM.embed_rows(m.emb, tokens, getattr(m, "images", None))
        m.pass_pos = lambda a, n, F, seg, front=0, slot=0: (a, front, n, F)
        m.can_join, m.group_fits = (lambda: True), (lambda rows, seg: rows <= seg)
        m.kv_busy = lambda st: None
        m.take_g_last = lambda st: self.kept[st["lane"]]
        m.emb_dev = m.serving = None

    def _note(self, into, x, pos):
        a, f, n, F = pos
        assert x.shape == (F, DIM)
        pads = torch.cat([x[:f], x[n:]])
        assert torch.equal(pads, TABLE[M.PAD_TOKEN].expand_as(pads)), "a padding row carries something else"
        for i in range(f, n):
            into[a + i] = x[i]

    def prefill(self, lane, tokens, mtp, params, hook, stop=None):
        start = self.st[lane]["pos"]
        if self.fail_cached and start > 0:
            self.fail_cached -= 1
            raise RuntimeError("TT_THROW: program cache miss")
        passes = M.chunk_passes(len(tokens), start, self.seg, self.room, stop)
        m = self.m
        m.forward_x = lambda x, st, pos, own_x=False: self._note(self.target[lane], x, pos)
        m.mtp_x = lambda e, h, st, pos, own_e=False: self._note(self.drafter[lane], e, pos)
        m._first_token = lambda h, row, st, params, P: _t0(tokens)
        if passes:
            m._prefill_fixed(tokens, {"pos": start}, self.seg, mtp, params, None, passes)
        t0, _ = N54.ChunkOps.prefill(self, lane, tokens, mtp, params, hook, stop=stop)
        return t0, None if t0 is None else ("g", lane)

    def mtp_row(self, lane, j, token, hidden):
        super().mtp_row(lane, j, token, hidden)
        self.drafter[lane][j] = self.m.embed([token])[0]


@pytest.fixture
def served(monkeypatch):
    from models.demos.blackhole.nc95.tt.fused import row_pick

    monkeypatch.setattr(M.ttnn, "deallocate", lambda *a: None)
    monkeypatch.setattr(row_pick, "run", lambda g, row: "g")
    monkeypatch.setattr(core.logger, "propagate", True)

    def make(join=False, tokens=1000):
        monkeypatch.setattr(SP1, "cache_of", lambda **kw: (lambda o: (o, PC.PrefixCache(o, 4, SEG, budget=1 << 40)))(RowOps(4)))
        ops, cache, be, m = SP1.adapter(monkeypatch, join=join, tokens=tokens)
        kept = {k: getattr(be.m, k) for k in ("cache_rows",)}
        be.m = ops.m
        be.m.__dict__.update(kept)
        enc = Encoder()
        m.vision = be.vision = V.VisionInputs(enc)
        return SimpleNamespace(ops=ops, cache=cache, be=be, m=m, enc=enc)

    return make


def compose(*parts):
    """text lists and pictures -> (the prompt as vLLM has it, its images, offsets, lengths, the rows it must get)"""
    ids, images, offs, lens, rows = [], [], [], [], []
    for p in parts:
        if isinstance(p, torch.Tensor):
            r, c = p.shape[1] // 28, p.shape[2] // 28
            run = V.expected_places(r, c)
            offs.append(len(ids))
            lens.append(len(run))
            images.append(p)
            own = iter(rows_of(p))
            rows += [next(own) if t == V.IMG else TABLE[t] for t in run]
        else:
            run = list(p)
            rows += [TABLE[t] for t in run]
        ids += run
    return SimpleNamespace(ids=ids, images=images, offs=offs, lens=lens, rows=rows)


def run(s, prompts, slots=(0,), start=0, end=None, names=None):
    n, P = len(prompts), [len(p.ids) for p in prompts]
    tokens = torch.zeros(n, max(P), dtype=torch.int32)
    for i, p in enumerate(prompts):
        tokens[i, : P[i]] = torch.tensor(p.ids)
    sp = SimpleNamespace(temperature=[0.0] * n, top_k=[1] * n, top_p=[1.0] * n, min_p=[0.0] * n, seed=[-1] * n,
                         presence_penalty=[0.0] * n, frequency_penalty=[0.0] * n, repetition_penalty=[1.0] * n,
                         enable_log_probs=[False] * n)
    per = lambda f: [f(p) if p.images else None for p in prompts]  # noqa: E731
    return s.m.prefill_forward(
        tokens=tokens, prompt_lens=P if end is None else [end], sequence_lens=P, start_pos=[start] * n,
        sampling_params=sp, empty_slots=list(slots), pixel_values=per(lambda p: [None] * len(p.images)),
        image_grid_thw=per(lambda p: [None] * len(p.images)), images=per(lambda p: list(p.images)),
        mm_placeholder_offsets=per(lambda p: p.offs), mm_placeholder_lengths=per(lambda p: p.lens),
        mm_identifiers=per(lambda p: names or ["x"] * len(p.images)))[:, 0].tolist()


def check(s, slot, p, start=None):
    """every row the prompt's passes got is the row of the whole prompt, on the target and one further on the drafter"""
    lane = s.m.slot_lane[slot]
    P, d = len(p.ids), s.cache.last_decision
    start = d.start if start is None else start
    t0 = s.m.reqs[lane].toks[0]
    for i in range(start, P):
        assert torch.equal(s.ops.target[lane][i], p.rows[i]), ("target row", i, start)
        want = p.rows[i + 1] if i + 1 < P else TABLE[t0]
        assert torch.equal(s.ops.drafter[lane][i], want), ("drafter row", i, start)
    assert s.be._image_rows().late == 0 and s.be._image_rows().live == {}, "rows made in the middle, or kept"


def finish(s, slot):
    s.m.release_request(slot)


def test_a_border_at_every_place_gives_the_rows_of_the_whole_prompt(served):
    """a pass (SEG rows) or vLLM's chunk that ends at each place in and beside two images"""
    a, b = picture(1), picture(2, 3, 2)
    for shift in range(SEG - 22, SEG + 3):
        p = compose(_toks(shift, 5), a, _toks(3, 6), b, _toks(150, 7))
        for stop in [None, SEG, *range(shift - 1, shift + 22), 2 * SEG]:
            s = served()
            if stop is not None and stop < len(p.ids):
                run(s, [p], end=stop)
                run(s, [p], start=stop)
            else:
                run(s, [p])
            check(s, 0, p, 0)
            assert s.enc.calls == 2


def test_an_image_at_either_end_of_the_prompt(served):
    for p in (compose(picture(1), _toks(9, 1)), compose(_toks(SEG - 8, 1), picture(1)), compose(picture(1, 12, 12))):
        s = served()
        run(s, [p])
        check(s, 0, p, 0)


def test_images_that_differ_never_share_a_prefix_and_the_same_one_does(served):
    s = served()
    head, tail = _toks(100, 1), _toks(200, 2)
    one, two = compose(head, picture(1), tail), compose(head, picture(2), tail)
    assert one.ids == two.ids  # vLLM's tokens don't tell them apart
    first = run(s, [one])
    finish(s, 0)
    second = run(s, [two])  # the same name, too ("uuid")
    assert s.cache.last_decision.start <= 100 and s.enc.calls == 2
    check(s, 0, two)
    finish(s, 0)
    again = compose(head, picture(1), tail + _toks(5, 3))  # another tensor, the same pixels
    run(s, [again], names=["another name"])
    assert s.cache.last_decision.start == len(one.ids) and s.enc.calls == 2
    check(s, 0, again)
    assert first != second


def test_images_whose_digests_share_48_bits_do_not_share_a_prefix(served, monkeypatch):
    real = IM.image_digest
    monkeypatch.setattr(V, "image_digest", lambda x: b"\0" * 6 + real(x)[6:])
    test_images_that_differ_never_share_a_prefix_and_the_same_one_does(served)


def test_a_second_turn_needs_no_encoder(served):
    s = served()
    p = compose(_toks(100, 1), picture(1), _toks(60, 2))
    t0 = run(s, [p])[0]
    finish(s, 0)
    q = compose(_toks(100, 1), picture(1), _toks(60, 2) + [t0] + _toks(40, 3))
    run(s, [q])
    assert s.cache.last_decision.start >= len(p.ids) and s.enc.calls == 1
    check(s, 0, q)
    finish(s, 0)
    r = compose(_toks(100, 1), picture(1), _toks(60, 2) + [t0] + _toks(40, 3), picture(2), _toks(4, 4))
    run(s, [r])
    assert s.cache.last_decision.start > len(p.ids) and s.enc.calls == 2  # the new image only
    check(s, 0, r)


def test_a_start_inside_an_image_encodes_it_again_and_one_behind_it_does_not(served):
    a = picture(1, 12, 12)  # 156 tokens: the grid point 128 lies inside
    s = served()
    p = compose(_toks(20, 1), a, _toks(10, 2))
    run(s, [p])
    finish(s, 0)
    q = compose(_toks(20, 1), a, _toks(3, 9))
    run(s, [q])
    assert s.cache.last_decision.start == SEG and s.enc.calls == 2
    check(s, 0, q)


@pytest.mark.parametrize("last", range(SEG - 4, SEG + 4))
def test_a_start_near_the_last_place_of_an_image(served, last):
    s = served()
    a = picture(1)  # 8 tokens, the last place is the 7th
    run(s, [compose(_toks(last - 6, 1), a, _toks(30, 2))])
    finish(s, 0)
    q = compose(_toks(last - 6, 1), a, _toks(30, 2)[:5] + _toks(9, 3))
    run(s, [q])
    start = s.cache.last_decision.start
    assert start == SEG and s.enc.calls == (2 if last >= start else 1)
    check(s, 0, q)


def test_the_drafters_row_before_the_start_takes_an_image_place(served):
    """a prompt that ended where an image now begins: the drafter's row start - 1 is made again with that place"""
    s = served()
    head = _toks(50, 1)
    run(s, [compose(head)])
    finish(s, 0)
    p = compose(head, picture(1), _toks(5, 2))
    run(s, [p], slots=(1,))
    d = s.cache.last_decision
    lane = s.m.slot_lane[1]
    assert d.start == 50 and any(c[0] == "mtp_row" for c in s.ops.calls) == (d.drafter == "rewrite")
    if d.drafter == "rewrite":
        assert torch.equal(s.ops.drafter[lane][49], p.rows[50])
    check(s, 1, p)


def test_the_kept_hidden_rewrites_the_drafters_row_with_the_images_first_row(served):
    s = served()
    head = _toks(50, 1)
    s.cache.prefill(0, head, mtp=True)
    s.cache.prefill(0, _toks(300, 9), mtp=True)  # the lane goes to another history: the point of `head` to the host
    p = compose(head, picture(1), _toks(5, 2))
    run(s, [p])
    assert (s.cache.last_decision.mode, s.cache.last_decision.drafter, s.cache.last_decision.start) == ("host", "rewrite", 50)
    assert torch.equal(s.ops.drafter[s.m.slot_lane[0]][49], p.rows[50])
    check(s, 0, p)


def test_a_cold_retry_makes_the_images_before_the_cached_start(served):
    s = served()
    p = compose(_toks(100, 1), picture(1), _toks(60, 2))
    run(s, [p])
    finish(s, 0)
    q = compose(_toks(100, 1), picture(1), _toks(60, 2), picture(2), _toks(7, 3))
    s.ops.fail_cached = 1
    run(s, [q])
    assert s.be.stats["prefill_retries"] == 1 and s.enc.calls == 3
    check(s, 0, q, 0)


def test_a_copy_that_does_not_fit_makes_the_images_from_the_start(served, monkeypatch):
    s = served()
    p = compose(_toks(100, 1), picture(1), _toks(60, 2))
    run(s, [p])  # slot 0 goes on: its rows stay on its lane
    monkeypatch.setattr(s.cache, "_copy_out", lambda src, e: False)
    q = compose(_toks(100, 1), picture(1), _toks(60, 2) + _toks(7, 3))
    run(s, [q], slots=(1,))
    assert s.cache.last_decision.info.get("copy_failed") and s.enc.calls == 2
    check(s, 1, q, 0)


@pytest.mark.parametrize("cache_on", [True, False])
def test_a_preempted_and_a_cancelled_prompt(served, cache_on):
    s = served()
    if not cache_on:
        pytest.importorskip("ttnn")
        s.be.cache, s.be.cache_mode = None, "off"
        s.be.m.reset_state = lambda st: s.ops.reset(st["lane"])
        s.be.m.prefill = lambda prompt, st, seg, mtp, params, stop: s.ops.prefill(st["lane"], prompt, mtp, params, None, stop)
    p = compose(_toks(100, 1), picture(1, 5, 9), _toks(300, 2), picture(2), _toks(9, 3))
    run(s, [p], end=2 * SEG)
    assert s.enc.calls == 1  # the second image isn't reached yet
    run(s, [p], end=2 * SEG)  # from 0 again: preempted
    run(s, [p], start=2 * SEG)
    lane = s.m.slot_lane[0]
    for i in range(len(p.ids)):
        assert torch.equal(s.ops.target[lane][i], p.rows[i])
    finish(s, 0)
    run(s, [p], slots=(1,), end=SEG)
    s.m.release_request(1)  # cancelled
    assert s.m.partial is None and not s.be.loading and s.be._image_rows().live == {}
    q = compose(_toks(100, 1), picture(3, 5, 9), _toks(30, 2))  # another picture at the same places
    run(s, [q], slots=(2,))
    lane = s.m.slot_lane[2]
    start = s.cache.last_decision.start if cache_on else 0
    assert start <= 100
    for i in range(start, len(q.ids)):
        assert torch.equal(s.ops.target[lane][i], q.rows[i])


def test_the_chunks_of_a_prompt_hash_and_encode_an_image_once(served, monkeypatch):
    s = served()
    n = []
    real = IM.image_digest
    monkeypatch.setattr(V, "image_digest", lambda x: n.append(1) or real(x))
    p = compose(_toks(100, 1), picture(1, 5, 9), _toks(600, 2))
    for a in range(0, 5 * SEG, SEG):
        run(s, [p], start=a, end=a + SEG)
    run(s, [p], start=5 * SEG)
    check(s, 0, p, 0)
    assert len(n) == 1 and s.enc.calls == 1
    s2 = served()  # a chunk that brings other pixels isn't the same prompt
    run(s2, [p], end=SEG)
    p.images[0] = picture(8, 5, 9)
    with pytest.raises(core.NC95VLLMError, match="other tokens"):
        run(s2, [p], start=SEG)


@pytest.mark.parametrize("when", ["whole", "first chunk", "later chunk"])
def test_a_failed_encoder_leaves_nothing_behind(served, when):
    s = served()
    old = compose(_toks(300, 8))
    run(s, [old], slots=(3,))
    finish(s, 3)
    points = set(s.cache.store.entries)
    p = compose(_toks(200, 1), picture(1, 5, 9), _toks(300, 2))
    if when == "later chunk":
        run(s, [p], end=SEG)
        points = set(s.cache.store.entries)
    before = [list(st["kv"]) for st in s.ops.st]
    s.enc.fail = 1
    with pytest.raises(IM.ImageRowsError, match="out of memory"):
        run(s, [p], start=SEG if when == "later chunk" else 0, end=2 * SEG if "chunk" in when else None)
    assert s.m.partial is None and not s.be.loading and not s.cache.partial and s.m.slot_lane == [None] * 4
    assert s.be.stats["prefill_retries"] == 0 and s.be._image_rows().live == {}
    assert [list(st["kv"]) for st in s.ops.st] == before and points <= set(s.cache.store.entries)
    run(s, [p])  # the next try is served, from what is there
    assert s.cache.last_decision.start == (SEG if when == "later chunk" else 0)
    check(s, 0, p)


def test_a_failed_encoder_behind_a_cached_start_is_not_a_failed_prefix(served):
    s = served()
    old = compose(_toks(300, 8))
    run(s, [old])
    finish(s, 0)
    points, kv = set(s.cache.store.entries), list(s.ops.st[0]["kv"])
    p = compose(_toks(300, 8), picture(1), _toks(9, 2))
    s.enc.fail = 1
    with pytest.raises(IM.ImageRowsError):
        run(s, [p])
    assert s.be.stats["prefill_retries"] == 0 and s.enc.calls == 1
    assert set(s.cache.store.entries) == points and s.ops.st[0]["kv"] == kv
    run(s, [p])
    assert s.cache.last_decision.start == 300
    check(s, 0, p)


def test_joined_prompts_with_and_without_images(served):
    s = served(join=True)
    ps = [compose(_toks(20, 1)), compose(_toks(5, 2), picture(1), _toks(9, 3)), compose(_toks(5, 2), picture(2), _toks(9, 3))]
    run(s, ps, slots=(0, 1, 2))
    assert SP1.groups(s.ops) and s.m.counters["prefill_joined"] == 3 and s.enc.calls == 2
    for slot, p in enumerate(ps):
        check(s, slot, p, 0)


def test_a_picture_twice_in_one_prompt(served):
    a = picture(1)
    s = served()
    p = compose(_toks(20, 1), a, _toks(400, 2), a.clone(), _toks(9, 3))  # whole
    run(s, [p])
    check(s, 0, p, 0)
    assert s.enc.calls == 1
    s = served()  # in chunks: the first one stands in the first chunk, the second in a later one
    p, end = compose(_toks(20, 1), a, _toks(400, 2), a.clone(), _toks(9, 3)), SEG
    run(s, [p], end=end)
    assert s.enc.calls == 1 and s.be._image_rows().late == 0
    while end < len(p.ids):
        start, end = end, min(end + SEG, len(p.ids))
        run(s, [p], start=start, end=end)
    check(s, 0, p, 0)
    assert s.enc.calls == 1


def test_a_picture_twice_whose_first_place_is_cached(served):
    s, a = served(), picture(1)
    first = compose(_toks(20, 1), a, _toks(60, 2))
    run(s, [first])
    t0 = s.m.reqs[s.m.slot_lane[0]].toks[0]
    finish(s, 0)
    p = compose(_toks(20, 1), a, _toks(60, 2) + [t0] + _toks(40, 3), a.clone(), _toks(9, 4))
    run(s, [p])
    assert s.cache.last_decision.start >= len(first.ids) and s.enc.calls == 2
    check(s, 0, p)


@pytest.mark.parametrize("gone", [False, True])
def test_the_same_picture_in_two_joined_prompts(served, gone):
    """gone: both start behind the picture, and the cached points go between the look at them and the setup: nothing was made
    before the group, each prompt asks for its own"""
    s, a = served(join=True), picture(1)
    first = compose(_toks(5, 2), a, _toks(9, 3))
    run(s, [first])
    finish(s, 0)
    ps = [compose(_toks(5, 2), a, _toks(9, 3) + _toks(4, 5)), compose(_toks(5, 2), a.clone(), _toks(9, 3) + _toks(6, 7)) if gone
          else compose(_toks(25, 4), a.clone(), _toks(7, 6))]
    real = s.be._group_section

    def section(*x):
        if gone:
            assert s.enc.calls == 1
            s.cache.store.entries.clear()
            s.cache.lanes = [None] * 4
        return real(*x)

    s.be._group_section = section
    run(s, ps, slots=(0, 1))
    assert SP1.groups(s.ops) and "group_failures" not in s.be.stats
    assert s.be._image_rows().late == 0
    for slot, p in enumerate(ps):
        lane = s.m.slot_lane[slot]
        for i in range(0 if gone or slot else len(first.ids), len(p.ids)):
            assert torch.equal(s.ops.target[lane][i], p.rows[i]), (slot, i)


def test_rows_are_found_with_whichever_of_the_same_pictures_has_them():
    one, two = (IM.PromptImages([IM.PromptImage(3, b"d", [k, k + 1], lambda: torch.ones(2, DIM))]) for k in (0, 5))
    for made in (one, two):
        im = IM.ImageRows()
        one.images[0].rows = two.images[0].rows = None
        with im.using(one, two):
            made.ready(0)
            assert IM.embed_rows(TABLE, IM.place_ids(3, 2), im).eq(1).all() and im.late == 0
        assert im.live == {}


def test_a_group_whose_cached_point_goes_meanwhile_makes_the_images_before_it(served):
    s = served(join=True)
    first = compose(_toks(5, 2), picture(1), _toks(9, 3))
    run(s, [first])
    finish(s, 0)
    ps = [compose(_toks(5, 2), picture(1), _toks(9, 3) + _toks(4, 5)), compose(_toks(25, 4))]
    real = s.be._group_section

    def evicted(*a):  # between the look at the cache and the setup
        assert s.enc.calls == 1
        s.cache.store.entries.clear()
        s.cache.lanes = [None] * 4
        return real(*a)

    s.be._group_section = evicted
    run(s, ps, slots=(0, 1))
    assert SP1.groups(s.ops) and "group_failures" not in s.be.stats and s.enc.calls == 2
    for slot, p in enumerate(ps):
        check(s, slot, p, 0)


def test_a_failed_group_with_images_is_prefilled_one_by_one(served):
    s = served(join=True)
    ps = [compose(_toks(5, 2), picture(1), _toks(9, 3)), compose(_toks(25, 4))]
    s.ops.fail = True
    run(s, ps, slots=(0, 1))
    assert s.be.stats["group_failures"] == 1
    for slot, p in enumerate(ps):
        check(s, slot, p, 0)


def test_a_failed_encoder_in_a_group_touches_no_lane(served):
    s = served(join=True)
    ps = [compose(_toks(20, 1)), compose(_toks(5, 2), picture(1), _toks(9, 3))]
    s.enc.fail = 1
    with pytest.raises(IM.ImageRowsError):
        run(s, ps, slots=(0, 1))
    assert not SP1.groups(s.ops) and s.m.slot_lane == [None] * 4 and "group_failures" not in s.be.stats
    run(s, ps, slots=(0, 1))
    check(s, 1, ps[1], 0)


def test_a_token_img_that_the_model_wrote_stays_text(served):
    s = served()
    p = compose(_toks(30, 1), picture(1), _toks(5, 2) + [10] + _toks(5, 3))
    run(s, [p])
    check(s, 0, p, 0)


def test_text_goes_the_way_it_went(served):
    """with images on, a text prompt reaches the backend without an image argument, and embed() doesn't look at images"""
    s = served()
    seen = []
    real = s.be.prefill
    s.be.prefill = lambda *a, **kw: seen.append(kw) or real(*a, **kw)
    p = compose(_toks(300, 1))
    run(s, [p])
    check(s, 0, p, 0)
    assert seen == [{}]
    assert torch.equal(IM.embed_rows(TABLE.to(torch.bfloat16), [3, 4], None), TABLE[[3, 4]].to(torch.bfloat16).float())


def test_an_adapter_without_images_refuses_them_as_before(served):
    s = served()
    s.m.vision = None
    run(s, [compose(_toks(30, 1))])
    with pytest.raises(core.NC95VLLMError, match=r"'images' is not served \(text only\)"):
        run(s, [compose(picture(1), _toks(5, 1))], slots=(1,))


def test_places_that_do_not_fit_are_refused(served):
    good = compose(_toks(30, 1), picture(1), _toks(5, 2))
    for change in ("offset", "length", "ids", "pixels", "missing"):
        s, p = served(), compose(_toks(30, 1), picture(1), _toks(5, 2))
        if change == "offset":
            p.offs[0] += 1
        elif change == "length":
            p.lens[0] -= 1
        elif change == "ids":
            p.ids[33] = 10
        elif change == "pixels":
            p.images[0] = picture(1, 3, 2)
        else:
            p.images[0] = None
        assert s.m.vision.prompt(good.ids, {"images": [good.images], "mm_placeholder_offsets": [good.offs],
                                            "mm_placeholder_lengths": [good.lens]}, 0, 1)[1] is not None
        with pytest.raises(ValueError):
            run(s, [p])
        assert s.enc.calls == 0


def test_a_place_without_its_image_or_past_its_rows_is_refused():
    im = IM.ImageRows()
    with pytest.raises(IM.ImageRowsError):
        IM.embed_rows(TABLE, IM.place_ids(3, 2), None)
    with pytest.raises(IM.ImageRowsError, match="isn't there"):
        IM.embed_rows(TABLE, IM.place_ids(3, 2), im)
    p = IM.PromptImages([IM.PromptImage(3, b"d", [0, 1], lambda: torch.ones(2, DIM))])
    with im.using(p):
        assert IM.embed_rows(TABLE, IM.place_ids(3, 2), im).eq(1).all() and im.late == 1
        with pytest.raises(IM.ImageRowsError, match="place 2"):
            IM.embed_rows(TABLE, IM.place_ids(3, 3), im)
        with pytest.raises(IM.ImageRowsError, match="two images"):
            with im.using(IM.PromptImages([IM.PromptImage(3, b"e", [0], lambda: None)])):
                pass
    with pytest.raises(IM.ImageRowsError, match="gave"):
        IM.PromptImage(1, b"d", [0, 1, 2], lambda: torch.ones(2, DIM)).load()


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_the_rows_keep_the_type_the_encoder_gives(dtype):
    x = (torch.arange(8).view(2, DIM) + 0.1).to(dtype)
    im = IM.ImageRows()
    p = IM.PromptImages([IM.PromptImage(3, b"d", [0, 1], lambda: x)])
    p.ready(0)
    with im.using(p):
        got = IM.embed_rows(TABLE.to(torch.bfloat16), IM.place_ids(3, 2), im)
    assert p.images[0].rows is x and got.dtype == torch.float32 and torch.equal(got, x.float())


# ------------------------------------------------------------------------------------------------------ the encoder
class Device:
    """NC95VisionEncoder's stand-in: fails from call `fails` on"""

    def __init__(self, setting, fails=99):
        self.device, self.fails, self.asked = "cuda" if setting in ("auto", "cuda") else "cpu", fails, []
        self.config = SimpleNamespace(cell=28, image_size=1540)

    def encode(self, key, image):
        self.asked.append((key, tuple(image.shape)))
        if len(self.asked) >= self.fails:
            raise VH.NC95VisionDeviceError(f"the image encoder failed on {self.device} (out of memory)")
        return torch.ones(image.shape[1] * image.shape[2] // 784, DIM)

    def stats(self):
        return {"device": self.device, "encoded": len(self.asked)}


def made(monkeypatch, **kw):
    out = []
    monkeypatch.setattr(V, "NC95VisionEncoder", lambda setting: out.append(Device(setting, **kw)) or out[-1])
    return out


@pytest.mark.parametrize("setting,device,side", [("auto", "cuda", 1540), ("cuda", "cuda", 1540), ("cpu", "cpu", 28)])
def test_the_encoder_is_loaded_and_asked_once_at_the_start(setting, device, side, monkeypatch, caplog):
    all_ = made(monkeypatch)
    with caplog.at_level(logging.INFO, logger="vllm.nc95"):
        e = V.open_encoder(setting)
    assert all_ == [e] and e.asked == [(None, (3, side, side))]  # on CUDA the largest: its memory is the server's from then on
    assert f"the encoder runs on {device} ({V.DEVICE_ENV}={setting}, ready in" in caplog.text


def test_a_device_that_fails_stops_the_start(monkeypatch):
    all_ = made(monkeypatch, fails=1)
    with pytest.raises(VH.NC95VisionDeviceError, match="failed on cuda"):
        V.open_encoder("auto")
    assert len(all_) == 1  # no other device is tried


def test_a_device_that_fails_later_is_not_replaced(monkeypatch):
    all_ = made(monkeypatch, fails=2)
    v = V.VisionInputs(V.open_encoder("auto"), grid=lambda x: (1, 1))
    _, images = v.prompt([5, 10, 13], {"images": [[picture(1, 1, 1)]], "mm_placeholder_offsets": [[1]], "mm_placeholder_lengths": [[2]]}, 0, 1)
    for _ in range(2):
        with pytest.raises(IM.ImageRowsError, match="failed on cuda"):
            images.ready(0)
    assert len(all_) == 1 and v.counters()["encoder"] == {"device": "cuda", "encoded": 3}


def test_the_setting():
    assert V.vision_setting({}) == "off" and V.vision_setting({V.DEVICE_ENV: " Auto "}) == "auto"
    with pytest.raises(ValueError):
        V.vision_setting({V.DEVICE_ENV: "gpu"})
    assert core.host_memory({V.DEVICE_ENV: "off"})["parts"] == core.host_memory({})["parts"]
    assert core.host_memory({V.DEVICE_ENV: "cpu"})["parts"]["images"] == core.IMAGE_HOST_BYTES


# -------------------------------------------------------------------------------------------------------- the guard
CONFIG = SimpleNamespace(model_config=SimpleNamespace(architectures=["NemoChonkForCausalLM"], hf_config=None))


def ask(p, **over):
    item = [{"images": SimpleNamespace(data=x)} if x is not None else None for x in p.images]
    d = {"prompt_token_ids": p.ids, "mm_kwargs": {"image": item}, "mm_hashes": {"image": ["h"] * len(item)},
         "mm_placeholders": {"image": [SimpleNamespace(offset=o, length=n) for o, n in zip(p.offs, p.lens)]}}
    if not p.images:
        d = {"prompt_token_ids": p.ids}
    d.update(over)
    return guard.frontend_request_refusal(CONFIG, d, SimpleNamespace())


@pytest.fixture
def images_on(monkeypatch):
    monkeypatch.setenv(V.DEVICE_ENV, "cpu")
    monkeypatch.setattr(V, "image_grid", lambda x: _grid(x))


def _grid(x):
    if x.ndim != 3 or x.shape[1] % 28 or x.shape[2] % 28 or max(x.shape) > 1540:
        raise V.NC95VisionError(f"image of {tuple(x.shape)}")
    return x.shape[1] // 28, x.shape[2] // 28


def test_pixels_come_as_the_bits_of_fp32(monkeypatch):
    x = torch.tensor([0.1, -0.0, 1e-40, 3.7]).repeat(3, 28, 7)
    assert torch.equal(V.pixels(x.view(torch.int32)).view(torch.int32), x.view(torch.int32))
    for bad in (x, x.bfloat16(), x.double(), x.view(torch.int32).long(), None):
        with pytest.raises(V.NC95VisionError, match="int32"):
            V.pixels(bad)
        with pytest.raises(V.NC95VisionError, match="int32"):
            V.image_grid(bad)
    monkeypatch.setenv(V.DEVICE_ENV, "cpu")
    p = compose(_toks(5, 1), picture(1), _toks(5, 2))
    assert ask(p) is None
    p.images[0] = V.pixels(p.images[0])
    assert "int32" in ask(p)


def test_the_server_takes_the_encoders_own_precision():
    e = V.NC95VisionEncoder("cpu")
    assert e.precision == "bf16" and e.round_rows


def test_the_guard_lets_images_pass(images_on):
    p = compose(_toks(5, 1), picture(1), picture(2, 1, 1), _toks(5, 2))
    assert ask(p) is None and ask(compose(_toks(5, 1))) is None
    p.images[0] = None  # vLLM's processor cache has it
    assert ask(p) is None


def test_the_guard_refuses_what_the_engine_would(images_on, monkeypatch):
    new = lambda: compose(_toks(5, 1), picture(1), _toks(5, 2))  # noqa: E731
    nan = new()
    nan.images[0].view(torch.float32)[0, 3, 3] = float("nan")
    size = new()
    size.images[0] = picture(1, 3, 2)
    odd = new()
    odd.images[0] = torch.zeros(3, 57, 84).int()
    short, moved, wrong, extra = new(), new(), new(), new()
    short.lens[0] -= 1
    moved.offs[0] += 1
    wrong.ids[8] = 10
    extra.ids.append(10)
    for p, text in ((nan, "finite"), (size, "don't fit"), (odd, "57"), (short, "places"), (moved, "places"), (wrong, "places"),
                    (extra, "without an image")):
        why = ask(p)
        assert why is not None and text in why, (text, why)
        assert why.startswith("the image input can't be served")
    assert "[IMG]" in ask(compose([1, 10, 4])) and "[AUDIO]" in ask(compose([1, 24, 4]))
    p = new()
    p.ids.append(24)
    assert "[AUDIO]" in ask(p)
    for kind in ("audio", "video"):
        why = ask(compose([1, 5]), mm_placeholders={kind: [SimpleNamespace(offset=0, length=1)]}, mm_kwargs={kind: [object()]})
        assert why.startswith(f"{kind} input is not served") and "text and images only" in why
    monkeypatch.setenv(V.DEVICE_ENV, "off")
    assert ask(new()).startswith("image input is not served") and "text only" in ask(new())
