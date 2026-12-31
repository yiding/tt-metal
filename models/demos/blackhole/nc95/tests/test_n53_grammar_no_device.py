# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N53 no-device tests: grammar masks (tt/grammar.py: rows, cap, slot cache, one recording per step), the masked law of a speculative
step on the host mirror, and the adapter's deferred decode (tools/nc95_vllm_core.py) against a fake device and vLLM's
step rules: structured, mixed, thinking, narrow and host-sampled steps.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_n53_grammar_no_device.py
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.blackhole.nc95.tests import test_vllm_core_no_device as base
from models.demos.blackhole.nc95.tests.test_vllm_core_no_device import K, V, FakeDevice, FakeRunner, Req, fake_types  # noqa: F401
from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
from models.demos.blackhole.nc95.tools import nc95_vllm_guard as guard
from models.demos.blackhole.nc95.tt import grammar as GR
from models.demos.blackhole.nc95.tt import sampling as S


def pack(allowed, vocab=V):
    b = np.zeros(vocab, dtype=bool)
    b[list(allowed)] = True
    return np.packbits(b, bitorder="little").view(np.int32).copy()


# ------------------------------------------------------------------------------------------------ rows and cap
def test_words_and_allows():
    m = pack([0, 31, 32, 63])
    assert GR.as_words(m, V).tolist() == m.tolist() and [GR.allows(m, t) for t in (0, 1, 31, 32, 62, 63)] == [1, 0, 1, 1, 0, 1]
    assert GR.as_words(np.full(2, -1, np.int32), V) is None and GR.allows(None, 5)
    assert GR.as_words(torch.from_numpy(m), V).tolist() == m.tolist()
    with pytest.raises(AssertionError):
        GR.as_words(m, 2 * V)
    x = GR.mask_logits(torch.arange(V).float(), m)
    assert torch.isfinite(x).nonzero().reshape(-1).tolist() == [0, 31, 32, 63]


def test_cap():
    U, m = GR.UNKNOWN, pack([5, 6])
    assert GR.cap([5, 6], [None, m, None]) == [5, 6]
    assert GR.cap([5, 6], [m, U, U]) == [GR.NO_TOKEN, 6]  # nothing known after row 0
    assert GR.cap([5, 6], [m, None, U]) == [5, GR.NO_TOKEN]
    assert GR.cap([7, 6], [m, U, U]) == [7, 6]  # the draft is not allowed: rejected anyway, its law is kept
    assert GR.cap([5, 7], [m, m, U]) == [5, 7]
    with pytest.raises(AssertionError):
        GR.cap([5, 6], [U, U, U])


# ------------------------------------------------------------------------------------------------ slot cache
def test_four_lanes_fit():
    """4 lanes x (1 + 2 drafts) rows, all sets different: the index, the op's row limit and the table hold them"""
    from models.demos.blackhole.nc95.tt.fused import logit_mask

    assert 4 * (K + 1) <= logit_mask.MAX_ROWS <= GR.INDEX_WORDS and 4 * (K + 1) <= GR.SLOTS
    c = GR.SlotCache(GR.SLOTS, lambda s, r: None)
    assert len(set(c.assign([pack([i]) for i in range(4 * (K + 1))]))) == 4 * (K + 1)


def test_slot_cache_lru_and_pins():
    wrote = {}
    c = GR.SlotCache(3, lambda s, r: wrote.__setitem__(s, r.copy()))
    m = [pack([i]) for i in range(8)]
    a = c.assign([m[0], None, m[1], m[0]])
    assert a[1] is None and a[0] == a[3] != a[2] and c.stats["uploads"] == 2
    b = c.assign([m[2], m[0]])  # 0 used again: 1 is the oldest
    assert b[1] == a[0] and len(wrote) == 3
    e = c.assign([m[3], m[0].copy()])
    assert e == [a[2], a[0]] and c.stats["evictions"] == 1 and (wrote[e[0]] == m[3]).all()
    # a full table of rows in one step, every set of it kept whatever the order
    for _ in range(200):
        rows = [m[i] for i in random.sample(range(8), 3)]
        got = c.assign(rows)
        assert len(set(got)) == 3 and all((wrote[s] == r).all() for s, r in zip(got, rows))
    with pytest.raises(ValueError, match="3 slots"):
        c.assign(m[:4])


def test_slot_cache_failed_upload():
    bad = [True]

    def up(s, r):
        if bad[0]:
            raise RuntimeError("write")

    c = GR.SlotCache(1, up)
    with pytest.raises(RuntimeError):
        c.assign([pack([1])])
    bad[0] = False
    assert c.assign([pack([1])]) == [0] and c.assign([pack([2])]) == [0]


def test_capped_drafts_reach_the_device(monkeypatch):
    """the tensor SpecCtl.set_drafts sends holds NO_TOKEN as the uint32 word 0xFFFFFFFF (found on the simulator: an int32
    element assignment overflows)"""
    from types import SimpleNamespace

    from models.demos.blackhole.nc95.tt.fused import spec_ctl

    sent = []
    monkeypatch.setattr(spec_ctl, "ttnn", SimpleNamespace(
        from_torch=lambda v, **kw: v, uint32=None, ROW_MAJOR_LAYOUT=None, copy_host_to_device_tensor=lambda v, d: sent.append(v)))
    cls = next(c for c in vars(spec_ctl).values() if isinstance(c, type) and hasattr(c, "set_drafts"))
    cls.set_drafts(SimpleNamespace(k=2, _rep=None, drafts=None), [[5, GR.NO_TOKEN], [V - 1, 7]])
    got = sent[0].numpy().astype(np.uint32).reshape(-1).tolist()
    assert sent[0].dtype == torch.int32 and tuple(sent[0].shape) == (1, 1, 1, 32)
    assert got == [5, 0xFFFFFFFF, V - 1, 7] + [0] * 28


def test_step_mask():
    """no table: the plain step, and a set is an error; a table: always the mask program, the index rewritten each step"""
    log, m = [], pack([1])
    d = SimpleNamespace(m=SimpleNamespace(mask_table=None))  # (no release_traces: nothing here may release)
    assert GR.step_mask(d, None, 3) is False and GR.step_mask(d, [None, GR.UNKNOWN, GR.UNKNOWN], 3) is False
    with pytest.raises(AssertionError):
        GR.step_mask(d, [m, None, None], 3)
    d.m.mask_table = tab = SimpleNamespace(set_rows=lambda r: log.append(list(r)), warmed=set(), sealed=False)
    assert GR.step_mask(d, [m, None, GR.UNKNOWN], 3) is True and log == [[m, None, None]]  # not a serving open: any T
    assert GR.step_mask(d, None, 3) is True and log[-1] == []
    tab.sealed, tab.warmed = True, {3, 6}
    assert GR.step_mask(d, None, 6) is True
    n = len(log)
    for rows in (None, [m] * 9):  # sealed: a row count the open did not warm raises, plain or masked
        with pytest.raises(RuntimeError, match="9 verify rows"):
            GR.step_mask(d, rows, 9)
    assert len(log) == n


def test_warm_masks_covers_every_served_row_count():
    """the serving open warms B x R rows of every speculative decoder it serves, then seals the table"""
    from models.demos.blackhole.nc95.tt import serving
    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.lanes import LaneSpecDecoder

    def mk(cls, **kw):
        d = object.__new__(cls)
        d.__dict__.update(kw)
        return d

    warmed = []
    tab = SimpleNamespace(warm=warmed.append, sealed=False)
    decs = [mk(SpecDecoder, R=3, dev=True), mk(Decoder), mk(LaneSpecDecoder, R=3, B=2, dev=True)]
    assert serving.warm_masks(SimpleNamespace(mask_table=None), decs) == [] and not warmed
    assert serving.warm_masks(SimpleNamespace(mask_table=tab), decs) == warmed == [3, 6] and tab.sealed


def test_step_arms_verdict():
    """tools/n53_step_arms: closed records no mask program, open exactly one more program; same tokens; the cost rule"""
    from models.demos.blackhole.nc95.tools.n53_step_arms import ARMS, verdict

    def arms(added=0.0, **bad):
        out = [{"arm": n, "rec": [{"mask": int(n == "open"), "programs": 400 + (n == "open")}], "tokens": [[1, 2]],
                "same_bucket": True, "step_ms": 25.4 + 0.01 * i + added * (n == "open"),
                "replay_ms": 24.0 + 0.01 * i + added * (n == "open")} for i, n in enumerate(ARMS)]
        out[1].update(bad)
        return out

    assert verdict(arms(), 0.03)[0] == 0 and abs(verdict(arms(), 0.03)[1]["step_ms"]["spread"] - 0.02) < 1e-9
    # arms() drifts by 0.01 per arm: open is 0.01 above closed by itself, the spread 0.02
    assert verdict(arms(0.05), 0.03)[0] == 4 and verdict(arms(0.015), 0.03)[0] == 0  # over the limit; only over the spread
    assert verdict(arms(-0.05), 0.03)[0] == 0
    for bad in ({"rec": [{"mask": 0, "programs": 400}]}, {"rec": [{"mask": 1, "programs": 402}]}, {"rec": []},
                {"tokens": [[1, 3]]}, {"same_bucket": False}):
        assert verdict(arms(**bad), 0.03)[0] == 1, bad


# ------------------------------------------------------------------------------------------------ the law
def chi2(counts, p):
    n, keep = counts.sum(), p > 0
    assert counts[~keep].sum() == 0  # no token outside the set
    e = p[keep] * n
    return float(((counts[keep] - e) ** 2 / e).sum()), int(keep.sum()) - 1


@pytest.mark.parametrize("capped", [False, True])
def test_masked_spec_law(capped):
    """unmasked draft laws, masked target rows (the device's step on -inf logits): the first emitted token follows the
    masked law, the second its own given the first; a capped draft (NO_TOKEN) leaves the plain masked draw"""
    rng, V0, prm = np.random.default_rng(3), 64, S.SamplingParams(temperature=1.0, min_p=0.005)
    lg = [torch.from_numpy(rng.normal(0, 1.5, V0)).float() for _ in range(2)]
    ok = [np.unique(rng.integers(0, V0, 25)) for _ in range(2)]
    Wp = [S.weights_t(GR.mask_logits(x, pack(o, V0)), prm) for x, o in zip(lg, ok)]
    Wq = S.weights_t(lg[0] + torch.from_numpy(rng.normal(0, 0.7, V0)).float(), prm)
    n1, n2 = np.zeros(V0), np.zeros(V0)
    for i in range(12000):
        d, _, _ = S.draft_mirror(Wq, i, 9, 0, 2, 1)
        if capped:
            W0 = np.append(Wp[0], 0)  # column V0: the id no logit has
            assert not S.accept_test(S.hash32(i, 9, S.tag(S.DOM_ACC, 0)), int(W0[V0]), int(W0.sum()), None, None)
            R = S.residual_weights(W0, None, int(W0.sum()), 0, V0)[:V0]
            assert (R == Wp[0]).all()
            em = [S.sample_mirror(R, i, 9, 0, 2, 1, "res")[0]]
        else:
            em, _ = S.spec_mirror(Wp, [Wq], [d], i, 8, 2, 1)
        n1[em[0]] += 1
        if len(em) > 1:
            n2[em[1]] += 1
    for n, x, o in ((n1, lg[0], ok[0]), (n2, lg[1], ok[1])):
        if n.sum():
            c, df = chi2(n, S.exact_probs(GR.mask_logits(x, pack(o, V0)), prm).numpy())
            assert c < df + 4.5 * (2 * df) ** 0.5, (c, df)
    assert capped or n2.sum() > 500


# ------------------------------------------------------------------------------------------------ the adapter
def order_logits(t):
    """logits whose masked argmax is `gtruth`: t, else the next allowed id"""
    return -((torch.arange(V) - t) % V).float()


def gtruth(hist, seed, mask, eos_every=0):
    t = base.truth(hist, seed, eos_every)
    return t if mask is None else int(GR.mask_logits(order_logits(t), mask).argmax())


class GDevice(FakeDevice):
    grammar = True

    def prefill(self, lane, prompt, params, spec, logits):
        t0, lg, nxt = super().prefill(lane, prompt, params, spec, logits)
        return t0, None if lg is None else order_logits(int(lg.argmax())), nxt

    def spec_step(self, steps, masks=None):
        self.log.append(("spec", tuple(sorted(steps)), tuple(sorted(masks or ()))))
        out = {}
        for lane, (t0, drafts, p, params) in steps.items():
            h = self.hist[lane]
            if len(h) == p:
                h.append(t0)  # vLLM's host draw of the first token
                self.seed[lane] = self._seed(params)
            assert h[-1] == t0 and p == len(h) - 1 and len(drafts) == self.k
            rows = (masks or {}).get(lane, [None] * (self.k + 1))
            cmp, em = GR.cap(drafts, rows), []
            for j in range(self.k + 1):
                assert rows[j] is not GR.UNKNOWN, "a row without a known set was reached"
                em.append(gtruth(h + em, self.seed[lane], rows[j], self.eos_every))
                if j == self.k or cmp[j] != em[-1]:
                    break
            h += em
            self.own[lane] = self._drafts(lane, h)
            out[lane] = (em, list(self.own[lane]))
        return out

    def plain_step(self, lane, t0, p, params, mask=None):
        self.log.append(("plain", lane))
        h = self.hist[lane]
        if len(h) == p:
            h.append(t0)
        assert h[p] == t0 and p == len(h) - 1
        if params is not None:
            self.seed[lane] = self._seed(params)
        t = gtruth(h, self.seed[lane], mask, self.eos_every)
        if params is None:
            return order_logits(t)
        h.append(t)
        return t


def rule(rid, out):
    """a grammar over the output: unconstrained until a token divisible by 7 (the thinking), then sets by the history"""
    n = next((i for i, t in enumerate(out) if t % 7 == 0), None)
    if n is None:
        return None
    h = base._h("g", rid, out[-1], len(out))
    return pack({(h >> s) % V for s in range(0, 24, 2)} | {3 + h % 60})


class Front:
    """vLLM's grammar flow between the fake runner and the adapter: host-sampled prefill of a structured request, drafts
    trimmed to the grammar-valid prefix, deferred decode, bitmask rows [B, 1 + K, W] (all ones past a request's drafts)"""

    def __init__(self, m, structured, free=True, announce=True):
        self.m, self.structured, self.run, self.mixed = m, structured, None, 0
        # free: the plugin's rule for a request still thinking (no token of the step can be constrained): its step is not
        # deferred. Without it (vLLM grammars that hold from the first token) every step of a structured request is
        self.free, self.freed = free, 0
        # announce: the plugin samples every structured prefill on the host. False: the plugin before 2026-12-25, which
        # sampled it on the device while the request was still thinking (test_an_unannounced_grammar_is_refused)
        self.announce = announce
        self.host_first = set()  # requests whose first token vLLM drew: prefilled in one call with a structured one

    def __getattr__(self, name):
        return getattr(self.m, name)

    def _is(self, slot):
        r = self.run.slots[slot]
        return r is not None and r.rid in self.structured

    def prefill_forward(self, *, sampling_params, empty_slots, **kw):
        held = [self.run.slots[s].rid for s in empty_slots if self._is(s)]
        if not self.announce:
            held = [r for r in held if rule(r, []) is not None]
        if not held or sampling_params is None:
            return self.m.prefill_forward(sampling_params=sampling_params, empty_slots=empty_slots, **kw)
        lg = self.m.prefill_forward(sampling_params=None, empty_slots=empty_slots, **kw)
        ids = []
        self.host_first |= {self.run.slots[s].rid for s in empty_slots}
        for i, s in enumerate(empty_slots):
            mk = rule(self.run.slots[s].rid, []) if self._is(s) else None
            ids.append(int((lg[i, 0] if mk is None else GR.mask_logits(lg[i, 0], mk)).argmax()))
        return torch.tensor(ids).view(-1, 1)

    def decode_forward(self, *, tokens, sampling_params, num_valid_drafts=None, **kw):
        live = [s for s in range(self.run.lanes) if self.run.slots[s] is not None]
        if num_valid_drafts is not None:
            kw["num_valid_drafts"] = num_valid_drafts
        if not any(self._is(s) for s in live):
            return self.m.decode_forward(tokens=tokens, sampling_params=sampling_params, **kw)
        w = tokens.shape[1]
        full, held = torch.full((self.run.lanes, w, V // 32), -1, dtype=torch.int32), not self.free
        for s in live:
            if not self._is(s):
                continue
            r = self.run.slots[s]
            out, n = list(self.run.out[r.rid]), 0 if num_valid_drafts is None else int(num_valid_drafts[s])
            for j in range(n + 1):
                mk = rule(r.rid, out)
                if mk is not None:
                    full[s, j], held = torch.from_numpy(mk), True
                if j < n:
                    d = int(tokens[s, 1 + j])
                    if not GR.allows(mk, d):
                        num_valid_drafts[s] = j
                        break
                    out.append(d)
        if sampling_params is None:  # a host-sampled neighbour: vLLM masks the logits itself
            lg = self.m.decode_forward(tokens=tokens, sampling_params=None, **kw)
            for s in live:
                lg[s, 0][~torch.isfinite(GR.mask_logits(torch.zeros(V), full[s, 0].numpy()))] = float("-inf")
            return lg
        if not held:
            self.freed += 1
            return self.m.decode_forward(tokens=tokens, sampling_params=sampling_params, **kw)
        self.mixed += sum(self._is(s) for s in live) < len(live)
        p = self.m.decode_forward(tokens=tokens, sampling_params=None, defer_device_sampling=True, **kw)
        with pytest.raises(core.NC95VLLMError, match="pending"):
            self.m.decode_forward(tokens=tokens, sampling_params=None, defer_device_sampling=True, **kw)
        res = self.m.sample_deferred_decode(p, sampling_params, grammar_bitmask=full if w > 1 else full[:, 0])
        with pytest.raises(core.NC95VLLMError, match="consumed"):
            self.m.sample_deferred_decode(p, sampling_params, grammar_bitmask=full)
        return res


def serve(reqs, structured, lanes, spec=True, corrupt=0.0, accept=0.8, eos_every=0, free=True, announce=True):
    dev = GDevice(lanes, eos_every=eos_every, accept=accept)
    m = core.NC95VLLMAdapter(dev, lanes=lanes, depth=K, speculative=spec, max_model_len=4096, vocab=V)
    f = Front(m, structured, free, announce)
    run = f.run = FakeRunner(f, lanes, spec=spec, corrupt_drafts=corrupt)
    for r in reqs:
        run.add(r)
    return run.run(), m, dev, f


def want(req, structured, eos_every=0, host_first=()):
    s, hist, out = (req.seed if req.sampled else 0), list(req.prompt), []
    while True:
        # (the fake's first token of a structured request, or of one prefilled with it, is drawn by vLLM from seed-0 logits)
        t = gtruth(hist, s if out or req.rid not in {*structured, *host_first} else 0,
                   rule(req.rid, out) if req.rid in structured else None, eos_every)
        out.append(t)
        hist.append(t)
        if t == core.EOS or t in req.stop_ids or len(out) >= req.max_tokens:
            return out


@pytest.mark.parametrize("lanes", [1, 2, 4])  # (4: the mask path has no two-lane limit; the adapter serves up to 2 today)
@pytest.mark.parametrize("corrupt", [0.0, 0.3])
@pytest.mark.parametrize("eos_every", [0, 23])
@pytest.mark.parametrize("free", [False, True])
def test_structured_and_plain_requests(monkeypatch, lanes, corrupt, eos_every, free):
    monkeypatch.setattr(core, "MAX_LANES", 4)
    reqs = [Req(f"r{i}", base.prompt(i, 9 + i), temperature=[0.0, 1.0][i % 3 > 0], seed=100 + i, max_tokens=25 + 5 * i)
            for i in range(10)]
    st = {f"r{i}" for i in range(10) if i % 2 or i > 6}
    out, m, dev, f = serve(reqs, st, lanes, corrupt=corrupt, eos_every=eos_every, free=free)
    assert bool(f.freed) == free  # thinking steps that were not held for masks
    for r in reqs:
        assert out[r.rid] == want(r, st, eos_every, f.host_first), r.rid
    assert m.counters["masked_steps"] > 20 and (lanes == 1 or f.mixed > 5)
    assert m.counters["plain_id_steps"] == m.counters["plain_logits_steps"] == 0  # every structured decode speculates
    assert sum(len(v) for v in out.values()) > 1.2 * sum(x[0] == "spec" for x in dev.log)  # and accepts drafts


def test_plain_lane_sees_the_same_steps_next_to_a_structured_one():
    """a plain request prefilled on its own keeps its tokens and never gets a mask, whatever the neighbour's grammar (one
    prefilled in the same call as a structured request is host-sampled by the plugin: still exact, but may be capped)"""
    r = [Req("p", base.prompt(1), temperature=1.0, seed=5, max_tokens=60), Req("x", base.prompt(9), max_tokens=2),
         Req("s", base.prompt(2), max_tokens=40)]
    a = serve([r[0]], set(), 2)[0]["p"]
    out, m, dev, f = serve(r, {"s"}, 2)
    assert out["p"] == a and f.mixed > 5
    assert not any(0 in x[2] for x in dev.log if x[0] == "spec")  # lane 0 never gets a mask


def test_mtp_off_and_host_fallback_params():
    reqs = [Req("a", base.prompt(3), temperature=0.7, top_p=0.9, seed=3), Req("b", base.prompt(4))]
    for spec in (True, False):
        out, m, dev, _ = serve(reqs, {"a", "b"}, 1, spec=spec)
        assert out["a"] == want(reqs[0], {"a"}) and out["b"] == want(reqs[1], {"b"})
        assert any(x[0] == "plain" for x in dev.log)  # top_p < 1: the model's host fallback, masked


def test_host_sampled_neighbour_demotes_the_structured_lane():
    reqs = [Req("s", base.prompt(5), max_tokens=60), Req("h", base.prompt(6), penalty=0.5, max_tokens=8),
            Req("t", base.prompt(7), max_tokens=30)]
    out, m, dev, _ = serve(reqs, {"s", "t"}, 2)
    assert all(out[r.rid] == want(r, {"s", "t"}) for r in reqs)
    s = [Req("s", base.prompt(5), max_tokens=60), Req("q", base.prompt(8), max_tokens=6),
         Req("h", base.prompt(6), penalty=0.5, max_tokens=8)]
    out, m, dev, _ = serve(s, {"s"}, 2)
    assert m.counters["structured_demoted"] == 1 and all(out[r.rid] == want(r, {"s"}) for r in s)


# ------------------------------------------------------------------------------------------------ a grammar after the thinking
def ends_at(where):
    """a grammar that starts after output token `where`, the end of the thinking (0: the first token; -1: no thinking)"""
    def r(rid, out):
        if len(out) <= where:
            return None
        h = base._h("e", rid, out[-1:], len(out))
        return pack({(h >> s) % V for s in range(0, 24, 2)} | {3 + h % 60})

    return r


@pytest.mark.parametrize("lanes", [1, 2])
def test_thinking_that_ends_anywhere(monkeypatch, lanes):
    """choice / regex: free at the prefill and for `where` tokens, constrained afterwards: the thinking ends on the first
    token, inside a verified draft and on a step's last token. One stream, two of them, and one beside a plain request"""
    at, masked = set(), 0
    for where, i in [(w, i) for w in range(9) for i in range(6)]:
        monkeypatch.setitem(globals(), "rule", ends_at(where))
        r = [Req("s", base.prompt(i), temperature=1.0, seed=i, max_tokens=30), Req("t", base.prompt(i + 50), max_tokens=26),
             Req("p", base.prompt(i + 90), temperature=1.0, seed=9, max_tokens=30)]
        for reqs, st in ((r[:lanes], {"s", "t"}), (r[::2], {"s"})):
            out, m, dev, f = serve(reqs, st, lanes, accept=0.9)
            assert all(out[q.rid] == want(q, st, host_first=f.host_first) for q in reqs)
            assert m.counters["plain_id_steps"] == 0  # speculates before and after
            masked += m.counters["masked_steps"]
            n = 0
            for _, took in f.run.deliveries["s"]:
                if n <= where < n + len(took):
                    at.add((where - n, len(took)))
                n += len(took)
    # the thinking ended on the first token (one alone), inside a verify with tokens after it, and as a step's last token
    assert {(0, 1), (0, 2), (0, 3), (1, 3), (1, 2), (2, 3)} <= at and masked > 500


def test_an_unannounced_grammar_is_refused(monkeypatch):
    """the cards, 2026-12-25 (s2, choice-low beside choice-high): the plugin sampled the prefill of a thinking request on
    the device, so the lane was a plain one: it may hold tokens drawn ahead of vLLM's commit, which met no mask. The
    adapter cannot serve that request; the plugin announces every grammar at the prefill instead (host-sampled)"""
    monkeypatch.setitem(globals(), "rule", ends_at(6))
    r = [Req("a", base.prompt(1), max_tokens=30), Req("b", base.prompt(2), max_tokens=30)]
    with pytest.raises(core.NC95VLLMError, match="sampled on the device"):
        serve(r, {"a", "b"}, 2, announce=False)
    out, *_ = serve(r, {"a", "b"}, 2)
    assert all(out[q.rid] == want(q, {"a", "b"}) for q in r)


@pytest.mark.parametrize("where", [3, 4, 5, 6])
def test_a_dead_end_ends_its_own_request_only(monkeypatch, where):
    """a set that allows nothing: the request gets EOS (vLLM's grammar rejects it: finish reason "error",
    test_n53_plugin_no_device.py); the stream beside it keeps every token"""
    live = ends_at(1)
    monkeypatch.setitem(globals(), "rule", lambda rid, out: pack([]) if rid == "s" and
                        len(out) >= where else live(rid, out))
    for other, st in ((Req("p", base.prompt(1), temperature=1.0, seed=5, max_tokens=60), {"s"}),
                      (Req("t", base.prompt(4), max_tokens=40), {"s", "t"})):
        first = Req("x", base.prompt(9), max_tokens=2)  # the dying request arrives later, on its own prefill
        alone = serve([other, first], st, 2)[0][other.rid]
        out, m, *_ = serve([other, first, Req("s", base.prompt(2), max_tokens=40)], st, 2)
        assert out["s"][-1] == core.EOS and len(out["s"]) == where + 1
        assert out[other.rid] == alone and m.failed is None


def dense(rows=1):
    m = core.NC95VLLMAdapter(GDevice(1), lanes=1, depth=K, speculative=True, max_model_len=4096, vocab=V)
    lg = m.prefill_forward(tokens=torch.tensor([[1, 5, 6]]), prompt_lens=[3], sampling_params=None)
    sp = SimpleNamespace(temperature=[0.0], top_k=[V], top_p=[1.0], presence_penalty=[0.0], frequency_penalty=[0.0],
                         repetition_penalty=[1.0], seed=[-1], enable_log_probs=[False], min_p=[0.0])
    return m, sp, m.decode_forward(tokens=torch.tensor([[int(lg[0, 0].argmax())]]), start_pos=[3], defer_device_sampling=True)


def test_deferred_validation_keeps_the_payload():
    m, sp, p = dense()
    for bad in (torch.ones(1, 1, dtype=torch.int32), torch.ones(1, V // 32, dtype=torch.int64)):
        with pytest.raises(core.NC95VLLMError):
            m.sample_deferred_decode(p, sp, grammar_bitmask=bad)
    with pytest.raises(core.NC95VLLMError, match="sampling_params"):
        m.sample_deferred_decode(p, None, grammar_bitmask=torch.from_numpy(pack([9])).view(1, -1))
    assert m.sample_deferred_decode(p, sp, grammar_bitmask=torch.from_numpy(pack([9])).view(1, -1)).tolist() == [[9]]


def test_an_unchanged_block_is_read_once(monkeypatch):
    """the plugin's block (its DEVICE_GRAMMAR_CONTRACT, "Reuse"): the same object and the same rows give the same
    row objects; another object or other rows are read again, whatever they hold"""
    m, _, _ = dense(2)
    reads, real = [], core.mask_rows
    monkeypatch.setattr(core, "mask_rows", lambda *a: reads.append(1) or real(*a))
    call = lambda valid=(1, 1), live=(0, 1): core.DecodeCall(2, 2, "argmax_ids", [], [4, 4], list(valid), list(live))
    block = torch.from_numpy(np.stack([pack([1]), pack([2]), pack([3]), pack([])])).view(2, 2, -1)
    rows = m._masks(block, call())
    assert [GR.allows(x, 1) for x in rows[0] + rows[1]] == [True, False, False, False]
    assert GR.allows(rows[1][1], core.EOS) and not rows[0][0].flags.writeable  # the dead end; read-only for the table
    assert m._masks(block, call()) is rows and len(reads) == 1
    assert m._masks(None, call()) is None and m._masks(block, call()) is rows and len(reads) == 1
    for other in (call(valid=(1, 0)), call(live=(1,)), call()):
        assert sorted(m._masks(block, other)) == other.live
        assert all(len(m._masks(block, other)[r]) == other.valid[r] + 1 for r in other.live)
    assert len(reads) == 4
    twin = m._masks(block.clone(), call())
    assert twin is not rows and len(reads) == 5
    # freed blocks: a new tensor in the same memory is not taken for the old one
    for i in range(1, 60):
        got = m._masks(torch.from_numpy(np.stack([pack([i])] * 4)).view(2, 2, -1), call())
        assert GR.allows(got[1][1], i)


def test_a_failed_validation_keeps_no_block():
    m, sp, p = dense()
    bad = torch.ones(1, 1, dtype=torch.int32)
    for _ in range(2):
        with pytest.raises(core.NC95VLLMError):
            m.sample_deferred_decode(p, sp, grammar_bitmask=bad)
    assert m._last_masks is None


def test_slot_cache_keys_are_exact():
    """the last row's key is taken again only for equal bytes"""
    wrote = {}
    c = GR.SlotCache(64, lambda s, r: wrote.__setitem__(s, r.copy()))
    r = random.Random(3)
    m = [pack([i]) for i in range(6)]
    for _ in range(300):
        rows = [r.choice(m).copy() for _ in range(5)]
        if r.random() < 0.2:
            rows[r.randrange(5)][r.randrange(len(m[0]))] ^= np.int32(1 << r.randrange(31))
        assert all((wrote[s] == x).all() for s, x in zip(c.assign(rows), rows))


def test_failed_deferred_decode_is_terminal():
    m, sp, p = dense()
    m.backend.spec_step = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("device"))
    with pytest.raises(RuntimeError):
        m.sample_deferred_decode(p, sp, grammar_bitmask=torch.from_numpy(pack([9])).view(1, -1))
    with pytest.raises(core.NC95VLLMError, match="unknown"):
        m.decode_forward(tokens=torch.tensor([[9]]), start_pos=[4], sampling_params=sp)


# ------------------------------------------------------------------------------------------------ admission, first token
def test_undeclared_capability_and_guard(monkeypatch):
    """the class declares the plugin's capability and the guard admits; without it, or on a backend that opened no mask
    table, nothing is deferred"""
    so = SimpleNamespace(structured_outputs=SimpleNamespace(json="{}"))
    assert core.NC95VLLMAdapter.model_capabilities["supports_device_grammar"] is True
    assert guard.structured_output_refusal(so) is None
    m, _ = base.make()  # the fake device has no table
    assert not m.device_grammar_enabled
    with pytest.raises(core.NC95VLLMError, match="not declared"):
        m.decode_forward(tokens=torch.tensor([[5]]), start_pos=[3], defer_device_sampling=True)
    monkeypatch.setitem(core.BASE_CAPABILITIES, "supports_device_grammar", False)
    assert guard.structured_output_refusal(so) is not None


def test_first_token_logits_cover_the_full_vocabulary():
    """the plugin samples a structured prefill on the host: the adapter returns all 262,144 columns of the last row, and
    vLLM's bitmask picks from either card's half"""
    N = core.VOCAB
    lg = torch.randn(N)

    class Dev:
        grammar = True

        def prefill(self, lane, prompt, params, spec, logits):
            assert logits and params is None and spec  # with the drafter: the decode after it speculates
            return None, lg, None

    m = core.NC95VLLMAdapter(Dev(), lanes=1, depth=K, speculative=True, max_model_len=4096)
    out = m.prefill_forward(tokens=torch.tensor([[1, 5]]), prompt_lens=[2], sampling_params=None)
    assert out.shape == (1, 1, N) and torch.equal(out[0, 0], lg) and m.reqs[0].mode == "pending"
    for ids in ([3, 70000], [131071, 131072], [N - 1]):
        got = GR.mask_logits(out[0, 0], pack(ids, N))
        assert int(got.argmax()) == max(ids, key=lambda t: float(lg[t]))
    runner = pytest.importorskip("vllm_tt_plugin.model_runner")
    x = out[0].clone()  # [1, V], as the plugin's host sampler sees it
    me = SimpleNamespace(model_config=SimpleNamespace(get_vocab_size=lambda: N), structured_output_arange=torch.arange(0, 32))
    runner.TTModelRunner.apply_grammar_bitmask(me, x, torch.from_numpy(pack([131071, N - 1], N)).view(1, -1))
    assert torch.isfinite(x[0]).nonzero().reshape(-1).tolist() == [131071, N - 1]


@pytest.mark.parametrize("structured", [False, True])
def test_unset_top_k_stays_on_the_device(structured):
    """nc95 declares no max_device_top_k: a sampled row with top_k unset keeps the device sampler, structured or not"""
    runner = pytest.importorskip("vllm_tt_plugin.model_runner").TTModelRunner
    assert "max_device_top_k" not in core.BASE_CAPABILITIES
    sampling = SimpleNamespace(bad_words_token_ids={}, has_active_logitsprocs=lambda ignore_min_p=False: False,
                               temperature=torch.ones(1), top_k=torch.zeros(1, dtype=torch.int32))
    me = SimpleNamespace(
        sample_on_device_mode="all", model=SimpleNamespace(model_capabilities=dict(core.BASE_CAPABILITIES)), num_devices=2,
        tt_data_parallel_size=1, seeded_sampling_policy="device", supports_device_grammar=True, supports_topk_logprobs=False,
        model_config=SimpleNamespace(logits_processors=None),
        input_batch=SimpleNamespace(sampling=sampling, no_penalties=True, no_allowed_token_ids=True, max_num_logprobs=None,
                                    req_id_to_index={"r": 0}))
    assert runner.check_perform_device_sampling(me, True, structured) is True
    assert runner.check_perform_device_sampling(me, False, structured) is (not structured)  # the prefill: host


def test_the_automatic_chat_grammar_is_cheap():
    """vLLM's Mistral parser puts a grammar on every chat; over a default chat it uses two sets that allow all but a few
    control tokens: two uploads for the whole reply, and all but a few words of each are the op's no-op"""
    vocab, bans = 262144, ([0, 4, 5, 6], [0, 2, 4, 5, 6])
    masks = []
    for b in bans:
        a = np.ones(vocab, dtype=bool)
        a[b] = False
        masks.append(np.packbits(a, bitorder="little").view(np.int32).copy())
    call = core.DecodeCall(2, 3, "argmax_ids", [[1, 2, 3]] * 2, [10, 10], [2, 2], [0, 1])
    cache = GR.SlotCache(GR.SLOTS, lambda s, w: None)
    for i in range(300):
        bitmask = torch.from_numpy(np.stack([masks[(i + r + j) % 2] for r in range(2) for j in range(3)]).reshape(2, 3, -1))
        rows = core.mask_rows(bitmask, call, vocab)
        slots = cache.assign([w for r in (0, 1) for w in rows[r]])
        assert None not in slots
    assert cache.stats["uploads"] == 2 and cache.stats["evictions"] == 0
    assert all(int((m != -1).sum()) == 1 for m in masks)  # one 32-token word of 8192 to patch
