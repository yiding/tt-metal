# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35 no-device tests: the vLLM adapter's host logic (tools/nc95_vllm_core.py) against a fake device and a fake
plugin runner that follows the plugin's step rules (SPEC_DECODE_CONTRACT 4d: rule 2 ordinary decode for a
non-speculable row, verify when a row drafts or has an unresolved multi-token commit; the id walk; propose after every
commit; stops applied by the scheduler after the runner's commit).

The fake device's tokens are a deterministic function of the history (and the request's seed), so "the bench's
tokens" (tools/n23_bench: prefill, start, step on the device's own drafts) are simply that function iterated.

    PYTHONPATH=$PWD python -m pytest models/demos/blackhole/nc95/tests/test_vllm_core_no_device.py
"""

from __future__ import annotations

import json
import os
import random
import zlib
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
from models.demos.blackhole.nc95.tt.sampling import GREEDY, SamplingParams

V = 64  # the fake vocabulary
K = 2


# ------------------------------------------------------------------------------------------------ plugin value types
@dataclass
class DraftOutput:
    draft_token_ids: torch.Tensor
    num_valid: torch.Tensor | None = None


@dataclass
class VerifyOutput:
    spec_mode: str
    argmax_ids: torch.Tensor


@dataclass
class SpecPlan:
    effective_k: int
    lanes_per_request: int
    extra_bytes_per_seq: int
    extra_bytes_per_token: int
    accept_modes: tuple
    drafter_state: str
    supports_narrow_decode: bool = False


class SpecReject:
    def __init__(self, reason, supported_k=()):
        self.reason, self.supported_k = reason, tuple(supported_k)


@pytest.fixture(autouse=True)
def fake_types(monkeypatch):
    ns = SimpleNamespace(DraftOutput=DraftOutput, VerifyOutput=VerifyOutput, SpecPlan=SpecPlan, SpecReject=SpecReject)
    monkeypatch.setattr(core, "spec_types", lambda: ns)
    monkeypatch.setenv("NC95_SPEC_DEPTH", str(K))


# ------------------------------------------------------------------------------------------------ the fake device
def _h(*xs) -> int:
    return zlib.crc32(json.dumps(xs).encode())


def truth(hist, seed, eos_every=0):
    """the model's next token after `hist` (seed: the request's draw stream; 0 for greedy)"""
    h = _h(hist[-3:], len(hist), seed)
    if eos_every and h % eos_every == 0:
        return core.EOS
    return 3 + h % (V - 3)


class FakeDevice:
    """The backend: per lane the device history (prompt + emitted); drafts right ~70% of the time."""

    def __init__(self, lanes, k=K, eos_every=0, accept=0.7):
        self.hist = [None] * lanes
        self.seed = [0] * lanes
        self.k, self.eos_every, self.accept = k, eos_every, accept
        self.log = []  # ("spec", lanes) / ("plain", lane) / ("prefill", lane)
        self.point_mass = 0  # steps whose drafts were not the device's own
        self.own = [None] * lanes
        self.min_p = []  # (lane, min_p) of every device-sampled params seen

    def _next(self, lane, hist):
        return truth(hist, self.seed[lane], self.eos_every)

    def _drafts(self, lane, hist):
        out, h = [], list(hist)
        for j in range(self.k):
            t = self._next(lane, h)
            if _h("d", h[-2:], len(h)) % 100 >= self.accept * 100:
                t = 3 + (t + 1 - 3) % (V - 3)
            out.append(t)
            h.append(t)
        return out

    @staticmethod
    def _seed(params):
        return 0 if params is None or params.greedy else params.seed

    def prefill(self, lane, prompt, params, spec, logits):
        self.log.append(("prefill", lane))
        if params is not None and not params.greedy:
            self.min_p.append((lane, params.min_p))
        self.seed[lane] = self._seed(params)
        self.hist[lane] = list(prompt)
        t0 = self._next(lane, self.hist[lane])
        if logits:
            return None, core.one_hot_logits(t0, V), None
        self.hist[lane].append(t0)
        nxt = self._drafts(lane, self.hist[lane]) if spec else None
        self.own[lane] = nxt
        return t0, None, nxt

    def spec_step(self, steps):
        self.log.append(("spec", tuple(sorted(steps))))
        out = {}
        for lane, (t0, drafts, p, params) in steps.items():
            h = self.hist[lane]
            assert h[-1] == t0 and p == len(h) - 1, (lane, t0, p, len(h))
            assert len(drafts) == self.k
            if list(drafts) != self.own[lane]:
                self.point_mass += 1
            if params is not None:
                assert params.device_ok and self._seed(params) == self.seed[lane]
                if not params.greedy:
                    self.min_p.append((lane, params.min_p))
            em = []
            for j in range(self.k + 1):
                t = self._next(lane, h + em)
                em.append(t)
                if j == self.k or drafts[j] != t:
                    break
            h += em
            self.own[lane] = self._drafts(lane, h)
            out[lane] = (em, list(self.own[lane]))
        return out

    def plain_step(self, lane, t0, p, params):
        self.log.append(("plain", lane))
        h = self.hist[lane]
        if len(h) == p:
            h.append(t0)  # vLLM's host draw from the logits we returned
        assert h[p] == t0 and p == len(h) - 1
        if params is not None:
            self.seed[lane] = self._seed(params)
        t = self._next(lane, h)
        if params is None:
            return core.one_hot_logits(t, V)
        h.append(t)
        return t

    def swap_lanes(self, a, b):
        """N54 S3b packed lanes (3-4): the lanes' device histories trade places"""
        self.log.append(("swap", a, b))
        for x in (self.hist, self.seed, self.own):
            x[a], x[b] = x[b], x[a]

    def release(self, lane, emitted=None, raw=None, verify=None, ahead=False, plain=False, delivered=None):
        self.log.append(("release", lane))
        self.handed = getattr(self, "handed", []) + [(lane, emitted, raw, verify, ahead, plain)]

    def close(self):
        self.log.append(("close",))


# ------------------------------------------------------------------------------------------------ the fake runner
@dataclass
class Req:
    rid: str
    prompt: list
    max_tokens: int = 40
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0
    seed: int | None = None
    min_p: float = 0.005  # the view's generation_config.json default
    penalty: float = 0.0
    logprobs: bool = False
    stop_ids: tuple = ()
    ignore_eos: bool = False

    @property
    def host(self):  # vLLM samples it on the host (supports_device_penalties False; logprobs on two cards)
        return self.penalty != 0.0 or self.logprobs

    @property
    def sampled(self):
        return self.temperature > 0.0 and self.top_k != 1


class FakeRunner:
    """The plugin's runner + scheduler, reduced to what the adapter sees."""

    def __init__(self, model, lanes, spec=True, corrupt_drafts=0.0, rng=None):
        self.m, self.lanes, self.spec = model, lanes, spec
        self.waiting, self.slots = [], [None] * lanes
        self.out, self.done, self.deliveries = {}, {}, {}
        self.drafts = [[] for _ in range(lanes)]
        self.counts = [1] * lanes
        self.step_i = 0
        self.corrupt = corrupt_drafts
        self.rng = rng or random.Random(5)
        self.kinds = []

    def add(self, req):
        self.waiting.append(req)

    def _params(self, reqs):
        def col(f):
            return [f(r) if r is not None else 0 for r in reqs]

        return SimpleNamespace(temperature=col(lambda r: r.temperature), top_k=col(lambda r: V if not r.top_k else r.top_k),
                               top_p=col(lambda r: r.top_p), presence_penalty=col(lambda r: 0.0),
                               frequency_penalty=col(lambda r: 0.0), repetition_penalty=col(lambda r: 1.0),
                               seed=col(lambda r: -1 if r.seed is None else r.seed),
                               enable_log_probs=col(lambda r: False), min_p=col(lambda r: r.min_p))

    def _commit(self, slot, toks, propose_rows):
        req = self.slots[slot]
        out = self.out[req.rid]
        propose_rows[slot] = (list(toks), len(req.prompt) + len(out))
        took = []
        for t in toks:
            out.append(t)
            took.append(t)
            if (t == core.EOS and not req.ignore_eos) or t in req.stop_ids or len(out) >= req.max_tokens:
                self.done[req.rid] = True
                break
        self.deliveries.setdefault(req.rid, []).append((self.step_i, took))

    def step(self):
        self.step_i += 1
        live = [s for s in range(self.lanes) if self.slots[s] is not None]
        free = [s for s in range(self.lanes) if self.slots[s] is None]
        if self.waiting and free:
            rows = []
            while self.waiting and free:
                req = self.waiting.pop(0)
                slot = free.pop(0)
                self.slots[slot] = req
                self.out[req.rid] = []
                rows.append((slot, req))
            T = max(len(r.prompt) for _, r in rows)
            tokens = torch.zeros(len(rows), T, dtype=torch.int64)
            for i, (_, r) in enumerate(rows):
                tokens[i, : len(r.prompt)] = torch.tensor(r.prompt)
            host = any(r.host for _, r in rows)
            sp = None if host else self._params([r for _, r in rows])
            res = self.m.prefill_forward(tokens=tokens, prompt_lens=[len(r.prompt) for _, r in rows],
                                         empty_slots=[s for s, _ in rows], sampling_params=sp)
            self.kinds.append("prefill")
            props = {}
            for i, (slot, r) in enumerate(rows):
                t = int(res[i, 0].argmax()) if host else int(res[i, 0])
                self._commit(slot, [t], props)
                self.drafts[slot], self.counts[slot] = [], 1
            self._finish()
            return
        if not live:
            return
        reqs = [self.slots[s] for s in range(self.lanes)]
        device_sampled = not any(r.host for r in reqs if r is not None)
        # rule 2: a row whose request is not speculable on this step -> ordinary decode (drafts dropped)
        speculable = all(not r.host and (not r.sampled or device_sampled) for r in reqs if r is not None)
        has_drafts = any(self.drafts[s] for s in live)
        unresolved = any(self.counts[s] > 1 for s in live)
        verify = self.spec and speculable and (has_drafts or unresolved)
        width = K + 1 if verify else 1
        tokens = torch.zeros(self.lanes, width, dtype=torch.int64)
        pos = torch.full((self.lanes, width), -1, dtype=torch.int64)
        valid = torch.zeros(self.lanes, dtype=torch.int32)
        for s in live:
            req = self.slots[s]
            out = self.out[req.rid]
            p = len(req.prompt) + len(out) - 1
            tokens[s, 0] = out[-1]
            pos[s, :] = torch.arange(p, p + width)
            if verify:
                d = list(self.drafts[s])
                if self.corrupt and d and self.rng.random() < self.corrupt:
                    d = d[: self.rng.randrange(len(d) + 1)]
                    if d and self.rng.random() < 0.5:
                        d[-1] = 3 + (d[-1] + 7) % (V - 3)
                valid[s] = len(d)
                tokens[s, 1 : 1 + len(d)] = torch.tensor(d, dtype=torch.int64)
        sp = self._params(reqs) if device_sampled else None
        kw = {}
        if verify:
            kw = {"spec_mode": "argmax_ids", "num_valid_drafts": valid, "accepted_counts": torch.tensor(self.counts)}
        res = self.m.decode_forward(tokens=tokens, start_pos=pos if verify else pos[:, 0], sampling_params=sp, **kw)
        self.kinds.append("verify" if verify else ("ordinary_device" if device_sampled else "ordinary_host"))
        props = {}
        for s in live:
            if verify:
                ans = res.argmax_ids[s].tolist()
                n = int(valid[s])
                d = tokens[s, 1 : 1 + n].tolist()
                acc = 0
                while acc < n and ans[acc] == d[acc] and ans[acc] != core.PLACEHOLDER_TOKEN_ID:
                    acc += 1
                assert ans[acc] != core.PLACEHOLDER_TOKEN_ID, (s, ans, d)
                toks = ans[: acc + 1]
            elif device_sampled:
                toks = [int(res[s, 0])]
            else:
                toks = [int(res[s, 0].argmax())]
            self._commit(s, toks, props)
        # propose after every commit (the runner's commit: before the scheduler's stop truncation)
        block = torch.full((self.lanes, K + 1), core.PLACEHOLDER_TOKEN_ID, dtype=torch.int64)
        cpos = torch.full((self.lanes, K + 1), -1, dtype=torch.int64)
        counts = torch.ones(self.lanes, dtype=torch.int32)
        for s, (toks, p0) in props.items():
            block[s, : len(toks)] = torch.tensor(toks)
            cpos[s, : len(toks)] = torch.arange(p0, p0 + len(toks))
            counts[s] = len(toks)
        if self.spec:
            prop = self.m.propose_draft_tokens(K, block, cpos, counts)
            for s in live:
                n = int(prop.num_valid[s])
                self.drafts[s] = prop.draft_token_ids[s, :n].tolist()
                self.counts[s] = int(counts[s]) if verify else 1
        self._finish()

    def _finish(self):
        for s in range(self.lanes):
            r = self.slots[s]
            if r is not None and self.done.get(r.rid):
                self.m.release_request(s)
                self.slots[s] = None
                self.drafts[s], self.counts[s] = [], 1

    def run(self, max_steps=5000):
        for _ in range(max_steps):
            if not self.waiting and all(s is None for s in self.slots):
                return self.out
            self.step()
        raise AssertionError("runner did not finish")


def make(lanes=1, spec=True, eos_every=0, accept=0.7):
    dev = FakeDevice(lanes, eos_every=eos_every, accept=accept)
    m = core.NC95VLLMAdapter(dev, lanes=lanes, depth=K, speculative=spec, max_model_len=4096, vocab=V)
    return m, dev


def expected(req, seed=None):
    """the bench's tokens: the model's own continuation, cut by the request's stops"""
    s = 0 if not req.sampled else (seed if seed is not None else req.seed)
    hist, out = list(req.prompt), []
    while True:
        t = truth(hist, s, EOS_EVERY)
        out.append(t)
        hist.append(t)
        if (t == core.EOS and not req.ignore_eos) or t in req.stop_ids or len(out) >= req.max_tokens:
            return out


EOS_EVERY = 0


def prompt(i, n=20):
    return [1] + [3 + _h("p", i, j) % (V - 3) for j in range(n - 1)]


# ------------------------------------------------------------------------------------------------ settings
def test_generation_defaults():
    assert core.generation_defaults({}) == {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}  # the model card's
    env = core.GENERATION_ENV
    assert core.generation_defaults({env["min_p"]: "0.02"})["min_p"] == 0.02
    assert core.generation_defaults({env["min_p"]: "0", env["top_p"]: "0.95", env["temperature"]: "0.7"}) == {
        "temperature": 0.7, "top_p": 0.95, "min_p": 0.0}
    for name, bad in (("min_p", "1"), ("min_p", "-0.1"), ("min_p", "x"), ("min_p", "nan"), ("top_p", "0"),
                      ("temperature", "-1")):
        with pytest.raises(core.NC95VLLMError):
            core.generation_defaults({env[name]: bad})


def test_row_sampling():
    def sp(**kw):
        base = dict(temperature=[1.0], top_k=[V], top_p=[1.0], presence_penalty=[0.0], frequency_penalty=[0.0],
                    repetition_penalty=[1.0], seed=[-1], enable_log_probs=[False], min_p=[0.005])
        base.update({k: [v] for k, v in kw.items()})
        return SimpleNamespace(**base)

    r = core.row_sampling(sp(), 0, 7, V)
    assert r.kind == "device" and r.params.min_p == 0.005 and r.params.seed == 7 and r.params.top_k == 0 and r.speculates
    assert core.row_sampling(sp(min_p=0.0), 0, 7, V).params.min_p == 0.0  # the request's own min_p, per row
    assert core.row_sampling(sp(min_p=0.1), 0, 7, V).params.min_p == 0.1
    assert core.row_sampling(sp(top_p=0.9, min_p=0.05), 0, 7, V).params.min_p == 0.05  # host fallback too
    assert core.row_sampling(sp(temperature=0.0), 0, 7, V).params is GREEDY
    assert core.row_sampling(sp(top_k=1, top_p=0.0), 0, 7, V).kind == "greedy"
    assert core.row_sampling(sp(top_p=0.9), 0, 7, V).kind == "model_host"
    assert core.row_sampling(sp(top_k=40), 0, 7, V).kind == "model_host"
    assert core.row_sampling(sp(temperature=0.01), 0, 7, V).kind == "model_host"
    assert core.row_sampling(None, 0, 7, V).kind == "vllm_host"
    for bad in (dict(presence_penalty=0.5), dict(repetition_penalty=1.1), dict(enable_log_probs=True)):
        with pytest.raises(core.NC95VLLMError):
            core.row_sampling(sp(**bad), 0, 7, V)
    no_min_p = sp()
    del no_min_p.min_p  # a plugin without device_min_p support: refused, not silently min_p 0
    with pytest.raises(core.NC95VLLMError, match="min_p"):
        core.row_sampling(no_min_p, 0, 7, V)
    assert core.row_seed(sp(seed=-1), 0) is None and core.row_seed(sp(seed=42), 0) == 42


def test_row_sampling_tells_apart_every_value_it_is_reused_by():
    """row_sampling reuses the answer of equal values: a row that differs in one of them gets its own"""
    base = dict(temperature=1.0, top_k=20, top_p=0.9, min_p=0.05)
    row = lambda seed=7, vocab=V, **kw: core.row_sampling(SimpleNamespace(**{k: [v] for k, v in {**base, **kw}.items()}),
                                                          0, seed, vocab)
    want = lambda seed=7, **kw: SamplingParams(**{**base, **kw}, seed=seed)
    for _ in range(2):
        assert row().params == want()
        for kw in (dict(temperature=0.7), dict(top_k=21), dict(top_p=0.8), dict(min_p=0.1), dict(seed=8)):
            assert row(**kw).params == want(**kw) != want()
        assert row(vocab=20).params == want(top_k=0)  # top_k covers this vocabulary
        assert row(temperature=0.0).params is GREEDY


def test_padded_rows_hold_placeholders_past_their_ids():
    got = core._padded({0: [5], 2: [6, 7], 3: []}, 4, 2)
    p = core.PLACEHOLDER_TOKEN_ID
    assert got.dtype == torch.int32 and got.tolist() == [[5, p], [p, p], [6, 7], [p, p]]


def test_spec_plan_and_context(monkeypatch):
    # N54 S3b: 3-4 streams need the shared paged pool; without it (this test's arm) 3 is refused, 5 always is
    monkeypatch.delenv("NC95_KV_PAGED", raising=False)
    assert core.spec_plan_decision("mtp", 1, 2, 2) == {"k": 2}
    assert core.spec_plan_decision("mtp", 2, 3, 2)["supported_k"] == (2,)
    assert "reject" in core.spec_plan_decision("eagle", 1, 2, 2)
    assert "reject" in core.spec_plan_decision("mtp", 3, 2, 2)
    monkeypatch.setenv("NC95_KV_PAGED", "1")
    assert core.spec_plan_decision("mtp", 3, 2, 2) == core.spec_plan_decision("mtp", 4, 2, 2) == {"k": 2}
    assert "reject" in core.spec_plan_decision("mtp", 5, 2, 2)
    monkeypatch.delenv("NC95_KV_PAGED")
    plan = core.NC95VLLMAdapter.spec_plan(SimpleNamespace(speculative_config=SimpleNamespace(method="mtp")), 2, K)
    assert isinstance(plan, SpecPlan) and plan.effective_k == K and plan.accept_modes == ("argmax_ids",)
    assert plan.supports_narrow_decode
    rej = core.NC95VLLMAdapter.spec_plan(SimpleNamespace(speculative_config=SimpleNamespace(method="mtp")), 1, K + 1)
    assert isinstance(rej, SpecReject) and rej.supported_k == (K,)
    assert core.max_ctx_for(262080, 1) == 262144
    assert core.max_ctx_for(131008, 2) == 131072
    with pytest.raises(core.NC95VLLMError):
        core.max_ctx_for(131072, 2)
    with pytest.raises(core.NC95VLLMError):
        core.max_ctx_for(262144, 1)


def test_capabilities():
    caps = core.BASE_CAPABILITIES
    assert "max_device_top_k" not in caps  # top_k unset rows must stay on the device route
    assert caps["spec_ids_are_sampled"] and caps["supports_sample_on_device"]
    assert not caps["supports_prefix_caching"] and not caps["supports_chunked_prefill"]
    assert caps["spec_requirements"] == ["device_propose", "hidden_feed", "checkpoint_mtp"]


def test_hf_config_and_view(tmp_path, monkeypatch):
    for env in core.GENERATION_ENV.values():
        monkeypatch.delenv(env, raising=False)
    params = {"dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288, "n_heads": 16, "n_kv_heads": 1,
              "vocab_size": 262144, "max_position_embeddings": 1048576, "norm_eps": 1e-5, "rope_theta": 10000.0,
              "tied_embeddings": False, "mtp": {"n_layers": 1, "depth": 3}}
    cfg = core.hf_config_dict(params)
    assert cfg["model_type"] == "nemochonk" and cfg["architectures"] == ["NemoChonkForCausalLM"]
    assert cfg["num_nextn_predict_layers"] == 1 and cfg["num_key_value_heads"] == 1 and cfg["eos_token_id"] == 2
    ck = tmp_path / "ck"
    ck.mkdir()
    (ck / "params.json").write_text(json.dumps(params))
    (ck / "tekken.json").write_text("{}")
    v1 = core.write_view(str(ck), str(tmp_path / "views"))
    assert json.load(open(os.path.join(v1, "config.json"))) == cfg
    assert os.path.islink(os.path.join(v1, "tekken.json"))
    assert not os.path.exists(os.path.join(v1, "params.json"))  # vLLM's tokenizer loader would parse it (and fail)
    assert json.load(open(os.path.join(v1, "generation_config.json"))) == {
        "bos_token_id": 1, "eos_token_id": 2, "temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
    assert core.write_view(str(ck), str(tmp_path / "views")) == v1
    monkeypatch.setenv(core.GENERATION_ENV["min_p"], "0.01")  # other defaults: another view
    v2 = core.write_view(str(ck), str(tmp_path / "views"))
    assert v2 != v1 and json.load(open(os.path.join(v2, "generation_config.json")))["min_p"] == 0.01
    real = "/data/models/NemoChonk-Nano-95B-A7B-Preview/params.json"
    if os.path.exists(real):
        c = core.hf_config_dict(json.load(open(real)))
        assert (c["hidden_size"], c["num_hidden_layers"], c["vocab_size"], c["num_nextn_predict_layers"]) == (
            3072, 72, 262144, 1)


# ------------------------------------------------------------------------------------------------ B=1 serving
@pytest.mark.parametrize("sampled", [False, True])
def test_b1_tokens_are_the_bench_tokens(sampled):
    m, dev = make()
    runner = FakeRunner(m, 1)
    reqs = [Req(f"r{i}", prompt(i), max_tokens=30 + 7 * i, temperature=1.0 if sampled else 0.0,
                seed=1000 + i if sampled else None) for i in range(4)]
    for r in reqs:
        runner.add(r)
    out = runner.run()
    for r in reqs:
        assert out[r.rid] == expected(r), r.rid
    assert dev.point_mass == 0  # every device step verified the device's own drafts (the bench's steps)
    assert m.reqs == [None] and m.slot_lane == [None]
    # each request's device steps = the bench loop's steps (no extra device work for the commit queue)
    spec_steps = sum(1 for e in dev.log if e[0] == "spec")
    assert spec_steps == sum(bench_steps(r) for r in reqs)


def bench_steps(req):
    """tools/n23_bench's step count for this request on the fake device"""
    d = FakeDevice(1)
    seed = 0 if not req.sampled else req.seed
    from models.demos.blackhole.nc95.tt.sampling import SamplingParams

    params = None if not req.sampled else SamplingParams(temperature=1.0, min_p=0.005, seed=seed)
    t0, _, drafts = d.prefill(0, req.prompt, params, True, False)
    gen, steps = [t0], 0
    while len(gen) < req.max_tokens and gen[-1] != core.EOS:
        em, drafts = d.spec_step({0: (gen[-1], drafts, len(req.prompt) + len(gen) - 1, params)})[0]
        steps += 1
        gen += em
    return steps


def test_unseeded_sampled_request_gets_a_fixed_seed():
    m, dev = make()
    runner = FakeRunner(m, 1)
    r = Req("u", prompt(9), max_tokens=25, temperature=1.0, seed=None)
    runner.add(r)
    out = runner.run()
    assert out["u"] == expected(r, seed=dev.seed[0])


# ------------------------------------------------------------------------------------------------ (i) stops
@pytest.mark.parametrize("stop", ["eos", "stop_id", "max_tokens"])
def test_stop_inside_queued_tokens(stop):
    """A stop inside a multi-token answer / the queue ends the request at the right token: nothing past it reaches the
    client, the lane is free, and the reuse record holds no device-ahead token past the stop."""
    global EOS_EVERY
    EOS_EVERY = 11 if stop == "eos" else 0
    try:
        hits = 0
        for i in range(12):
            m, dev = make(eos_every=EOS_EVERY, accept=0.9)
            runner = FakeRunner(m, 1)
            exp_free = expected(Req("x", prompt(100 + i), max_tokens=60, ignore_eos=True))
            stop_ids = (exp_free[9],) if stop == "stop_id" else ()
            r = Req("x", prompt(100 + i), max_tokens=8 if stop == "max_tokens" else 60, stop_ids=stop_ids)
            runner.add(r)
            out = runner.run()["x"]
            exp = expected(r)
            assert out == exp
            last = exp[-1]
            if stop == "eos":
                assert last == core.EOS or len(exp) == r.max_tokens
            if stop == "stop_id":
                assert last in stop_ids
            assert m.reqs == [None] and m.slot_lane == [None]
            rec = m.records[0]
            assert rec[: len(r.prompt)] == r.prompt
            tail = rec[len(r.prompt) :]
            assert tail == exp[: len(tail)]  # a prefix of what the client got: no token past the stop
            assert len(dev.hist[0]) - 1 >= len(rec)  # every recorded row is in the device's KV
            if len(dev.hist[0]) > len(r.prompt) + len(exp):
                hits += 1  # the device had emitted past the stop
        assert hits > 0  # the case under test happened
    finally:
        EOS_EVERY = 0


def test_eos_mid_answer_is_last_token():
    """EOS inside one verify answer: the runner commits past it, the scheduler cuts at it; the model's next call is
    the release (no further decode), and the record stops at or before the EOS."""
    global EOS_EVERY
    EOS_EVERY = 5
    try:
        seen = False
        for i in range(30):
            m, dev = make(eos_every=5, accept=0.95)
            runner = FakeRunner(m, 1)
            r = Req("e", prompt(300 + i), max_tokens=50)
            runner.add(r)
            out = runner.run()["e"]
            assert out == expected(r)
            last_delivery = runner.deliveries["e"][-1][1]
            if core.EOS in out and len(last_delivery) > 1:
                seen = True
            assert core.EOS not in m.records[0][len(r.prompt) : -1]
        assert seen
    finally:
        EOS_EVERY = 0


# ------------------------------------------------------------------------------------------------ (ii) streaming
def streaming_profile(runner, m, rid):
    """per committed token: the runner step that delivered it (a client sees each step's tokens at once)"""
    return [step for step, toks in runner.deliveries[rid] for _ in toks]


def test_streaming_lag_at_most_one_step():
    """B=1 streaming: tokens arrive in order, each one at most one call after the device emitted it, and the calls
    equal the bench's device steps (+1 per request for the ordinary first decode answered from the queue)."""
    tot_lag = tot_tok = 0
    for i in range(6):
        m, dev = make(accept=0.7)
        runner = FakeRunner(m, 1)
        r = Req(f"s{i}", prompt(200 + i), max_tokens=80, temperature=1.0, seed=77 + i)
        runner.add(r)
        req_log = []
        orig = m.release_request

        def rel(slot, orig=orig):
            req_log.append(m.reqs[m.slot_lane[slot]].summary())
            orig(slot)

        m.release_request = rel
        out = runner.run()[r.rid]
        assert out == expected(r)
        s = req_log[0]
        tot_lag += s["lagged_tokens"]
        tot_tok += len(out) - 1
        # every lagged token came one call late, never more (verify steps with K drafts drain a queue of <= K)
        assert s["queued_answers"] <= 1
        steps = streaming_profile(runner, m, r.rid)
        assert steps == sorted(steps)
    assert tot_lag < tot_tok
    print(f"N35 streaming: {tot_lag}/{tot_tok} decode tokens delivered one step late")


def test_lag_bounded_per_token():
    m, dev = make(accept=0.9)
    runner = FakeRunner(m, 1)
    r = Req("t", prompt(7), max_tokens=120, temperature=1.0, seed=5)
    runner.add(r)
    emitted_call = {}
    orig = dev.spec_step

    def spec_step(steps):
        res = orig(steps)
        for lane, (em, _) in res.items():
            base = len(dev.hist[lane]) - len(em) - len(r.prompt)
            for j in range(len(em)):
                emitted_call[base + j] = m.calls
        return res

    dev.spec_step = spec_step
    runner.run()
    # call index of each decode call = runner step - 1 (step 1 is the prefill)
    idx = 1
    for step, toks in runner.deliveries["t"][1:]:
        for _ in toks:
            assert step - 1 - emitted_call[idx] in (0, 1), (idx, step, emitted_call[idx])
            idx += 1


# ------------------------------------------------------------------------------------------------ B=2
def test_b2_two_spec_lanes_and_remap():
    m, dev = make(lanes=2)
    runner = FakeRunner(m, 2)
    reqs = [Req("a", prompt(1), max_tokens=50, temperature=1.0, seed=11), Req("b", prompt(2), max_tokens=35),
            Req("c", prompt(3), max_tokens=20, temperature=1.0, seed=13)]
    for r in reqs:
        runner.add(r)
    out = runner.run()
    for r in reqs:
        assert out[r.rid] == expected(r), r.rid
    assert any(e == ("spec", (0, 1)) for e in dev.log)  # the B-lane step ran
    assert dev.point_mass == 0


def test_b2_two_requests_with_different_min_p():
    """per-request min_p: each lane's device params carry its own request's min_p on every step"""
    m, dev = make(lanes=2)
    runner = FakeRunner(m, 2)
    reqs = [Req("a", prompt(1), max_tokens=40, temperature=1.0, seed=11, min_p=0.005),
            Req("b", prompt(2), max_tokens=40, temperature=1.0, seed=13, min_p=0.0)]
    for r in reqs:
        runner.add(r)
    out = runner.run()
    for r in reqs:
        assert out[r.rid] == expected(r), r.rid
    assert any(e == ("spec", (0, 1)) for e in dev.log)  # both lanes in one device step
    seen = {}
    for lane, mp in dev.min_p:
        seen.setdefault(lane, set()).add(mp)
    assert seen == {0: {0.005}, 1: {0.0}}, seen


def test_b2_slot_remap():
    m, dev = make(lanes=2)
    runner = FakeRunner(m, 2)
    a, b = Req("a", prompt(1), max_tokens=30), Req("b", prompt(2), max_tokens=30)
    runner.add(a)
    runner.add(b)
    runner.step()  # both prefilled in one call
    for _ in range(3):
        runner.step()
    # the runner swaps the two slots (a gather), carried by the next decode's slot_remap
    lanes_before = list(m.slot_lane)
    orig = m.decode_forward

    def remapped(**kw):
        kw["slot_remap"] = torch.tensor([1, 0])
        return orig(**kw)

    runner.slots = runner.slots[::-1]
    runner.drafts = runner.drafts[::-1]
    runner.counts = runner.counts[::-1]
    m.decode_forward = remapped
    runner.step()
    m.decode_forward = orig
    assert m.slot_lane == lanes_before[::-1]
    m.note_state_slots_moved({0: 1, 1: 0})
    out = runner.run()
    assert out["a"] == expected(a) and out["b"] == expected(b)


def test_b2_host_row_turns_steps_ordinary():
    """a penalized request next to a sampled one: every step is an ordinary host-sampled decode; the spec lane answers
    with a point mass from its queue (one device step per refill) and both are exact"""
    m, dev = make(lanes=2)
    runner = FakeRunner(m, 2)
    a = Req("a", prompt(4), max_tokens=40, temperature=1.0, seed=21)
    b = Req("b", prompt(5), max_tokens=30, temperature=1.0, seed=22, penalty=0.3)
    runner.add(a)
    for _ in range(3):
        runner.step()  # a speculates alone first (a prefill batch with a host row would be host-sampled whole)
    runner.add(b)
    out = runner.run()
    # b is host-sampled by "vLLM" (argmax of our logits = the fake's draw under b's own seed)
    assert out["a"] == expected(a)
    assert out["b"] == expected(Req("b", prompt(5), max_tokens=30))  # host lane: seed unknown to the model -> 0
    assert "ordinary_host" in runner.kinds
    assert m.counters["queue_answers"] > 0


def test_b1_host_and_model_host_lanes():
    m, dev = make()
    runner = FakeRunner(m, 1)
    lp = Req("lp", prompt(6), max_tokens=15, logprobs=True)
    tp = Req("tp", prompt(7), max_tokens=15, temperature=1.0, top_p=0.9, seed=3)
    runner.add(lp)
    runner.add(tp)
    out = runner.run()
    assert out["lp"] == expected(Req("lp", prompt(6), max_tokens=15))
    assert out["tp"] == expected(tp)
    assert not any(e[0] == "spec" for e in dev.log)  # neither speculates
    assert m.counters["plain_logits_steps"] > 0 and m.counters["plain_id_steps"] > 0


def test_changed_drafts_stay_exact():
    """drafts vLLM shortened or altered (a capped / dropped proposal): still the bench's tokens"""
    for i in range(5):
        m, dev = make()
        runner = FakeRunner(m, 1, corrupt_drafts=0.4, rng=random.Random(i))
        r = Req("c", prompt(50 + i), max_tokens=60, temperature=1.0, seed=99 + i)
        runner.add(r)
        assert runner.run()["c"] == expected(r)


def test_mtp_off_b1():
    m, dev = make(spec=False)
    runner = FakeRunner(m, 1, spec=False)
    r = Req("o", prompt(8), max_tokens=20, temperature=1.0, seed=4)
    runner.add(r)
    assert runner.run()["o"] == expected(r)
    with pytest.raises(core.NC95VLLMError):
        core.NC95VLLMAdapter(FakeDevice(2), lanes=2, depth=K, speculative=False, max_model_len=4096)


def test_desync_is_refused():
    m, dev = make()
    runner = FakeRunner(m, 1)
    runner.add(Req("d", prompt(10), max_tokens=20))
    runner.step()
    runner.out["d"][-1] = 3 + (runner.out["d"][-1] + 1 - 3) % (V - 3)  # vLLM's history is not the device's
    with pytest.raises(core.NC95VLLMError):
        runner.step()


def test_refusals():
    m, _ = make()
    with pytest.raises(core.NC95VLLMError):
        m.prefill_forward(tokens=torch.ones(1, 4, dtype=torch.int64), prompt_lens=[4], start_pos=[2])
    with pytest.raises(core.NC95VLLMError):
        m.prefill_forward(tokens=torch.ones(1, 4, dtype=torch.int64), prompt_lens=[4], pixel_values=torch.zeros(1))
    m.prefill_forward(tokens=torch.ones(1, 4, dtype=torch.int64), prompt_lens=[4], sampling_params=None)
    with pytest.raises(core.NC95VLLMError):  # an argmax_ids verify of a host-sampled step
        m.decode_forward(tokens=torch.ones(1, K + 1, dtype=torch.int64), start_pos=torch.tensor([[4, 5, 6]]),
                         spec_mode="argmax_ids", num_valid_drafts=torch.tensor([0]))
    with pytest.raises(TypeError):
        m.decode_forward(tokens=torch.ones(1, 1, dtype=torch.int64), start_pos=torch.tensor([4]), reset_batch=True)
    with pytest.raises(core.NC95VLLMError):
        m.propose_draft_tokens(K + 1, torch.zeros(1, K + 1), torch.zeros(1, K + 1), torch.ones(1))


def test_lane_request_units():
    req = core.LaneRequest(lane=0, slot=0, prompt=[1, 5, 6], mode="spec", kind="greedy", params=GREEDY, seed=None)
    req.absorb([10], [11, 12], call=0)  # the prefill's token + start drafts
    req.sync(10, 3, scheduled=True)
    assert req.queue == [] and req.proposal(K) == [11, 12] and req.needs_step([11, 12])
    req.absorb([11, 12, 13], [14, 15], call=1)  # all drafts accepted + bonus
    assert req.answer([11, 12], call=1) == [11, 12, 13]
    # vLLM offered only one draft: commits [11, 12]; 13 stays queued, offered first next time
    for t, p in ((11, 4), (12, 5)):
        req.sync(t, p)
    assert req.queue == [13] and req.proposal(K) == [13, 14]
    assert req.device_drafts([13, 14], K) == [14, 15] and req.needs_step([13, 14])
    assert not req.needs_step([]) and req.answer([], call=2) == [13]  # an ordinary decode: from the queue
    assert not req.needs_step([99, 14]) and req.answer([99, 14], call=2) == [13]  # a draft off the queue
    assert req.device_drafts([13, 99], K) == [99, 15]  # vLLM's draft (point mass on the device), then the device's
    req.sync(12, 5, scheduled=True)
    # toks [10, 11, 12, 13]; the device KV holds rows < 3 + 3 (13 is the device's next input)
    assert req.reuse_record() == [1, 5, 6, 10, 11, 12]
    req.sync(13, 6, scheduled=True)
    assert req.reuse_record() == [1, 5, 6, 10, 11, 12]  # 13 committed but not yet in the KV
    with pytest.raises(core.NC95VLLMError):
        req.sync(12, 5)  # a commit moving back
    with pytest.raises(core.NC95VLLMError):
        req.sync(77, 6)  # not the device's token


# ------------------------------------------------------------------------------------------------ fp32 parameters (V6)
def _fp32(v):
    return float(torch.tensor([v], dtype=torch.float32).item())


def test_the_plugins_fp32_parameters_come_back_as_the_clients_decimals():
    """q38fn test_no_device_the_plugins_fp32_parameters_come_back_as_the_clients_decimals"""
    assert _fp32(0.7) != 0.7 and core.fp32_decimal(_fp32(0.7)) == 0.7
    for value in (0.95, 0.6, 1.0, 0.123, 1.5, 0.0, 0.005, 0.05, 0.1, 0.8):
        assert core.fp32_decimal(_fp32(value)) == value


TEMPS = (0.05, 0.1, 0.3, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 0.95, 1.0, 1.1, 1.3, 1.5, 2.0)
MIN_PS = (0.0, 0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5)


def _plugin_row(temperature, min_p, top_p=1.0, top_k=V):
    """one row as the plugin hands it over: fp32 tensors (TTMinPSamplingParams from the input batch's tensors)"""
    f = lambda v: torch.tensor([v], dtype=torch.float32)  # noqa: E731
    return SimpleNamespace(temperature=f(temperature), top_k=torch.tensor([top_k]), top_p=f(top_p),
                           presence_penalty=f(0.0), frequency_penalty=f(0.0), repetition_penalty=f(1.0),
                           seed=torch.tensor([-1]), enable_log_probs=torch.tensor([False]), min_p=f(min_p))


@pytest.mark.parametrize("temperature", TEMPS)
def test_device_constants_from_vllm_equal_the_benchs(temperature):
    """the device words (c, Yth, dmax) of a vLLM row equal the bench's SamplingParams(the client's decimals) over the
    grid, including T 0.6 / 0.7 / 0.8 and min_p 0.05 / 0.1 where the raw fp32 values give other constants"""
    for min_p in MIN_PS:
        got = core.row_sampling(_plugin_row(temperature, min_p), 0, 7, V)
        bench = SamplingParams(temperature=temperature, top_p=1.0, min_p=min_p, top_k=0, seed=7)
        assert got.kind == "device" and got.params == bench, (temperature, min_p, got.params)
        assert got.params.words() == bench.words()
    for top_p in (0.9, 0.95):  # the host fallback's parameters too
        got = core.row_sampling(_plugin_row(temperature, 0.05, top_p=top_p), 0, 7, V)
        assert got.kind == "model_host"
        assert got.params == SamplingParams(temperature=temperature, top_p=top_p, min_p=0.05, top_k=0, seed=7)


def test_raw_fp32_values_would_differ():
    """the case the mapping exists for (inventory V6): the raw fp32 temperature / min_p give other device constants"""
    for t, mp in ((0.7, 0.005), (0.6, 0.005), (0.8, 0.005), (1.0, 0.1), (1.0, 0.05)):
        raw = SamplingParams(temperature=_fp32(t), min_p=_fp32(mp), seed=7)
        bench = SamplingParams(temperature=t, min_p=mp, seed=7)
        assert raw.words() != bench.words(), (t, mp)


# ------------------------------------------------------------------------------------------------ empty multimodal fields
# the same shapes through the frontend guard and the adapter's prefill: a text prompt with empty multimodal fields is
# served by both, media is refused by both (the guard as a 400; prefill_forward would be an engine stop)
EMPTY_MEDIA = [None, [], (), [None, None], ([], (None,)), {}, {"image": []}, {"image": None}, torch.zeros(0),
               [torch.zeros(0), None]]
SOME_MEDIA = [torch.zeros(1, 3), [None, torch.zeros(1)], {"image": [object()]}, [object()]]


@pytest.mark.parametrize("value", EMPTY_MEDIA, ids=repr)
def test_empty_multimodal_fields_are_served_by_the_guard_and_the_prefill(value):
    from models.demos.blackhole.nc95.tools import nc95_vllm_guard as guard

    cfg = SimpleNamespace(model_config=SimpleNamespace(architectures=["NemoChonkForCausalLM"]))
    ids = [1, 1000, 1001, 1002]
    for key in guard.MULTIMODAL_KEYS:
        assert guard.frontend_request_refusal(cfg, {"prompt_token_ids": ids, key: value}, SimpleNamespace()) is None
    for key in core.MULTIMODAL_KWARGS:
        m, _ = make()
        m.prefill_forward(tokens=torch.tensor([ids]), prompt_lens=[4], sampling_params=None, **{key: value})


@pytest.mark.parametrize("value", SOME_MEDIA, ids=lambda v: type(v).__name__)
def test_present_media_is_refused_by_the_guard_and_the_prefill(value):
    from models.demos.blackhole.nc95.tools import nc95_vllm_guard as guard

    cfg = SimpleNamespace(model_config=SimpleNamespace(architectures=["NemoChonkForCausalLM"]))
    for key in guard.MULTIMODAL_KEYS:
        why = guard.frontend_request_refusal(cfg, {"prompt_token_ids": [1, 1000], key: value}, SimpleNamespace())
        assert why is not None and "text only" in why
    for key in core.MULTIMODAL_KWARGS:
        m, _ = make()
        with pytest.raises(core.NC95VLLMError, match="text only"):
            m.prefill_forward(tokens=torch.tensor([[1, 1000, 1001, 1002]]), prompt_lens=[4], sampling_params=None,
                              **{key: value})
