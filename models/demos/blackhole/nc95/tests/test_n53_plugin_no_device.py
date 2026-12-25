# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N53: the plugin's own runner (its synchronous test harness, over the real InputBatch and _prepare_model_inputs) driving
the nc95 adapter on N53's fake device: the plugin decides where each prefill samples and which steps are held for masks.
Structured requests that think first (choice, regex), that are constrained from the first token (the parser's JSON, tool
and automatic grammars) and plain ones; one and two streams. Needs vLLM and a plugin checkout (skipped otherwise):

    PYTHONPATH=<plugin>/src:$PWD python -m pytest models/demos/blackhole/nc95/tests/test_n53_plugin_no_device.py
"""

from __future__ import annotations

import collections
import importlib
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")
plugin = pytest.importorskip("vllm_tt_plugin")
ROOT = Path(plugin.__file__).resolve().parents[2]
if not (ROOT / "tests" / "spec" / "test_spec_device_grammar.py").exists():
    pytest.skip("the plugin is not a source checkout with N53's tests", allow_module_level=True)

from vllm.sampling_params import SamplingParams, StructuredOutputsParams
from vllm.v1.core.sched.output import CachedRequestData, GrammarOutput, SchedulerOutput
from vllm_tt_plugin import model_runner as MR
from vllm_tt_plugin.scheduler import set_tt_scheduler_output_field
from vllm_tt_plugin.spec_decode import SpecPlan
from vllm_tt_plugin.structured_output import TT_UNCONSTRAINED_STRUCTURED_REQ_IDS_ATTR as FREE

from models.demos.blackhole.nc95.tests import test_n53_grammar_no_device as N
from models.demos.blackhole.nc95.tests import test_vllm_core_no_device as B
from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
from models.demos.blackhole.nc95.tt import grammar as GR

V, K = B.V, B.K


@pytest.fixture
def harness(monkeypatch):
    """the plugin's test modules, imported from its checkout whatever package is called `tests` here"""
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "tests" or k.startswith("tests.")}
    monkeypatch.syspath_prepend(str(ROOT / "tests" / "host-stubs"))
    monkeypatch.syspath_prepend(str(ROOT))
    importlib.invalidate_caches()
    H = importlib.import_module("tests.spec.sampled_sync_harness")
    C = importlib.import_module("tests.spec.test_spec_sampled_controls_runner")
    D = importlib.import_module("tests.spec.test_spec_device_grammar")
    assert C.SAMPLED_VOCAB_SIZE == V
    monkeypatch.setattr(H, "MAX_NUM_REQS", 2)
    monkeypatch.setattr(C.sync_harness, "MAX_NUM_REQS", 2)
    monkeypatch.setenv("NC95_SPEC_DEPTH", str(K))
    from vllm_tt_plugin import spec_decode

    monkeypatch.setattr(core, "spec_types", lambda: spec_decode)
    yield H, D
    for k in [k for k in sys.modules if k == "tests" or k.startswith("tests.")]:
        del sys.modules[k]
    sys.modules.update(saved)


class Adapter(core.NC95VLLMAdapter):
    @classmethod
    def spec_plan(cls, cfg, n, k):  # the plan itself, without a vLLM config
        return SpecPlan(effective_k=K, lanes_per_request=1, extra_bytes_per_seq=0, extra_bytes_per_token=0,
                        accept_modes=("argmax_ids",), drafter_state="internal", supports_narrow_decode=True)


def _prefill(r, H, ids, free):
    """the runner's own model input for the prefill step of `ids`"""
    out = SchedulerOutput.make_empty()
    out.num_scheduled_tokens = dict.fromkeys(ids, H.PROMPT_LEN)
    out.total_num_scheduled_tokens = H.PROMPT_LEN * len(ids)
    out.scheduled_cached_reqs = CachedRequestData(
        req_ids=list(ids), resumed_req_ids=set(), new_token_ids=[[] for _ in ids], all_token_ids={},
        new_block_ids=[None for _ in ids], num_computed_tokens=[0 for _ in ids], num_output_tokens=[0 for _ in ids])
    for q in ids:
        r.input_batch.num_computed_tokens_cpu[r.input_batch.req_id_to_index[q]] = 0
    set_tt_scheduler_output_field(out, FREE, frozenset(free))
    return MR.TTModelRunner._prepare_model_inputs(r, out, None)


def drive(harness, specs, rule, n=40, corrupt=0.2, together=False, seed=0):
    """specs: (id, structured, temperature, first prompt token). Returns (outputs, where each prefill sampled, steps)"""
    H, D = harness
    rng, dev = random.Random(seed), N.GDevice(2, accept=0.85)
    m = Adapter(dev, lanes=2, depth=K, speculative=True, max_model_len=4096, vocab=V)
    r = D._runner(m, k=K)
    r._spec_drafts_from_model, r._spec_method = True, "mtp"
    st, ids, on_device, steps = {s[0] for s in specs if s[1]}, [s[0] for s in specs], {}, collections.Counter()
    params = {}
    for i, (rid, structured, temp, start) in enumerate(specs):
        sp = SamplingParams(temperature=temp, seed=100 + i, min_p=0.005 if temp else 0.0, ignore_eos=True,
                            **({"structured_outputs": StructuredOutputsParams(regex="x")} if structured else {}))
        H._add_request(r, rid, sp, start)
        params[rid] = sp
    for grp in ([ids] if together else [[q] for q in ids]):
        r1 = D._runner(m, k=K)  # (a prefill step's batch holds the scheduled requests only)
        r1._spec_drafts_from_model, r1._spec_method = True, "mtp"
        for q in grp:
            H._add_request(r1, q, params[q], next(s[3] for s in specs if s[0] == q))
        mi = _prefill(r1, H, grp, [q for q in grp if q in st and rule(q, []) is None])
        dev_s = bool(mi.perform_device_sampling)
        assert mi.input_tokens.shape[0] == len(grp)
        rows = [r.input_batch.req_id_to_index[q] for q in grp]
        res = m.prefill_forward(tokens=mi.input_tokens, prompt_lens=mi.prompt_lens, empty_slots=rows,
                                sampling_params=mi.tt_sampling_params if dev_s else None)
        for x, (q, ix) in enumerate(zip(grp, rows)):
            mk = rule(q, []) if q in st else None
            lg = res[x, 0]
            t = int(lg) if dev_s else int((lg if mk is None else GR.mask_logits(lg, mk)).argmax())
            on_device[q] = dev_s
            r.input_batch.token_ids_cpu[ix, H.PROMPT_LEN] = t
            r.input_batch.num_tokens[ix] = H.PROMPT_LEN + 1
            r.requests[q].output_token_ids.append(t)
    while any(len(H._output(r, q)) < n for q in ids):
        drafts = {}
        for q in ids:
            d, v = list(r._proposed_draft_token_ids.pop(q, [])), []
            if d and rng.random() < corrupt:
                d[rng.randrange(len(d))] = rng.randrange(3, V)
            for t in d:
                if q in st and not GR.allows(rule(q, H._output(r, q) + v), t):
                    break
                v.append(t)
            drafts[q] = v
        free = frozenset(q for q in st if rule(q, H._output(r, q) + drafts[q]) is None)  # vLLM's constraint start
        mi = H._build(r, *ids, drafts=drafts, unconstrained=free)
        held, g = [q for q in ids if q in st and q not in free], None
        if held:
            sets = [rule(q, H._output(r, q) + drafts[q][:j]) for q in held for j in range(len(drafts[q]) + 1)]
            ones = torch.full((V // 32,), -1, dtype=torch.int32)
            g = GrammarOutput(held, torch.stack([ones if s is None else torch.from_numpy(s) for s in sets]).numpy())
        r._finish_front_packed_sync(g, fwd=r._forward_with_model_input(mi))
        assert bool(held) == bool(mi.defer_device_sampling)
        steps["held" if held else "now", "verify" if mi.spec_mode else "narrow"] += 1
    return {q: H._output(r, q)[:n] for q in ids}, on_device, steps


def truth(spec, i, rule, st, n, drawn_by_host, monkeypatch):
    rid, _, temp, start = spec
    monkeypatch.setattr(N, "rule", rule)
    req = B.Req(rid, [(start + j) % V for j in range(4)], temperature=temp, seed=100 + i, max_tokens=n, ignore_eos=True)
    out, hist, s = [], list(req.prompt), req.seed if temp else 0
    while len(out) < n:
        t = N.gtruth(hist, s if out or not drawn_by_host else 0, rule(rid, out) if rid in st else None)
        out.append(t)
        hist.append(t)
    return out


@pytest.mark.parametrize("beside", [None, "choice", "json", "plain"])
@pytest.mark.parametrize("where", [None, 0, 1, 2, 3, 4, 5, 6, 7])
def test_the_plugin_and_the_adapter_agree_on_when_a_grammar_starts(harness, monkeypatch, beside, where):
    """where: the output token that ends the thinking (None: constrained from the first token, i.e. the parser's JSON,
    tool_choice auto / required and automatic chat grammars). Fails with the plugin before the prefill announced it"""
    late = N.ends_at(3 if where is None else where)
    now = N.ends_at(-1)

    def rule(rid, out):
        return (now if rid.startswith("json") or (where is None and rid == "s") else late)(rid, out)

    total = collections.Counter()
    for seed in range(4):
        for t in (0.0, 1.0):
            specs = [("s", True, t, seed + 3)]
            if beside:
                specs.append((beside, beside != "plain", 1.0 - t, seed + 20))
            st = {x[0] for x in specs if x[1]}
            out, on_device, steps = drive(harness, specs, rule, seed=seed)
            assert on_device == {q: q not in st for q in on_device}  # a plain request keeps its device-sampled prefill
            for i, x in enumerate(specs):
                assert out[x[0]] == truth(x, i, rule, st, 40, x[0] in st, monkeypatch), x
            total += steps
    assert total["held", "verify"] > 40
    assert where is None or where < 4 or beside == "json" or total["now", "verify"] > 0  # not held while thinking


def test_a_plain_request_prefilled_in_the_same_call(harness, monkeypatch):
    """one forward has one sampler: beside a structured request in the same prefill call a plain one is drawn by vLLM (as
    before for JSON), and speculates afterwards all the same"""
    rule, specs = N.ends_at(5), [("s", True, 1.0, 3), ("plain", False, 1.0, 20)]
    out, on_device, _ = drive(harness, specs, rule, together=True)
    assert on_device == {"s": False, "plain": False}
    for i, x in enumerate(specs):
        assert out[x[0]] == truth(x, i, rule, {"s"}, 40, True, monkeypatch)


def test_a_dead_end_finishes_with_an_error():
    """the empty set becomes {EOS} (nc95_vllm_core.mask_rows). vLLM's stop check calls that a normal stop, then its grammar
    rejects the token and the status becomes an error; an EOS the grammar does allow stays a normal stop"""
    xgr = pytest.importorskip("xgrammar")
    from vllm.v1.request import RequestStatus
    from vllm.v1.structured_output.backend_xgrammar import XgrammarGrammar

    vocab = ["<unk>", "<s>", "</s>"] + [chr(i) for i in range(32, 93)]
    info = xgr.TokenizerInfo(vocab, vocab_size=V, stop_token_ids=[core.EOS])
    ctx = xgr.GrammarCompiler(info).compile_regex("AB")
    g = XgrammarGrammar(matcher=xgr.GrammarMatcher(ctx), vocab_size=V, ctx=ctx)
    a, b = vocab.index("A"), vocab.index("B")
    call = core.DecodeCall(1, 1, None, [[a]], [5], [0], [0])
    (only,) = core.mask_rows(torch.zeros(1, V // 32, dtype=torch.int32), call, V)[0]
    assert [t for t in range(V) if GR.allows(only, t)] == [core.EOS]
    assert g.accept_tokens("r", [a]) and not g.accept_tokens("r", [core.EOS])  # unfinished: rejected
    assert g.accept_tokens("r", [b]) and g.accept_tokens("r", [core.EOS])
    assert str(RequestStatus.get_finished_reason(RequestStatus.FINISHED_ERROR)) == "error"
    from vllm.entrypoints.generate.base.serving import GenerateBaseServing
    from vllm.exceptions import GenerationError

    with pytest.raises(GenerationError) as e:
        GenerateBaseServing._raise_if_error(SimpleNamespace(), "error", "r")
    assert int(e.value.status_code) == 500
