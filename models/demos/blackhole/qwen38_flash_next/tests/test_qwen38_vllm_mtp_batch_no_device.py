# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M4 W20: MTP under vLLM at ``--max-num-seqs`` B > 1 (``Qwen38MTPBatchForCausalLM``) on scripted MTP lanes.

The chain is V7's scripted MTP chain (``FakeMTPChain``: prefill, the first token); each lane is another scripted MTP
chain that the import loads with the chain's committed history, plus the two lane-only calls: the restart pass (a
whole commit stays in verify mode and the next pass is fed placeholder drafts) and the host-sampled half pass. The
reference for every lane is the same request served alone by the one-sequence MTP class (``PluginLoop``) on its own
chain: a lane's stream must match it token for token, greedy and seeded sampled. ``BatchLoop`` drives the adapter as
the plugin's runner does with B rows (rule 2: a host-sampled row makes the whole step an ordinary decode on vLLM's
host sampler; a verify when any row has drafts or an unresolved count; a proposal after every step; padding rows at
position -1).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.chat import TOKENIZER_SIZE, VOCAB_SIZE
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_batch_no_device import rows_params
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_mtp_no_device import (
    K,
    FakeMTPChain,
    PluginLoop,
    draft_hits,
    make_mtp_adapter,
    plugin_spec,
    reference,
    spread_logits,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import (
    greedy_params,
    next_token,
    prompt,
    sampled_params,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp as mtp_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp_batch as mtp_batch
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatChainError, Qwen38ChatSession


@pytest.fixture(autouse=True)
def _spec_types(monkeypatch):
    monkeypatch.setattr(mtp_adapter, "spec_types", lambda: plugin_spec)
    monkeypatch.setattr(mtp_batch, "spec_types", lambda: plugin_spec)


# -- the scripted lanes ----------------------------------------------------------------------------------------------


def one_hot_logits(history: list[int]) -> torch.Tensor:
    logits = torch.full((VOCAB_SIZE,), -5.0)
    logits[next_token(history)] = 10.0
    logits[TOKENIZER_SIZE + 3] = 50.0  # an LM-head padding row: the adapter masks it
    return logits


class FakeMTPLaneChain(FakeMTPChain):
    """One lane: V7's pass loop, plus ``mtp_restart`` and the half pass (``Qwen38MTPLaneChain``'s calls)."""

    def __init__(self, *, spread: bool) -> None:
        super().__init__(spread=spread)
        self.half = None
        self.restarts: list[int] = []
        self.halves: list[int] = []

    def mtp_restart(self, tokens):
        assert self.mtp.chain is not None and self.guard_depth == 1 and self.half is None
        assert list(tokens[1:]) == [mtp_batch.BOOTSTRAP_DRAFT_TOKEN] * K
        assert tokens[0] == self.mtp.chain.next_tokens[0]
        self.inputs.extend(self.pending)
        self.restarts.append(len(self.inputs))
        return self._pass(list(tokens))

    def half_begin(self, token, position, ple_context, *, decide, sampled):
        assert self.half is None
        if self.mtp.chain is None:  # the lane opens its pass loop (verify mode)
            self.decide = decide
            self.mtp.chain = SimpleNamespace(next_tokens=None)
        elif self.pending is not None:  # the commit trace commits the whole last pass
            self.inputs.extend(self.pending)
            self.pending = None
        assert len(self.inputs) == position, (len(self.inputs), position)
        history = self.inputs + [token]
        logits = spread_logits(history) if self.spread else one_hot_logits(history)
        self.half = SimpleNamespace(position=position, token=int(token), logits=logits)
        self.halves.append(position)
        return self.half

    def half_complete(self, chosen):
        half, self.half = self.half, None
        assert half is not None and len(self.inputs) == half.position
        self.pending = [half.token]
        after = self.inputs + self.pending
        hits = draft_hits(len(after))
        drafts, context = [], after + [chosen]
        for index in range(K):
            true = next_token(context)
            drafts.append(true if index < hits else true + 1)
            context.append(drafts[-1])
        self.mtp.chain = SimpleNamespace(next_tokens=(int(chosen), *drafts))
        fed = (half.token,) + (0,) * K
        self.passes.append((half.position, fed, 0))
        return SimpleNamespace(accepted=0, argmaxes=(int(chosen),) + (0,) * (K + 27), tokens=fed)


class FakeMTPLanes:
    """``Qwen38ChainMTPLanes``'s runtime surface: ``lanes``, ``lane(i).chain``, ``import_from_chain``, ``release``."""

    def __init__(self, chain: FakeMTPChain, lanes: int, *, spread: bool, batch: bool = False) -> None:
        self.chain = chain
        self.lanes = lanes
        self.items = [SimpleNamespace(chain=FakeMTPLaneChain(spread=spread)) for _ in range(lanes)]
        self.imports: list[tuple[int, int]] = []
        # Stage 2's batch pass (``batch_traces`` / ``batch_ready`` / ``run_batch``): every live lane's plain step at
        # once; the fake runs each lane's step under its guard (the device pass is bitwise each lane's B=1 pass).
        self.batch_traces = object() if batch else None
        self.batches: list[tuple[int, ...]] = []

    def batch_ready(self, live: list[int]) -> bool:
        assert len(live) >= 2
        for index, item in enumerate(self.items):
            lane = item.chain
            if index in live:
                if lane.mtp.chain is None or lane.half is not None or lane.pending is None:
                    return False
            elif lane.mtp.chain is not None or lane.half is not None:
                return False  # an idle lane rides the batch only when it holds no pass loop
        return True

    def run_batch(self, live: list[int]) -> dict:
        assert self.batch_traces is not None and self.batch_ready(live)
        self.batches.append(tuple(live))
        records = {}
        for index in live:
            lane = self.items[index].chain
            with lane.loop_guard():
                records[index] = lane.mtp_step()
        return records

    def lane(self, index: int):
        return self.items[index]

    def import_from_chain(self, index: int, position: int) -> dict:
        lane = self.items[index].chain
        assert lane.mtp.chain is None and lane.half is None, "import into a lane that holds a pass loop"
        assert self.chain.mtp.chain is None and len(self.chain.inputs) == position
        lane.inputs = list(self.chain.inputs)
        lane.pending, lane.decide = None, None
        self.imports.append((index, position))
        return {"copy_ms": 1.0}

    def release(self, index: int) -> None:
        lane = self.items[index].chain
        lane.mtp.chain, lane.half, lane.pending, lane.decide = None, None, None, None


def make_adapter(lanes: int = 2, *, spread: bool = False, batch: bool = False):
    chain = FakeMTPChain(spread=spread)
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    sequence = vllm_adapter.Qwen38VLLMSequence(session)
    ext = FakeMTPLanes(chain, lanes, spread=spread, batch=batch)
    adapter = mtp_batch.Qwen38MTPBatchForCausalLM(sequence, lane_device=ext)
    return adapter, chain, ext


def alone(ids, max_tokens, *, params=None, spread=False):
    """The request served alone with MTP 4 at B=1 (the one-sequence class on its own chain)."""

    adapter, _ = make_mtp_adapter(spread=spread)
    return PluginLoop(adapter).request(ids, max_tokens, params=params)


# -- the plugin runner with B rows -----------------------------------------------------------------------------------


class BatchLoop:
    """vLLM's runner over the MTP lanes: per request its slot, output, offered drafts and unresolved count."""

    def __init__(self, adapter) -> None:
        self.adapter = adapter
        self.rows = adapter.lanes.lanes
        self.requests: dict[str, dict] = {}
        self.done: dict[str, list[int]] = {}
        self.steps: list[str] = []
        self.cuts: dict[str, int] = {}  # request -> verifies whose commit the runner cuts to one token (a length cap)

    def add(self, name: str, ids: list[int], max_tokens: int, *, params=None, slot: int | None = None) -> None:
        """``params``: a device-routed row's sampling parameters (default greedy) or ``"host"`` (vLLM's host sampler:
        a logprobs request)."""

        params = params or greedy_params()
        used = {request["slot"] for request in self.requests.values()}
        slot = next(s for s in range(self.rows) if s not in used) if slot is None else slot
        host = params == "host"
        out = self.adapter.prefill_forward(
            tokens=torch.tensor([list(ids)], dtype=torch.int64),
            start_pos=[0],
            prompt_lens=[len(ids)],
            empty_slots=[slot],
            sampling_params=None if host else rows_params([params]),
        )[0]
        first = int(out[0, -1].argmax()) if host else int(out.reshape(-1)[0])
        self.requests[name] = dict(
            slot=slot, ids=list(ids), out=[first], drafts=[], count=1, params=params, max=max_tokens
        )
        self._finish_if_done(name)

    def _finish_if_done(self, name: str) -> None:
        request = self.requests[name]
        if len(request["out"]) >= request["max"]:
            self.done[name] = request["out"][: request["max"]]
            self.adapter.release_request(request["slot"])
            del self.requests[name]

    def step(self) -> None:
        rows = self.rows
        by_slot = {request["slot"]: request for request in self.requests.values()}
        assert by_slot, "a step with no live request"
        host = any(request["params"] == "host" for request in by_slot.values())
        verify = not host and any(r["drafts"] or r["count"] > 1 for r in by_slot.values())
        width = K + 1 if verify else 1
        tokens = torch.zeros((rows, width), dtype=torch.int32)
        positions = torch.full((rows, width), -1, dtype=torch.int32)
        valid = torch.zeros(rows, dtype=torch.int32)
        counts = torch.ones(rows, dtype=torch.int32)
        params_rows = []
        for slot in range(rows):
            request = by_slot.get(slot)
            params_rows.append(greedy_params() if request is None or host else request["params"])
            if request is None:
                continue
            position = len(request["ids"]) + len(request["out"]) - 1
            drafts = request["drafts"] if verify else []
            tokens[slot, : 1 + len(drafts)] = torch.tensor([request["out"][-1], *drafts], dtype=torch.int32)
            if verify:
                tokens[slot, 1 + len(drafts) :] = -1
            positions[slot, : 1 + len(drafts)] = torch.tensor([position + i for i in range(1 + len(drafts))])
            valid[slot] = len(drafts)
            counts[slot] = request["count"]
        kwargs = dict(
            tokens=tokens,
            start_pos=positions if verify else positions[:, 0],
            reload_inputs=True,
            sampling_params=None if host else rows_params(params_rows),
        )
        if verify:
            kwargs.update(num_valid_drafts=valid, accepted_counts=counts, spec_mode="argmax_ids")
        elif any(r["count"] > 1 for r in by_slot.values()):
            kwargs.update(accepted_counts=counts)  # an ordinary decode carries an unresolved commit's count
        result = self.adapter.decode_forward(**kwargs)
        committed_rows = torch.full((rows, K + 1), -1, dtype=torch.int32)
        for slot, request in by_slot.items():
            if host:
                new = [int(result[slot, 0].argmax())]  # vLLM's host sampler (greedy here)
                assert float(result[slot, 0, TOKENIZER_SIZE:].max()) == float("-inf")
            elif verify:
                drafts = request["drafts"]
                padded = torch.tensor([drafts + [-1] * (K - len(drafts))], dtype=torch.int32)
                ids, count = plugin_spec.accept_greedy_drafts(
                    result.argmax_ids[slot : slot + 1], padded, torch.tensor([len(drafts)], dtype=torch.int32)
                )
                new = [int(value) for value in ids[0, : int(count[0])]]
                name = next(n for n, r in self.requests.items() if r is request)
                if len(new) > 1 and self.cuts.get(name, 0) > 0:
                    self.cuts[name] -= 1
                    new = new[:1]
            else:
                new = [int(result[slot, 0])]
            request["out"].extend(new)
            request["count"] = len(new)
            committed_rows[slot, : len(new)] = torch.tensor(new, dtype=torch.int32)
        self.steps.append("host" if host else "verify" if verify else "decode")
        positions = torch.full((rows, K + 1), -1, dtype=torch.int32)
        for slot, request in by_slot.items():
            first = len(request["ids"]) + len(request["out"]) - request["count"]
            positions[slot] = torch.tensor([first + i for i in range(K + 1)])
        proposal = self.adapter.propose_draft_tokens(
            K, committed_rows, positions, torch.tensor([by_slot[s]["count"] if s in by_slot else 1 for s in range(rows)])
        )
        for slot, request in by_slot.items():
            offered = int(proposal.num_valid[slot])
            request["drafts"] = [] if host else [int(v) for v in proposal.draft_token_ids[slot, :offered]]
        for name in [name for name, request in self.requests.items() if request["slot"] in by_slot]:
            self._finish_if_done(name)

    def run(self) -> dict[str, list[int]]:
        while self.requests:
            self.step()
        return self.done


# -- tests -----------------------------------------------------------------------------------------------------------


def test_no_device_mtp_lanes_launch_rules() -> None:
    if not mtp_adapter.mtp_lanes_served():
        config = SimpleNamespace(speculative_config=SimpleNamespace(method="mtp"))
        reject = mtp_adapter.Qwen38MTPForCausalLM.spec_plan(config, 2, 4)
        assert isinstance(reject, plugin_spec.SpecReject) and "TP (1, 2)" in reject.reason
        return  # TP4: the MTP lanes are not served (unchanged); the adapter below is TP-independent host logic
    mtp = SimpleNamespace(method="mtp", num_speculative_tokens=4)
    for lanes in (2, 3, 4):
        assert vllm_adapter.serving_class(mtp, lanes) is mtp_batch.Qwen38MTPBatchForCausalLM
    assert vllm_adapter.serving_class(mtp, 1) is mtp_adapter.Qwen38MTPForCausalLM
    assert issubclass(mtp_batch.Qwen38MTPBatchForCausalLM, vllm_adapter.Qwen38ForCausalLM)
    config = SimpleNamespace(speculative_config=SimpleNamespace(method="mtp"))
    plan = mtp_batch.Qwen38MTPBatchForCausalLM.spec_plan(config, 2, 4)
    assert isinstance(plan, plugin_spec.SpecPlan) and plan.effective_k == 4
    assert isinstance(mtp_batch.Qwen38MTPBatchForCausalLM.spec_plan(config, 5, 4), plugin_spec.SpecReject)
    assert mtp_batch.Qwen38MTPBatchForCausalLM.mtp_depth() == 4
    adapter, _, _ = make_adapter(3)
    assert adapter.tt_supported_decode_batch_sizes == [3]


@pytest.mark.parametrize("lanes", [2, 3, 4])
def test_no_device_mtp_lanes_concurrent_greedy_requests_match_alone(lanes) -> None:
    adapter, _, ext = make_adapter(lanes)
    loop = BatchLoop(adapter)
    specs = {f"r{u}": (prompt(40 + 37 * u, seed=u + 3), 30 + 11 * u) for u in range(lanes)}
    for name, (ids, max_tokens) in specs.items():
        loop.add(name, ids, max_tokens)
    done = loop.run()
    for name, (ids, max_tokens) in specs.items():
        assert done[name] == alone(ids, max_tokens) == reference(ids, max_tokens)
    assert "verify" in loop.steps
    assert sorted(index for index, _ in ext.imports) == list(range(lanes))
    for item in ext.items:  # the lanes speculated: passes with accepted drafts
        assert any(accepted > 0 for _, _, accepted in item.chain.passes)
    assert adapter.lanes.active_lanes() == []


def test_no_device_mtp_lanes_staggered_and_finishing_early() -> None:
    adapter, _, ext = make_adapter(2)
    loop = BatchLoop(adapter)
    a, b, c = prompt(50, seed=1), prompt(300, seed=2), prompt(90, seed=4)
    loop.add("a", a, 9)
    for _ in range(2):
        loop.step()
    loop.add("b", b, 60)  # joins mid-flight
    while "a" in loop.requests:
        loop.step()
    assert "a" in loop.done and "b" in loop.requests
    loop.step()
    loop.add("c", c, 25)  # the finished request's slot, while b holds an unresolved commit
    done = loop.run()
    assert done["a"] == reference(a, 9)
    assert done["b"] == reference(b, 60)
    assert done["c"] == reference(c, 25)
    assert len(ext.imports) == 3


def test_no_device_mtp_lanes_sampled_pair_matches_alone() -> None:
    adapter, _, _ = make_adapter(2, spread=True)
    loop = BatchLoop(adapter)
    a, b = prompt(70, seed=11), prompt(120, seed=12)
    pa, pb = sampled_params(seed=7), sampled_params(temperature=1.0, top_k=32, top_p=1.0, seed=123)
    loop.add("a", a, 40, params=pa)
    loop.add("b", b, 48, params=pb)
    done = loop.run()
    assert done["a"] == alone(a, 40, params=sampled_params(seed=7), spread=True)
    assert done["b"] == alone(b, 48, params=sampled_params(temperature=1.0, top_k=32, top_p=1.0, seed=123), spread=True)
    assert "verify" in loop.steps


def test_no_device_mtp_lanes_greedy_next_to_sampled() -> None:
    adapter, _, _ = make_adapter(2, spread=True)
    loop = BatchLoop(adapter)
    a, b = prompt(70, seed=21), prompt(80, seed=22)
    loop.add("a", a, 30)
    loop.add("b", b, 30, params=sampled_params(seed=99))
    done = loop.run()
    assert done["a"] == alone(a, 30, spread=True)
    assert done["b"] == alone(b, 30, params=sampled_params(seed=99), spread=True)


def test_no_device_mtp_lanes_logprobs_neighbour_runs_half_passes_then_speculation_resumes() -> None:
    adapter, _, ext = make_adapter(2)
    loop = BatchLoop(adapter)
    a, h = prompt(60, seed=31), prompt(45, seed=32)
    loop.add("a", a, 50)
    for _ in range(3):
        loop.step()  # a speculates alone
    loop.add("h", h, 12, params="host")  # a logprobs request: every step is host-sampled while it lives
    while "h" in loop.requests:
        loop.step()
    done = loop.run()
    assert done["h"] == reference(h, 12)  # one token per step, as at B=1
    assert done["a"] == reference(a, 50)
    host_steps = [index for index, kind in enumerate(loop.steps) if kind == "host"]
    assert len(host_steps) == 11 and loop.steps[host_steps[-1] + 1 :].count("verify") > 0  # speculation resumed
    lane_a = ext.items[0].chain
    assert len(lane_a.halves) == 11 and lane_a.restarts  # a's half passes, then the restart pass in verify mode
    assert adapter.counters["host_steps"] == 11


def test_no_device_mtp_lanes_host_routed_sampled_prefill_begins_its_request_at_the_first_decode() -> None:
    adapter, _, _ = make_adapter(2, spread=True)
    a = prompt(70, seed=41)
    out = adapter.prefill_forward(
        tokens=torch.tensor([a]), start_pos=[0], prompt_lens=[len(a)], empty_slots=[1], sampling_params=None
    )[0]
    assert tuple(out.shape) == (1, 1, VOCAB_SIZE)
    owner = adapter.lanes.owner_of(1)
    assert owner.request is None and owner.lane == 0
    first = int(out[0, -1].argmax())
    params = rows_params([greedy_params(), sampled_params(seed=5)])
    result = adapter.decode_forward(
        tokens=torch.tensor([[0], [first]]), start_pos=torch.tensor([-1, len(a)]), reload_inputs=True,
        sampling_params=params,
    )  # fmt: skip
    assert owner.request is not None and owner.driver.sampled
    assert 0 <= int(result[1, 0]) < TOKENIZER_SIZE


def test_no_device_mtp_lanes_slot_remap_moves_lanes_with_their_requests() -> None:
    adapter, _, _ = make_adapter(2)
    a, b = prompt(50, seed=51), prompt(60, seed=52)
    loop = BatchLoop(adapter)
    loop.add("a", a, 40)
    loop.add("b", b, 40)
    loop.step()
    lanes_before = {name: adapter.lanes.lane_of(r["slot"]) for name, r in loop.requests.items()}
    # the runner swaps the two slots: slot 0 takes slot 1's state and back
    for request in loop.requests.values():
        request["slot"] = 1 - request["slot"]
    adapter.lanes.apply_remap([1, 0])
    adapter.note_state_slots_moved({0: 1, 1: 0})
    assert {name: adapter.lanes.lane_of(r["slot"]) for name, r in loop.requests.items()} == lanes_before
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="note_state_slots_moved"):
        adapter.note_state_slots_moved({0: 1, 1: 0})  # once per applied remap
    done = loop.run()
    assert done["a"] == reference(a, 40) and done["b"] == reference(b, 40)


def test_no_device_mtp_lanes_short_commit_rolls_the_lane_back() -> None:
    adapter, _, ext = make_adapter(2)
    a, b = prompt(64, seed=61), prompt(64, seed=62)
    loop = BatchLoop(adapter)
    loop.add("a", a, 60)
    loop.add("b", b, 60)
    loop.cuts["a"] = 3
    loop.run()
    assert loop.cuts["a"] == 0
    assert loop.done["a"] == reference(a, 60) and loop.done["b"] == reference(b, 60)
    assert adapter.lanes.lanes == 2 and ext.items[0].chain.leaves


def test_no_device_mtp_lanes_refusals() -> None:
    adapter, _, _ = make_adapter(2)
    a = prompt(30, seed=71)
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="presence"):
        adapter.prefill_forward(
            tokens=torch.tensor([a]), start_pos=[0], prompt_lens=[len(a)], empty_slots=[0],
            sampling_params=rows_params([greedy_params(presence_penalty=[0.5])]),
        )  # fmt: skip
    out = adapter.prefill_forward(
        tokens=torch.tensor([a]), start_pos=[0], prompt_lens=[len(a)], empty_slots=[0],
        sampling_params=rows_params([greedy_params()]),
    )[0]  # fmt: skip
    first = int(out.reshape(-1)[0])
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="defer"):
        adapter.decode_forward(
            tokens=torch.tensor([[first], [0]]), start_pos=torch.tensor([len(a), -1]), reload_inputs=True,
            sampling_params=rows_params([greedy_params(), greedy_params()]), defer_device_sampling=True,
        )  # fmt: skip
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="no lane"):
        adapter.decode_forward(
            tokens=torch.tensor([[first], [5]]), start_pos=torch.tensor([len(a), 40]), reload_inputs=True,
            sampling_params=rows_params([greedy_params(), greedy_params()]),
        )  # fmt: skip
    with pytest.raises(Qwen38ChatChainError, match="position"):
        adapter.decode_forward(
            tokens=torch.tensor([[first], [0]]), start_pos=torch.tensor([len(a) + 3, -1]), reload_inputs=True,
            sampling_params=rows_params([greedy_params(), greedy_params()]),
        )  # fmt: skip


def test_no_device_mtp_lanes_reprefill_of_a_live_slot_supersedes_its_lane() -> None:
    adapter, _, ext = make_adapter(2)
    a, b = prompt(40, seed=81), prompt(55, seed=82)
    loop = BatchLoop(adapter)
    loop.add("a", a, 30)
    loop.step()
    loop.step()
    slot = loop.requests.pop("a")["slot"]  # preempted: vLLM re-prefills another request into the same slot
    loop.add("b", b, 30, slot=slot)
    done = loop.run()
    assert done["b"] == reference(b, 30)
    assert adapter.lanes.active_lanes() == []


def test_no_device_mtp_lanes_warmup_runs_every_pass_kind_and_releases() -> None:
    adapter, chain, ext = make_adapter(2)
    adapter.warmup_model_decode(max_batch_size=2)
    assert adapter.lanes.active_lanes() == []
    for item in ext.items[:2]:
        lane = item.chain
        assert lane.passes and lane.halves and lane.restarts and lane.leaves
    a = prompt(45, seed=91)
    loop = BatchLoop(adapter)
    loop.add("a", a, 20)
    assert loop.run()["a"] == reference(a, 20)


# -- stage 2: the batch pass ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("lanes", [2, 3, 4])
def test_no_device_mtp_lanes_batch_pass_greedy_matches_alone(lanes) -> None:
    adapter, _, ext = make_adapter(lanes, batch=True)
    loop = BatchLoop(adapter)
    specs = {f"r{u}": (prompt(40 + 37 * u, seed=u + 3), 30 + 11 * u) for u in range(lanes)}
    for name, (ids, max_tokens) in specs.items():
        loop.add(name, ids, max_tokens)
    done = loop.run()
    for name, (ids, max_tokens) in specs.items():
        assert done[name] == alone(ids, max_tokens) == reference(ids, max_tokens)
    assert adapter.counters["batch_steps"] == len(ext.batches) > 0
    assert any(len(live) == lanes for live in ext.batches)
    assert adapter.lanes.active_lanes() == []


def test_no_device_mtp_lanes_batch_pass_sampled_and_mixed_pairs_match_alone() -> None:
    adapter, _, ext = make_adapter(2, spread=True, batch=True)
    loop = BatchLoop(adapter)
    a, b = prompt(70, seed=11), prompt(120, seed=12)
    loop.add("a", a, 40, params=sampled_params(seed=7))
    loop.add("b", b, 48, params=sampled_params(temperature=1.0, top_k=32, top_p=1.0, seed=123))
    done = loop.run()
    assert done["a"] == alone(a, 40, params=sampled_params(seed=7), spread=True)
    assert done["b"] == alone(b, 48, params=sampled_params(temperature=1.0, top_k=32, top_p=1.0, seed=123), spread=True)
    assert len(ext.batches) > 0
    adapter, _, ext = make_adapter(2, spread=True, batch=True)
    loop = BatchLoop(adapter)
    loop.add("g", a, 30)
    loop.add("s", b, 30, params=sampled_params(seed=99))
    done = loop.run()
    assert done["g"] == alone(a, 30, spread=True)
    assert done["s"] == alone(b, 30, params=sampled_params(seed=99), spread=True)
    assert len(ext.batches) > 0


def test_no_device_mtp_lanes_batch_pass_falls_back_to_lane_steps() -> None:
    """A lone request, a joining request's bootstrap, a short commit and a logprobs neighbour run lane passes; the
    batch resumes once every live lane is back in a plain step."""

    adapter, _, ext = make_adapter(2, batch=True)
    loop = BatchLoop(adapter)
    a, b, c, h = prompt(50, seed=1), prompt(300, seed=2), prompt(90, seed=4), prompt(45, seed=32)
    loop.add("a", a, 9)
    for _ in range(2):
        loop.step()
    assert ext.batches == []  # alone: the lane's own passes
    loop.add("b", b, 60)
    loop.cuts["b"] = 2
    while "a" in loop.requests:
        loop.step()
    loop.step()
    loop.add("c", c, 25)
    done = loop.run()
    assert done["a"] == reference(a, 9)
    assert done["b"] == reference(b, 60)
    assert done["c"] == reference(c, 25)
    assert len(ext.batches) > 0
    adapter, _, ext = make_adapter(2, batch=True)
    loop = BatchLoop(adapter)
    loop.add("a", a, 40)
    loop.add("h", h, 6, params="host")
    done = loop.run()
    assert done["a"] == reference(a, 40) and done["h"] == reference(h, 6)
    assert ext.items[1].chain.halves  # the logprobs lane ran half passes, never in a batch
