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
        self.reforms = 0  # SO1: greedy loops that went on in the sampled form
        self.logits_heads: list[int] = []  # W35: positions of the split heads on offered drafts (logits verifies)
        self.decided: list[tuple[int, int]] = []  # (accepted, chosen) of every host-decided tail

    def mtp_restart(self, tokens):
        assert self.mtp.chain is not None and self.guard_depth == 1 and self.half is None
        assert list(tokens[1:]) == [mtp_batch.BOOTSTRAP_DRAFT_TOKEN] * K
        assert tokens[0] == self.mtp.chain.next_tokens[0]
        self.inputs.extend(self.pending)
        self.restarts.append(len(self.inputs))
        return self._pass(list(tokens))

    def mtp_reform(self, *, decide, spec_planner=None):
        """SO1: the loop goes on in the sampled form (``Qwen38MTPLaneChain.mtp_reform``): only its decision changes."""

        assert self.mtp.chain is not None and self.half is None and self.pending is not None and self.decide is None
        self.decide = decide
        self.reforms += 1

    def half_begin(self, token, position, ple_context, *, decide, sampled, drafts=None, spec_planner=None):
        """The split head on ``[token, drafts]`` (None: the placeholder drafts): every row's logits (W35)."""

        assert self.half is None
        if self.mtp.chain is None:  # the lane opens its pass loop (verify mode)
            assert drafts is None, "a logits verify of drafts the lane never assembled"
            self.decide = decide
            self.opened_planner = spec_planner
            self.mtp.chain = SimpleNamespace(next_tokens=None)
        elif self.pending is not None:  # the commit trace commits the whole last pass
            self.inputs.extend(self.pending)
            self.pending = None
        assert len(self.inputs) == position, (len(self.inputs), position)
        if drafts is not None:
            assert tuple(drafts) == tuple(self.mtp.chain.next_tokens[1:]) and token == self.mtp.chain.next_tokens[0]
            self.logits_heads.append(position)
        else:
            self.halves.append(position)
        fed = (int(token), *((0,) * K if drafts is None else (int(value) for value in drafts)))
        rows = []
        for index in range(K + 1):
            history = self.inputs + list(fed[: index + 1])
            rows.append(spread_logits(history) if self.spread else one_hot_logits(history))
        rows = torch.stack(rows)
        argmaxes = [int(row[:TOKENIZER_SIZE].argmax()) for row in rows]
        accepted = 0
        while accepted < K and fed[accepted + 1] == argmaxes[accepted]:
            accepted += 1
        head = SimpleNamespace(accepted=accepted, next_token=argmaxes[accepted], argmaxes=tuple(argmaxes))
        self.half = SimpleNamespace(
            position=position, token=int(token), logits=rows[0].clone(), tokens=fed, drafts=fed[1:], rows=rows,
            head=head, batch=False,
        )  # fmt: skip
        return self.half

    def half_complete(self, chosen, accepted=0):
        half, self.half = self.half, None
        assert half is not None and len(self.inputs) == half.position and 0 <= accepted <= K
        self.pending = [half.token, *half.drafts[:accepted]]
        after = self.inputs + self.pending
        hits = draft_hits(len(after))
        drafts, context = [], after + [chosen]
        for index in range(K):
            true = next_token(context)
            drafts.append(true if index < hits else true + 1)
            context.append(drafts[-1])
        self.mtp.chain = SimpleNamespace(next_tokens=(int(chosen), *drafts))
        self.passes.append((half.position, half.tokens, accepted))
        self.decided.append((accepted, int(chosen)))
        emitted = (*half.drafts[:accepted], int(chosen))
        return SimpleNamespace(accepted=accepted, argmaxes=emitted + (0,) * (K + 28 - len(emitted)), tokens=half.tokens)


class FakeMTPLanes:
    """``Qwen38ChainMTPLanes``'s runtime surface: ``lanes``, ``lane(i).chain``, ``import_from_chain``, ``release``."""

    def __init__(self, chain: FakeMTPChain, lanes: int, *, spread: bool, batch: bool = False) -> None:
        self.chain = chain
        self.lanes = lanes
        self.items = [SimpleNamespace(chain=FakeMTPLaneChain(spread=spread)) for _ in range(lanes)]
        self.imports: list[tuple[int, int]] = []
        self.shifts: list[int] = [0] * lanes  # D22: each lane position's rotary shift (the import's, 0 at release)
        # Stage 2's batch pass (``batch_traces`` / ``batch_ready`` / ``run_batch``): every live lane's plain step at
        # once; the fake runs each lane's step under its guard (the device pass is bitwise each lane's B=1 pass).
        self.batch_traces = object() if batch else None
        self.batches: list[tuple[int, ...]] = []
        self.batch_heads: list[tuple[int, ...]] = []  # W35: batch heads of logits verifies
        self.pending_batch = None
        self.head_rows: dict = {}
        self.gatherless_heads = 0  # D14
        self.under_tails = 0
        # LP1: ``families_layout`` True lays a batch head of fewer than every lane out as a Design A subset family's
        # does (its live lanes' rows only, in lane order); False: every lane's rows (the all-lane batch, riders zero)
        self.families_layout = False
        self.members: tuple[int, ...] = tuple(range(lanes))
        self.members_seen: list[tuple[int, ...]] = []
        self.last_full = None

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

    def batch_head_ready(self, live: list[int]) -> bool:
        return self.pending_batch is None and self.batch_ready(live)

    def run_batch_head(self, live: list[int], *, gather: bool = True) -> dict:
        """W35: each live lane's split head on its assembled drafts, held as a batch half pass (D14 ``gather`` False:
        the rows are handed to ``complete_batch``'s ``under_tail`` instead)."""

        assert self.batch_head_ready(live)
        halves = {}
        for index in live:
            lane = self.items[index].chain
            position = len(lane.inputs) + len(lane.pending)
            tokens = lane.mtp.chain.next_tokens
            halves[index] = lane.half_begin(tokens[0], position, None, decide=None, sampled=False, drafts=tokens[1:])
            halves[index].batch = True
        self.pending_batch = list(live)
        self.batch_heads.append(tuple(live))
        self.head_rows = {index: half.rows for index, half in halves.items()}
        if not gather:
            self.gatherless_heads += 1
        return halves

    def head_members(self) -> tuple[int, ...]:
        """LP1: the lanes of the last ``under_tail`` rows, in row order (``Qwen38ChainMTPLanes.head_members``)."""

        return self.members

    def complete_batch(self, decisions: dict, *, under_tail=None) -> dict:
        live, self.pending_batch = self.pending_batch, None
        assert live is not None and set(decisions) <= set(live)
        if under_tail is not None:  # D14: the head's rows of every lane (a rider's: zeros), under the tail
            subset = self.families_layout and len(live) < self.lanes
            self.members = tuple(sorted(live)) if subset else tuple(range(self.lanes))
            self.members_seen.append(self.members)
            full = torch.zeros((len(self.members) * (K + 1), VOCAB_SIZE), dtype=torch.float32)
            for index, rows in self.head_rows.items():
                u = self.members.index(index)
                full[u * (K + 1) : (u + 1) * (K + 1)] = rows
            self.last_full = full
            under_tail(full)
            self.under_tails += 1
        records = {}
        for index in live:
            lane = self.items[index].chain
            if index not in decisions:  # released meanwhile: a rider
                lane.half = None
                continue
            assert lane.half is not None and lane.half.batch
            lane.half.batch = False
            accepted, chosen = decisions[index]
            records[index] = lane.half_complete(chosen, accepted)
        return records

    def lane(self, index: int):
        return self.items[index]

    def import_from_chain(self, index: int, position: int, *, rope_shift: int = 0) -> dict:
        lane = self.items[index].chain
        assert lane.mtp.chain is None and lane.half is None, "import into a lane that holds a pass loop"
        assert self.chain.mtp.chain is None and len(self.chain.inputs) == position
        lane.inputs = list(self.chain.inputs)
        lane.pending, lane.decide = None, None
        self.imports.append((index, position))
        self.shifts[index] = int(rope_shift)
        return {"copy_ms": 1.0}

    def release(self, index: int) -> None:
        lane = self.items[index].chain
        lane.mtp.chain, lane.half, lane.pending, lane.decide = None, None, None, None
        self.shifts[index] = 0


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

    def __init__(self, adapter, *, logits: bool = True, argmax_logprobs: int | None = None) -> None:
        """``logits``: the plugin on a plan with the ``logits`` accept mode (W35: the MTP lanes' plan). Every request
        is speculable; a step with drafts and a host-sampled row is a ``logits`` verify on vLLM's accept walk (greedy
        here), a step without drafts and with one an ordinary host-sampled decode. False: an ``argmax_ids``-only plan
        (W20): a host-sampled row is never drafted and makes every step it shares an ordinary host-sampled decode."""

        self.adapter = adapter
        self.logits = logits
        # D14: the plugin with spec_argmax_logprobs: a verify whose host rows are greedy logprobs rows is an argmax_ids
        # verify sent ``spec_logprobs`` = this; the logprobs of every committed token are kept in ``logprob_rows``
        # (also in logits mode, from vLLM's arithmetic on the logits) for comparison.
        self.argmax_logprobs = argmax_logprobs
        self.logprob_rows: dict[str, list] = {}
        self.skip_proposals = 0  # W35: steps whose proposal the runner does not ask for (the tails then run late)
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
        verify = (self.logits or not host) and any(r["drafts"] or r["count"] > 1 for r in by_slot.values())
        logits_verify = verify and host and self.argmax_logprobs is None
        logprob_verify = verify and host and self.argmax_logprobs is not None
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
            kwargs.update(
                num_valid_drafts=valid, accepted_counts=counts, spec_mode="logits" if logits_verify else "argmax_ids"
            )
            if logprob_verify:
                kwargs.update(spec_logprobs=self.argmax_logprobs)
        elif any(r["count"] > 1 for r in by_slot.values()):
            kwargs.update(accepted_counts=counts)  # an ordinary decode carries an unresolved commit's count
        result = self.adapter.decode_forward(**kwargs)
        committed_rows = torch.full((rows, K + 1), -1, dtype=torch.int32)
        for slot, request in by_slot.items():
            if logits_verify:
                # vLLM's accept walk on the logits (greedy here): drafts while each equals its column's argmax
                assert result.spec_mode == "logits" and tuple(result.logits.shape) == (rows, K + 1, VOCAB_SIZE)
                assert float(result.logits[slot, :, TOKENIZER_SIZE:].max()) == float("-inf")
                drafts = request["drafts"]
                argmaxes = [int(column.argmax()) for column in result.logits[slot, : len(drafts) + 1]]
                accepted = 0
                while accepted < len(drafts) and drafts[accepted] == argmaxes[accepted]:
                    accepted += 1
                new = [*drafts[:accepted], argmaxes[accepted]]
                name = next(n for n, r in self.requests.items() if r is request)
                if len(new) > 1 and self.cuts.get(name, 0) > 0:
                    self.cuts[name] -= 1
                    new = new[:1]
                ids, values, ranks, _ = mtp_batch._column_logprobs(result.logits[slot, : len(new)], 2)
                self.logprob_rows.setdefault(name, []).extend(
                    (i.tolist(), v.tolist(), int(r)) for i, v, r in zip(ids, values, ranks)
                )
            elif host and not logprob_verify:
                new = [int(result[slot, 0].argmax())]  # vLLM's host sampler (greedy here)
                ids, values, ranks, _ = mtp_batch._column_logprobs(result[slot, :1], 2)
                name = next(n for n, r in self.requests.items() if r is request)
                self.logprob_rows.setdefault(name, []).append((ids[0].tolist(), values[0].tolist(), int(ranks[0])))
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
                if logprob_verify:
                    column = result.logprobs
                    assert column.logprob_token_ids[slot, : len(new), 0].tolist() == new
                    self.logprob_rows.setdefault(name, []).extend(
                        (column.logprob_token_ids[slot, j].tolist(), column.logprobs[slot, j].tolist(),
                         int(column.selected_token_ranks[slot, j]))
                        for j in range(len(new))
                    )  # fmt: skip
            else:
                new = [int(result[slot, 0])]
            request["out"].extend(new)
            request["count"] = len(new)
            committed_rows[slot, : len(new)] = torch.tensor(new, dtype=torch.int32)
        self.steps.append(
            "logits"
            if logits_verify
            else "logprobs" if logprob_verify else "host" if host else "verify" if verify else "decode"
        )
        if self.skip_proposals > 0:
            self.skip_proposals -= 1
            for slot, request in by_slot.items():
                request["drafts"] = []
            for name in [name for name, request in self.requests.items() if request["slot"] in by_slot]:
                self._finish_if_done(name)
            return
        positions = torch.full((rows, K + 1), -1, dtype=torch.int32)
        for slot, request in by_slot.items():
            first = len(request["ids"]) + len(request["out"]) - request["count"]
            positions[slot] = torch.tensor([first + i for i in range(K + 1)])
        proposal = self.adapter.propose_draft_tokens(
            K, committed_rows, positions, torch.tensor([by_slot[s]["count"] if s in by_slot else 1 for s in range(rows)])
        )
        for slot, request in by_slot.items():
            offered = int(proposal.num_valid[slot])
            if host and not self.logits:
                request["drafts"] = []
            else:
                request["drafts"] = [int(v) for v in proposal.draft_token_ids[slot, :offered]]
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
    """The host-sampled ordinary step (no row drafted) on an argmax_ids-only runner (W20's plugin): still served."""

    adapter, _, ext = make_adapter(2)
    loop = BatchLoop(adapter, logits=False)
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


def test_no_device_mtp_lanes_refusals(monkeypatch) -> None:
    monkeypatch.setenv("QWEN38_DEVICE_PENALTIES", "0")  # D31: the switch-off behaviour (on: test_d28_penalties_no_device)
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
    loop = BatchLoop(adapter, logits=False)
    loop.add("a", a, 40)
    loop.add("h", h, 6, params="host")
    done = loop.run()
    assert done["a"] == reference(a, 40) and done["h"] == reference(h, 6)
    assert ext.items[1].chain.halves  # the logprobs lane ran half passes, never in a batch


# -- W35: logits verifies (logprobs and host-sampled requests speculate on vLLM's accept walk) ----------------------


def test_no_device_mtp_lanes_plan_serves_logits_and_the_one_sequence_plan_does_not() -> None:
    if not mtp_adapter.mtp_lanes_served():
        return
    config = SimpleNamespace(speculative_config=SimpleNamespace(method="mtp"))
    plan = mtp_batch.Qwen38MTPBatchForCausalLM.spec_plan(config, 2, 4)
    assert tuple(plan.accept_modes) == ("argmax_ids", "logits") and plan.supports_narrow_decode
    assert tuple(mtp_adapter.Qwen38MTPForCausalLM.spec_plan(config, 1, 4).accept_modes) == ("argmax_ids",)
    # the plugin reads the plan off the registered class
    assert tuple(vllm_adapter.Qwen38ForCausalLM.spec_plan(config, 2, 4).accept_modes) == ("argmax_ids", "logits")
    assert tuple(vllm_adapter.Qwen38ForCausalLM.spec_plan(config, 1, 4).accept_modes) == ("argmax_ids",)


def test_no_device_mtp_lanes_logprobs_request_alone_speculates_on_logits_verifies() -> None:
    adapter, _, ext = make_adapter(2)
    loop = BatchLoop(adapter)
    h = prompt(45, seed=32)
    loop.add("h", h, 40, params="host")
    done = loop.run()
    assert done["h"] == reference(h, 40)
    assert loop.steps[0] == "host" and loop.steps.count("logits") > 0  # the first step, then logits verifies
    lane = ext.items[0].chain
    assert lane.logits_heads and any(accepted > 0 for accepted, _ in lane.decided)  # drafts accepted
    assert len(loop.steps) < 40  # fewer steps than tokens: speculation
    assert adapter.counters["logits_steps"] == loop.steps.count("logits")


@pytest.mark.parametrize("batch", [False, True])
def test_no_device_mtp_lanes_logprobs_next_to_greedy_both_speculate(batch) -> None:
    adapter, _, ext = make_adapter(2, batch=batch)
    loop = BatchLoop(adapter)
    a, h = prompt(60, seed=31), prompt(45, seed=32)
    loop.add("a", a, 50)
    for _ in range(3):
        loop.step()  # a speculates alone (argmax_ids)
    loop.add("h", h, 30, params="host")
    done = loop.run()
    assert done["a"] == reference(a, 50) and done["h"] == reference(h, 30)
    assert "logits" in loop.steps and "verify" in loop.steps
    for item in ext.items:
        assert any(accepted > 0 for accepted, _ in item.chain.decided)  # both lanes speculated on logits verifies
    if batch:
        assert ext.batch_heads and adapter.counters["logits_batch_steps"] == len(ext.batch_heads)
    else:
        assert not ext.batch_heads and adapter.counters["logits_batch_steps"] == 0
    assert adapter.lanes.active_lanes() == []


@pytest.mark.parametrize("batch", [False, True])
def test_no_device_mtp_lanes_logits_verify_tails_run_at_the_next_step_without_a_proposal(batch) -> None:
    adapter, _, ext = make_adapter(2, batch=batch)
    loop = BatchLoop(adapter)
    a, h = prompt(60, seed=41), prompt(45, seed=42)
    loop.add("a", a, 40)
    loop.add("h", h, 30, params="host")
    while "logits" not in loop.steps:
        loop.step()
    loop.skip_proposals = 1  # the next logits verify's tails wait for the step after it
    while loop.skip_proposals:
        loop.step()
    done = loop.run()
    assert done["a"] == reference(a, 40) and done["h"] == reference(h, 30)


def test_no_device_mtp_lanes_logits_verify_short_commit_and_sampled_neighbour() -> None:
    """A runner cut of a logits verify's commit (one token kept) and a device-sampled neighbour on the same steps:
    the lanes stay consistent, the logprobs request's tokens are the greedy reference."""

    adapter, _, ext = make_adapter(2, spread=True)
    loop = BatchLoop(adapter)
    a, h = prompt(70, seed=51), prompt(80, seed=52)
    loop.add("s", a, 30, params=sampled_params(seed=99))
    loop.add("h", h, 30, params="host")
    loop.cuts["h"] = 2
    done = loop.run()
    history, out = list(h), []
    for _ in range(30):  # the spread chain's greedy stream
        out.append(int(spread_logits(history)[:TOKENIZER_SIZE].argmax()))
        history.append(out[-1])
    assert done["h"] == out
    assert loop.cuts["h"] == 0 and len(done["s"]) == 30
    assert all(0 <= token < TOKENIZER_SIZE for token in done["s"])


def test_no_device_mtp_lanes_speculative_batch_guard_serves_grammars_and_refuses_token_filters() -> None:
    """SO1: grammars are served (vLLM cuts the drafts to the grammar's prefix and masks every verify column of a
    ``logits`` verify); the token filters nobody validated on the lanes stay refused, alone and next to a grammar."""

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_batch as batch_adapter

    plain = SimpleNamespace(
        structured_outputs=None, bad_words=None, allowed_token_ids=None, min_tokens=0, presence_penalty=0.0
    )
    assert batch_adapter.speculative_batch_request_refusal(plain) is None
    grammar = SimpleNamespace(**{**vars(plain), "structured_outputs": object()})
    assert batch_adapter.speculative_batch_request_refusal(grammar) is None
    config = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=2),
        speculative_config=object(),
        model_config=SimpleNamespace(architectures=[batch_adapter.ARCHITECTURE], hf_config=None),
    )
    assert batch_adapter.frontend_request_refusal(config, {}, grammar) is None
    for field, value in (("bad_words", ["x"]), ("allowed_token_ids", [1]), ("min_tokens", 4)):
        for base in (plain, grammar):
            params = SimpleNamespace(**{**vars(base), field: value})
            why = batch_adapter.speculative_batch_request_refusal(params)
            assert why is not None and field in why and "structured_outputs" not in why
            assert batch_adapter.frontend_request_refusal(config, {}, params) == why
    assert batch_adapter.launch_speculates(SimpleNamespace(speculative_config=object()))
    assert not batch_adapter.launch_speculates(SimpleNamespace(speculative_config=None))


# -- SO1: structured outputs (vLLM offers a lane the grammar-valid prefix of its drafts, 0..K of them, mid-generation) --


class GrammarLoop(BatchLoop):
    """``BatchLoop`` with structured requests: a request added with ``cuts`` is host-decided, and before each step
    vLLM's scheduler cuts its offered drafts to the next scripted length ``n`` (``update_draft_token_ids``); the
    grammar's mask of column ``n`` forbids the first cut draft (``ban`` True). The accept walk reads the masked rows.
    After every step each lane is checked against the request's own history: the rows the device holds, the next
    position and the offered drafts must be those of a lane that never saw the cut drafts."""

    def __init__(self, adapter, ext, *, ban: bool = True) -> None:
        super().__init__(adapter)
        self.ext = ext
        self.ban = ban
        self.scripts: dict[str, list[int]] = {}
        self.bans: dict[str, dict[int, int]] = {}  # request -> {output index: the token forbidden there}
        self.offers: dict[str, list[int]] = {}  # request -> the draft counts its verifies carried

    def add_structured(self, name, ids, max_tokens, cuts, **kwargs) -> None:
        self.scripts[name], self.bans[name], self.offers[name] = list(cuts), {}, []
        self.add(name, ids, max_tokens, params="host", **kwargs)

    def step(self) -> None:
        for name, request in self.requests.items():
            if name not in self.scripts:
                continue
            if request["drafts"] and self.scripts[name]:
                n = self.scripts[name].pop(0)
                if n < len(request["drafts"]) and self.ban:
                    self.bans[name][len(request["out"]) + n] = request["drafts"][n]
                request["drafts"] = request["drafts"][:n]
            self.offers[name].append(len(request["drafts"]))
        live = dict(self.requests)
        real = self.adapter.decode_forward

        def masked(**kwargs):
            result = real(**kwargs)
            for name, request in live.items():
                for index, token in self.bans.get(name, {}).items():
                    column = index - len(request["out"])
                    if 0 <= column <= len(request["drafts"]):
                        rows = result.logits[request["slot"]] if hasattr(result, "logits") else result[request["slot"]]
                        rows[column, token] = float("-inf")
            return result

        self.adapter.decode_forward = masked
        try:
            super().step()
        finally:
            del self.adapter.decode_forward
        for request in self.requests.values():
            self._check_lane(request)

    def _check_lane(self, request) -> None:
        owner = self.adapter.lanes.owner_of(request["slot"])
        lane, history = self.ext.items[owner.lane].chain, request["ids"] + request["out"]
        assert owner.driver.half is None and lane.half is None
        assert lane.inputs + (lane.pending or []) == history[:-1]
        assert owner.driver.position == len(history) - 1
        if request["drafts"]:
            hits, context, drafts = draft_hits(len(history) - 1), list(history), []
            for index in range(K):
                true = next_token(context)
                drafts.append(true if index < hits else true + 1)
                context.append(drafts[-1])
            assert request["drafts"] == drafts

    def reference(self, name, ids, max_tokens) -> list[int]:
        """One token at a time from the spread model under the same mask, no draft anywhere."""

        history, out = list(ids), []
        while len(out) < max_tokens:
            logits = spread_logits(history)[:TOKENIZER_SIZE].clone()
            if len(out) in self.bans.get(name, {}):
                logits[self.bans[name][len(out)]] = float("-inf")
            out.append(int(logits.argmax()))
            history.append(out[-1])
        return out


CUT_SCRIPTS = {
    "drop": [0] * 6,
    "each": [0, 1, 2, 3, 4, 3, 2, 1, 0, 0, 4, 0],
    "ones": [1] * 8,
    "threes": [3, 3, 2, 3, 0, 3],
}


def script_names(value) -> str:
    return "-".join(value)


@pytest.mark.parametrize("ban", [True, False])
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("script", sorted(CUT_SCRIPTS))
def test_no_device_mtp_lanes_grammar_cut_drafts_next_to_a_plain_request(script, batch, ban) -> None:
    adapter, _, ext = make_adapter(2, spread=True, batch=batch)
    loop = GrammarLoop(adapter, ext, ban=ban)
    a, g = prompt(60, seed=31), prompt(45, seed=32)
    loop.add("a", a, 70)
    for _ in range(2):
        loop.step()
    loop.add_structured("g", g, 40, CUT_SCRIPTS[script])
    done = loop.run()
    assert done["a"] == loop.reference("a", a, 70)
    assert done["g"] == loop.reference("g", g, 40)
    assert set(CUT_SCRIPTS[script]) <= set(loop.offers["g"])  # every cut length reached a step
    assert not ban or loop.bans["g"]
    assert adapter.lanes.active_lanes() == [] and not adapter.lanes.failed


@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("scripts", [("drop",) * 2, ("each", "ones"), sorted(CUT_SCRIPTS)], ids=script_names)
def test_no_device_mtp_lanes_grammar_cut_drafts_on_every_lane(scripts, batch) -> None:
    lanes = len(scripts)
    adapter, _, ext = make_adapter(lanes, spread=True, batch=batch)
    loop = GrammarLoop(adapter, ext)
    specs = {}
    for u, script in enumerate(scripts):
        specs[f"g{u}"] = (prompt(40 + 13 * u, seed=60 + u), 36 + 5 * u)
        loop.add_structured(f"g{u}", *specs[f"g{u}"], CUT_SCRIPTS[script])
    done = loop.run()
    for name, (ids, max_tokens) in specs.items():
        assert done[name] == loop.reference(name, ids, max_tokens)
    if set(scripts) == {"drop"}:  # vLLM dropped every row's drafts: ordinary decodes after the first one
        assert loop.steps[:6].count("host") > 1
    if batch:
        assert ext.batch_heads  # and the lanes return to batch heads after it


@pytest.mark.parametrize("batch", [False, True])
def test_no_device_mtp_lanes_grammar_cut_next_to_a_sampled_request_and_back(batch) -> None:
    """A device-sampled neighbour (its walk is vLLM's while the structured request lives) returns to its own pass
    loop when the structured request ends."""

    adapter, _, ext = make_adapter(2, spread=True, batch=batch)
    loop = GrammarLoop(adapter, ext)
    a, g = prompt(70, seed=51), prompt(80, seed=52)
    loop.add("s", a, 80, params=sampled_params(seed=99))
    loop.add_structured("g", g, 20, CUT_SCRIPTS["each"])
    done = loop.run()
    assert done["g"] == loop.reference("g", g, 20)
    assert len(done["s"]) == 80 and loop.steps[-1] == "verify"


@pytest.mark.parametrize("batch", [False, True])
def test_no_device_mtp_lanes_sampled_request_prefilled_with_a_structured_one_returns_to_the_device(batch) -> None:
    """A sampled request whose prefill shared a step with a structured one (vLLM's host sampler for the whole step)
    opens its lane's pass loop host-decided; once the structured request ends, its drafted step is the device's."""

    adapter, _, ext = make_adapter(2, spread=True, batch=batch)
    loop = GrammarLoop(adapter, ext)
    a, g = prompt(70, seed=51), prompt(80, seed=52)
    loop.add_structured("g", g, 20, CUT_SCRIPTS["each"])
    loop.add("s", a, 80, params="host")
    loop.requests["s"]["params"] = sampled_params(seed=99)  # the prefill step was host-sampled, the request is not
    done = loop.run()
    assert done["g"] == loop.reference("g", g, 20)
    assert len(done["s"]) == 80 and loop.steps[-1] == "verify"
    assert ext.items[1].chain.reforms == 1 and ext.items[1].chain.decisions  # then decided by its own request


def test_no_device_mtp_lanes_a_loop_opened_next_to_a_structured_request_keeps_the_device_planner() -> None:
    """A device-sampled request admitted next to a structured one opens its pass loop on a host-decided step; the
    passes after the structured request ends are the device's to decide, as after its own bootstrap."""

    adapter, _, ext = make_adapter(2, spread=True)
    loop = GrammarLoop(adapter, ext)
    loop.add_structured("g", prompt(80, seed=52), 20, CUT_SCRIPTS["each"])
    ext.items[1].chain.mtp_spec_device_accept = True
    loop.add("s", prompt(70, seed=51), 40, params=sampled_params(seed=99))
    loop.step()
    planner = ext.items[1].chain.opened_planner
    assert planner is not None and planner.request is adapter.lanes.owner_of(1).request
    assert ext.items[0].chain.opened_planner is None


# -- D14: logprobs answered with the ids ------------------------------------------------------------------------------


def _logprob_runs(specs, *, batch, lanes=2, spread=True, cuts=None):
    """The same requests on a logits-verify loop and on an argmax-logprobs loop: (done, logprob rows, steps, adapter,
    ext) of each."""

    out = []
    for mode in (None, 2):
        adapter, _, ext = make_adapter(lanes, spread=spread, batch=batch)
        loop = BatchLoop(adapter, argmax_logprobs=mode)
        for name, (ids, max_tokens, params) in specs.items():
            loop.add(name, ids, max_tokens, params=params)
        loop.cuts.update(cuts or {})
        done = loop.run()
        out.append((done, loop.logprob_rows, loop.steps, adapter, ext))
    return out


@pytest.mark.parametrize("batch", [False, True])
def test_no_device_mtp_lanes_argmax_logprobs_match_the_logits_walk(batch) -> None:
    specs = {
        "h": (prompt(45, seed=32), 40, "host"),
        "g": (prompt(60, seed=31), 50, "host"),
    }
    (done_l, rows_l, steps_l, _, _), (done_a, rows_a, steps_a, adapter, ext) = _logprob_runs(specs, batch=batch)
    assert done_a == done_l
    assert rows_a == rows_l and rows_a["h"] and rows_a["g"]
    assert "logits" not in steps_a and steps_a.count("logprobs") == steps_l.count("logits") > 0
    assert adapter.counters["logprob_steps"] == steps_a.count("logprobs")
    assert adapter.counters["logprob_argmax_mismatch"] == 0
    assert any(any(accepted > 0 for accepted, _ in item.chain.decided) for item in ext.items)
    if batch:
        assert adapter.counters["logprob_batch_steps"] > 0 and ext.under_tails == ext.gatherless_heads > 0
    else:
        assert adapter.counters["logprob_batch_steps"] == 0 and ext.under_tails == 0
    assert adapter.lanes.active_lanes() == []


def test_no_device_mtp_lanes_argmax_logprobs_alone_and_cut() -> None:
    """A runner cut of an id verify's commit: the lane rolls back at the next step (a host-sampled step, where the
    logits walk's tail had run with the cut verdict); the tokens and every logprob row stay the logits walk's."""

    specs = {"h": (prompt(80, seed=52), 30, "host")}
    (done_l, rows_l, _, _, _), (done_a, rows_a, steps_a, adapter, _) = _logprob_runs(specs, batch=True, cuts={"h": 2})
    assert done_a == done_l and rows_a == rows_l and "logprobs" in steps_a


def test_no_device_mtp_lanes_argmax_logprobs_capability() -> None:
    adapter, _, _ = make_adapter(2)
    assert adapter.model_capabilities.get("spec_argmax_logprobs") is True
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="spec_logprobs"):  # ids verifies only
        adapter.decode_forward(
            tokens=torch.zeros((2, K + 1), dtype=torch.int32),
            start_pos=torch.zeros((2, K + 1), dtype=torch.int32),
            num_valid_drafts=torch.zeros(2, dtype=torch.int32),
            spec_mode="logits",
            spec_logprobs=1,
        )
