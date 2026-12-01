# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M4 W15: the batched vLLM adapter (``--max-num-seqs`` B > 1, MTP off) on a scripted chain and scripted lanes.

The chain is the one-sequence adapter tests' fake device (prefill and the first token); the lanes are a fake
``Qwen38LaneDevice``: each lane holds the history it consumed, the ring phase its conv data sits at, and computes the
fake model's next token. A replay asserts that every live lane's data phase is the ring the trace binds (the phase
conversion at import), so the ring bookkeeping is checked on every step.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.chat import IM_START_ID, TOKENIZER_SIZE, VOCAB_SIZE
from models.demos.blackhole.qwen38_flash_next.mrope import IMAGE_TOKEN_ID
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import (
    CONTEXT,
    FakeChain,
    greedy_params,
    next_token,
    prompt,
    reference,
    sampled_params,
    vllm_sampled,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import make_adapter as make_one
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_batch as batch
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatChainError, Qwen38ChatSession
from models.demos.blackhole.qwen38_flash_next.ttnn.device_sampler import candidate_row_lanes, device_sampler_reference
from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import Qwen38CandidateRow


def spread_logits(history: list[int]) -> torch.Tensor:
    """FakeChain._spread_tail's bf16 distribution for this history (the single stream's, bit for bit)."""

    generator = torch.Generator().manual_seed((sum(history) * 31 + len(history) * 7) % (1 << 31))
    logits = (torch.randn(VOCAB_SIZE, generator=generator) * 2.0).to(torch.bfloat16)
    logits[TOKENIZER_SIZE:] = -30.0
    return logits.to(torch.float32)


class FakeLaneDevice:
    """B lanes of the fake model. ``histories[u]``: the tokens lane u consumed; ``phase[u]``: the ring slot its next
    token's conv data goes to; ``positions``: the device position row as last written (advanced by each replay)."""

    def __init__(self, chain: FakeChain, lanes: int, *, spread: bool = False) -> None:
        self.chain = chain
        self.lanes = lanes
        self.spread = spread
        self.allocated_context = CONTEXT
        self.histories: list[list[int] | None] = [None] * lanes
        self.phase = [0] * lanes
        self.positions: list[int] | None = None
        self.tokens: list[int] | None = None
        self.row = [0] * lanes
        self.last_logits = [torch.zeros(VOCAB_SIZE) for _ in range(lanes)]
        self.log: list[tuple] = []
        self.replays = 0
        self.candidates_replayed = False
        self.fail_next_replay = False

    def import_from_chain(self, lane: int, chain_phase: int, ring: int) -> dict:
        assert chain_phase == len(self.chain.inputs) % 4
        self.histories[lane] = list(self.chain.inputs)
        self.phase[lane] = ring  # the conv data rotated to the trace's ring
        self.log.append(("import", lane, chain_phase, ring))
        return {"evict_ms": 1.0, "rotate_ms": 0.0, "readmit_ms": 1.0, "wall_ms": 2.0}

    def write_positions(self, positions) -> None:
        self.positions = list(positions)
        self.log.append(("positions", tuple(positions)))

    def write_inputs(self, tokens, contexts):
        self.tokens = list(tokens)
        return [(token, 0 if context is None else context[0]) for token, context in zip(tokens, contexts)]

    def replay(self, ring: int, *, candidates: bool = True) -> None:
        self.candidates_replayed = candidates  # D5: the candidate row's segment ran (read_candidate_rows needs it)
        if self.fail_next_replay:
            self.fail_next_replay = False
            raise RuntimeError("device fault")
        self.replays += 1
        for lane in range(self.lanes):
            history = self.histories[lane]
            live = history is not None and self.positions[lane] == len(history)
            if live:
                assert self.phase[lane] == ring, f"lane {lane} data at phase {self.phase[lane]}, trace ring {ring}"
                history.append(self.tokens[lane])
                if self.spread:
                    self.last_logits[lane] = spread_logits(history)
                    self.row[lane] = int(self.last_logits[lane].argmax())
                else:
                    self.row[lane] = next_token(history)
                    logits = torch.full((VOCAB_SIZE,), -5.0)
                    logits[self.row[lane]] = 10.0
                    logits[TOKENIZER_SIZE + 3] = 50.0
                    self.last_logits[lane] = logits
            else:
                self.row[lane] = 7  # an idle lane computes garbage
            self.phase[lane] = (self.phase[lane] + 1) % 4
        self.positions = [value + 1 for value in self.positions]
        self.log.append(("replay", ring))

    def read_tokens(self) -> list[int]:
        return list(self.row)

    def read_candidate_rows(self) -> torch.Tensor:
        assert self.candidates_replayed, "candidate rows read after a replay that skipped their segment"
        rows = [Qwen38CandidateRow.emulate(logits.to(torch.bfloat16)).to_host_row() for logits in self.last_logits]
        return torch.stack([row.reshape(-1) for row in rows])

    def read_logits(self, ring: int) -> torch.Tensor:
        return torch.stack([logits.clone() for logits in self.last_logits])


def make_adapter(lanes: int = 2, *, spread: bool = False, mrope: bool = True, device_sampler: bool = True):
    chain = FakeChain(spread=spread, device_sampler=device_sampler)
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    sequence = vllm_adapter.Qwen38VLLMSequence(session)
    device = FakeLaneDevice(chain, lanes, spread=spread)
    adapter = batch.Qwen38BatchForCausalLM(sequence, lane_device=device, mrope=mrope)
    return adapter, chain, device


def rows_params(rows: list, lanes: int | None = None):
    """Per-row device sampling params as the plugin passes them (lists of R rows; padding rows greedy)."""

    lanes = lanes or len(rows)
    rows = rows + [greedy_params()] * (lanes - len(rows))
    fields = {}
    for name in vars(rows[0]):
        fields[name] = [getattr(row, name)[0] for row in rows]
    return SimpleNamespace(**fields)


def prefill_rows(adapter, histories, slots, params=None, **kwargs):
    width = max(len(h) for h in histories)
    tokens = torch.zeros((len(histories), width), dtype=torch.int64)
    for row, history in enumerate(histories):
        tokens[row, : len(history)] = torch.tensor(history)
    out = adapter.prefill_forward(
        tokens=tokens,
        start_pos=[0] * len(histories),
        prompt_lens=[len(h) for h in histories],
        empty_slots=list(slots),
        sampling_params=params,
        **kwargs,
    )
    return out


def decode_rows(adapter, tokens, positions, *, params=None, remap=None, **extra):
    """One decode: ``tokens`` / ``positions`` per submitted row (padding: position -1)."""

    return adapter.decode_forward(
        tokens=torch.tensor([[t] for t in tokens], dtype=torch.int64),
        start_pos=torch.tensor(positions),
        slot_remap=None if remap is None else torch.tensor(remap, dtype=torch.int32),
        reload_inputs=True,
        sampling_params=params,
        **extra,
    )


class Requests:
    """vLLM's runner over the batched adapter: slots, positions, the last token per live request."""

    def __init__(self, adapter, *, greedy: bool = True) -> None:
        self.adapter = adapter
        self.lanes = adapter.lanes.lanes
        self.slot_of: dict[str, int] = {}
        self.position: dict[str, int] = {}
        self.tokens: dict[str, list[int]] = {}
        self.params: dict[str, object] = {}
        self.greedy = greedy

    def free_slot(self) -> int:
        return next(slot for slot in range(self.lanes) if slot not in self.slot_of.values())

    def add(self, name: str, ids: list[int], params=None) -> int:
        slot = self.free_slot()
        params = params or greedy_params()
        out, _ = prefill_rows(self.adapter, [ids], [slot], rows_params([params]) if params != "host" else None)
        token = int(out.reshape(-1)[0]) if out.dim() == 2 else int(out[0, -1].argmax())
        self.slot_of[name], self.position[name], self.tokens[name] = slot, len(ids), [token]
        self.params[name] = params
        return token

    def step(self) -> dict[str, int]:
        """One decode of every live request, rows packed in slot order (no remap)."""

        names = sorted(self.slot_of, key=lambda n: self.slot_of[n])
        assert [self.slot_of[n] for n in names] == list(range(len(names))), "packed rows need a remap first"
        tokens = [self.tokens[n][-1] for n in names] + [0] * (self.lanes - len(names))
        positions = [self.position[n] for n in names] + [-1] * (self.lanes - len(names))
        host = any(self.params[n] == "host" for n in names)
        params = None if host else rows_params([self.params[n] for n in names], self.lanes)
        out = decode_rows(self.adapter, tokens, positions, params=params)
        produced = {}
        for row, name in enumerate(names):
            token = int(out[row, 0]) if out.dim() == 2 else int(out[row, 0].argmax())
            self.tokens[name].append(token)
            self.position[name] += 1
            produced[name] = token
        return produced

    def finish(self, name: str) -> None:
        self.adapter.release_request(self.slot_of.pop(name))


# -- launch rules ----------------------------------------------------------------------------------------------------------


def test_no_device_require_batch() -> None:
    batch.require_batch(1, 1, True)  # MTP at one sequence
    for lanes in (1, 2, 3, 4):
        batch.require_batch(lanes, 1, False)
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm_mtp import mtp_lanes_served

    for lanes in (2, 3, 4):  # M4 W20: the MTP lanes (qwen38_vllm_mtp_batch) serve speculative launches above B=1
        if mtp_lanes_served():
            batch.require_batch(lanes, 1, True)
        else:  # TP4: unchanged, refused
            with pytest.raises(vllm_adapter.Qwen38VLLMError, match="speculative decoding"):
                batch.require_batch(lanes, 1, True)
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match=r"\[1, 4\] \(the MTP lanes\)|speculative decoding"):
        batch.require_batch(5, 1, True)
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match=r"\[1, 4\]"):
        batch.require_batch(5, 1, False)
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="data parallelism"):
        batch.require_batch(2, 2, False)


def test_no_device_serving_class_by_batch() -> None:
    assert vllm_adapter.serving_class(None) is vllm_adapter.Qwen38ForCausalLM
    assert vllm_adapter.serving_class(None, 1) is vllm_adapter.Qwen38ForCausalLM
    assert vllm_adapter.serving_class(None, 2) is batch.Qwen38BatchForCausalLM
    assert issubclass(batch.Qwen38BatchForCausalLM, vllm_adapter.Qwen38ForCausalLM)


def test_no_device_batch_request_refusal(monkeypatch) -> None:
    monkeypatch.setenv("QWEN38_DEVICE_PENALTIES", "0")  # D31: the switch-off behaviour (on: test_d28_penalties_no_device)
    assert batch.batch_request_refusal(SimpleNamespace(presence_penalty=0.0, frequency_penalty=0.0)) is None
    why = batch.batch_request_refusal(SimpleNamespace(presence_penalty=0.5, frequency_penalty=0.0))
    assert "presence_penalty=0.5" in why and "--max-num-seqs 1" in why
    why = batch.batch_request_refusal(SimpleNamespace(presence_penalty=0.0, frequency_penalty=-1.0))
    assert "frequency_penalty=-1.0" in why
    assert "image" in batch.batch_request_refusal(None, has_images=True)


def test_no_device_launch_is_batched() -> None:
    def config(seqs, arch="TTQwen4ExpForConditionalGeneration"):
        return SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_seqs=seqs), model_config=SimpleNamespace(architectures=[arch])
        )

    assert batch.launch_is_batched(None) is False
    assert batch.launch_is_batched(config(1)) is False
    assert batch.launch_is_batched(config(2)) is True
    assert batch.launch_is_batched(config(2, "TTGemma4ForCausalLM")) is False


def test_no_device_request_guard_needs_the_plugin() -> None:
    try:
        import vllm_tt_plugin  # noqa: F401
    except Exception:
        assert batch.install_request_guard() is False
    else:  # the vLLM venv: installed once, idempotent
        assert batch.install_request_guard() is True
        assert batch.install_request_guard() is True


@pytest.mark.parametrize("from_phase", range(4))
@pytest.mark.parametrize("to_phase", range(4))
def test_no_device_conv_ring_order_keeps_every_tap(from_phase, to_phase) -> None:
    """Tap i reads slot (phase + 1 + i) % 4: after the move it reads what it read before; the newest slot too."""

    layers = 3
    order = batch.conv_ring_order(layers, from_phase, to_phase)
    assert sorted(order) == list(range(layers * 4))
    old = [f"l{index // 4}s{index % 4}" for index in range(layers * 4)]
    new = [old[source] for source in order]
    for layer in range(layers):
        for k in range(4):
            assert new[layer * 4 + (to_phase + k) % 4] == old[layer * 4 + (from_phase + k) % 4]
    if from_phase == to_phase:
        assert order == list(range(layers * 4))


def test_no_device_conv_ring_order_refuses_bad_phases() -> None:
    with pytest.raises(ValueError, match="to_phase"):
        batch.conv_ring_order(2, 0, 4)
    with pytest.raises(ValueError, match="layers"):
        batch.conv_ring_order(0, 0, 1)


def test_no_device_capabilities_and_decode_buckets() -> None:
    adapter, _, _ = make_adapter(lanes=3)
    assert adapter.tt_supported_decode_batch_sizes == [3]
    assert adapter.decode_input_update_contract == 1
    assert adapter.model_capabilities["supports_async_decode"] is False
    one, _ = make_one()
    assert not hasattr(one, "tt_supported_decode_batch_sizes")  # B=1 unchanged: the plugin pads to max_num_seqs
    assert not hasattr(one, "note_state_slots_moved")


# -- greedy batches --------------------------------------------------------------------------------------------------------


def test_no_device_two_concurrent_greedy_requests_match_their_single_runs() -> None:
    adapter, chain, device = make_adapter()
    runner = Requests(adapter)
    a, b = prompt(40, 1), prompt(23, 2)  # residues 0 and 3: the second import converts the ring phase
    runner.add("a", a)
    runner.add("b", b)
    for _ in range(12):
        runner.step()
    assert runner.tokens["a"] == reference(a, 13)
    assert runner.tokens["b"] == reference(b, 13)
    imports = [entry for entry in device.log if entry[0] == "import"]
    assert imports[0] == ("import", 0, 0, 0)  # no running lane: the ring follows the newcomer
    assert imports[1] == ("import", 1, 3, 0)  # b's phase 3 converted to the ring
    assert device.replays == 12 and chain.guard_depth == 0


@pytest.mark.parametrize("lanes", [2, 3, 4])
def test_no_device_staggered_arrivals_and_departures(lanes) -> None:
    """Requests arrive while others decode (every residue), finish while others continue, and new ones take the freed
    lanes; every request's tokens are its single-stream tokens."""

    adapter, _, device = make_adapter(lanes=lanes)
    runner = Requests(adapter)
    prompts = {f"r{index}": prompt(30 + 5 * index + index % 4, index) for index in range(lanes + 2)}
    budgets = {name: 6 + 3 * index for index, name in enumerate(prompts)}
    pending = list(prompts)
    done: dict[str, list[int]] = {}
    while pending or runner.slot_of:
        if pending and len(runner.slot_of) < lanes:
            name = pending.pop(0)
            runner.add(name, prompts[name])
            # compact the live requests to the front, as the plugin's remap does
            _compact(runner)
            continue
        runner.step()
        for name in list(runner.slot_of):
            if len(runner.tokens[name]) >= budgets[name]:
                done[name] = runner.tokens[name]
                runner.finish(name)
        _compact(runner)
    for name, ids in prompts.items():
        assert len(done[name]) >= budgets[name] and done[name] == reference(ids, len(done[name])), name
    assert adapter.lanes.active_lanes() == []


def _compact(runner: Requests) -> None:
    """The plugin's decode gather: live requests to rows 0..n-1, the remap carried by the next decode. Here it is
    applied with one decode-free bookkeeping call (the adapter applies it at the next decode, see the remap tests);
    this helper only renames slots when they are already packed."""

    names = sorted(runner.slot_of, key=lambda n: runner.slot_of[n])
    want = [runner.slot_of[n] for n in names]
    if want == list(range(len(names))):
        return
    remap = want + [s for s in range(runner.lanes) if s not in want]
    # carried by the next decode: stash it on the runner
    runner.pending_remap = remap
    for row, name in enumerate(names):
        runner.slot_of[name] = row
    _decode_with_remap(runner)


def _decode_with_remap(runner: Requests) -> None:
    remap = runner.pending_remap
    runner.pending_remap = None
    names = sorted(runner.slot_of, key=lambda n: runner.slot_of[n])
    tokens = [runner.tokens[n][-1] for n in names] + [0] * (runner.lanes - len(names))
    positions = [runner.position[n] for n in names] + [-1] * (runner.lanes - len(names))
    out = decode_rows(runner.adapter, tokens, positions, params=rows_params([greedy_params()] * len(names), runner.lanes), remap=remap)
    moves = {remap[i]: i for i in range(runner.lanes) if remap[i] != i}
    runner.adapter.note_state_slots_moved(moves)  # after the accepted decode, as the plugin tells it
    for row, name in enumerate(names):
        runner.tokens[name].append(int(out[row, 0]))
        runner.position[name] += 1


def test_no_device_slot_remap_is_applied_once_and_checked_by_the_note() -> None:
    adapter, _, _ = make_adapter()
    runner = Requests(adapter)
    a, b = prompt(40, 1), prompt(21, 2)
    runner.add("a", a)  # slot 0
    runner.add("b", b)  # slot 1
    runner.step()
    runner.finish("a")  # slot 0 free; b still in slot 1
    lane_b = adapter.lanes.lane_of(1)
    # the gather moves b to row 0: remap [1, 0]
    out = decode_rows(adapter, [runner.tokens["b"][-1], 0], [runner.position["b"], -1], params=rows_params([greedy_params()], 2), remap=[1, 0])
    assert adapter.lanes.lane_of(0) == lane_b and adapter.lanes.lane_of(1) is None
    runner.tokens["b"].append(int(out[0, 0]))
    runner.position["b"] += 1
    # a different permutation in the note is a double / missing application: refused loudly
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="not the permutation"):
        adapter.note_state_slots_moved({0: 1})
    adapter.lanes.last_moves = {1: 0, 0: 1}
    adapter.note_state_slots_moved({1: 0, 0: 1})  # the committed gather: nothing moves again
    assert adapter.lanes.lane_of(0) == lane_b
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="not the permutation"):
        adapter.note_state_slots_moved({1: 0, 0: 1})  # told twice
    runner.slot_of["b"] = 0
    runner.step()
    assert runner.tokens["b"] == reference(b, len(runner.tokens["b"]))
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="permutation"):
        decode_rows(adapter, [runner.tokens["b"][-1], 0], [runner.position["b"], -1], remap=[0, 0])


def test_no_device_a_remap_swapping_two_live_requests() -> None:
    adapter, _, _ = make_adapter()
    runner = Requests(adapter)
    a, b = prompt(40, 1), prompt(22, 2)
    runner.add("a", a)
    runner.add("b", b)
    runner.step()
    # rows swapped: row 0 reads slot 1 (b), row 1 reads slot 0 (a)
    out = decode_rows(
        adapter,
        [runner.tokens["b"][-1], runner.tokens["a"][-1]],
        [runner.position["b"], runner.position["a"]],
        params=rows_params([greedy_params()] * 2),
        remap=[1, 0],
    )
    runner.tokens["b"].append(int(out[0, 0]))
    runner.tokens["a"].append(int(out[1, 0]))
    adapter.note_state_slots_moved({1: 0, 0: 1})
    assert runner.tokens["a"] == reference(a, 3) and runner.tokens["b"] == reference(b, 3)


def test_no_device_padding_rows_are_ignored_and_a_lone_request_decodes_in_its_lane() -> None:
    adapter, _, device = make_adapter(lanes=4)
    runner = Requests(adapter)
    ids = prompt(37, 5)
    runner.add("a", ids)
    for _ in range(5):
        runner.step()
    assert runner.tokens["a"] == reference(ids, 6)
    assert device.positions is not None


def test_no_device_host_sampling_returns_every_rows_logits_and_writes_vllms_tokens() -> None:
    adapter, _, _ = make_adapter()
    a, b = prompt(40, 1), prompt(30, 2)
    logits, deltas = prefill_rows(adapter, [a, b], [0, 1])  # one prefill step, two rows, host sampling
    assert tuple(logits.shape) == (2, 1, VOCAB_SIZE) and torch.equal(deltas, torch.zeros(2, dtype=torch.long))
    assert int(logits[0, 0].argmax()) == next_token(a) and int(logits[1, 0].argmax()) == next_token(b)
    chosen = [4242, 777]  # vLLM's sampler chose other tokens than the argmax
    out = decode_rows(adapter, chosen, [len(a), len(b)])
    assert tuple(out.shape) == (2, 1, VOCAB_SIZE) and out.dtype == torch.float32
    assert torch.isneginf(out[:, 0, TOKENIZER_SIZE:]).all()
    assert int(out[0, 0].argmax()) == next_token(a + [4242])
    assert int(out[1, 0].argmax()) == next_token(b + [777])


def test_no_device_prefill_without_mrope_returns_the_bare_output() -> None:
    adapter, _, _ = make_adapter(mrope=False)
    out = prefill_rows(adapter, [prompt(20)], [1], rows_params([greedy_params()]))
    assert tuple(out.shape) == (1, 1) and int(out[0, 0]) == next_token(prompt(20))
    assert adapter.lanes.lane_of(1) == 0


# -- sampled rows -----------------------------------------------------------------------------------------------------------


def test_no_device_seeded_sampled_rows_are_their_single_stream_tokens() -> None:
    """Two seeded sampled requests (and a greedy one) together: each equals the one-sequence adapter's run of it."""

    steps = 10
    a, b, c = prompt(41, 1), prompt(26, 2), prompt(33, 3)
    pa, pb = sampled_params(seed=11), sampled_params(temperature=0.9, top_k=5, top_p=0.8, seed=12)
    expected = {}
    for name, ids, params in (("a", a, pa), ("b", b, pb), ("c", c, greedy_params())):
        one, _ = make_one(spread=True)
        expected[name] = vllm_sampled(one, ids, steps, params)
    adapter, _, _ = make_adapter(lanes=3, spread=True)
    runner = Requests(adapter)
    runner.add("a", a, pa)
    runner.step()
    runner.add("b", b, pb)  # arrives while a decodes
    _compact(runner)
    runner.add("c", c, greedy_params())
    _compact(runner)
    while any(len(runner.tokens[n]) < steps for n in runner.tokens):
        runner.step()
    for name in ("a", "b", "c"):
        assert runner.tokens[name][:steps] == expected[name], name


def test_no_device_a_row_host_routed_at_prefill_begins_its_draws_on_the_device() -> None:
    adapter, _, _ = make_adapter(spread=True)
    ids = prompt(30, 4)
    out, _ = prefill_rows(adapter, [ids], [0], None)  # host step (a batch mate needed the host)
    owner = adapter.lanes.owners[adapter.lanes.lane_of(0)]
    assert owner.request is None
    token = int(out[0, 0].argmax())
    out = decode_rows(adapter, [token, 0], [len(ids), -1], params=rows_params([sampled_params(seed=3)], 2))
    assert owner.request is not None and owner.policy is not None and out.dtype == torch.int32


# -- refusals and failures --------------------------------------------------------------------------------------------------


def test_no_device_penalties_and_images_are_refused_before_the_device(monkeypatch) -> None:
    monkeypatch.setenv("QWEN38_DEVICE_PENALTIES", "0")  # D31: the switch-off behaviour (on: test_d28_penalties_no_device)
    adapter, chain, device = make_adapter()
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="presence_penalty"):
        prefill_rows(adapter, [prompt(20)], [0], rows_params([sampled_params(presence_penalty=[0.5])]))
    image = prompt(20) + [IMAGE_TOKEN_ID] * 4 + prompt(3)
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="image"):
        prefill_rows(adapter, [image], [0], rows_params([greedy_params()]))
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="image"):
        adapter.prefill_forward(
            tokens=torch.tensor([prompt(20)]), prompt_lens=[20], empty_slots=[0], pixel_values=torch.zeros(1)
        )
    assert chain.log == [] and device.log == []


def test_no_device_a_policy_the_device_sampler_refuses_is_refused() -> None:
    adapter, chain, _ = make_adapter(spread=True)
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="--max-num-seqs 1"):
        prefill_rows(adapter, [prompt(20)], [0], rows_params([sampled_params(temperature=5.0)]))
    assert chain.log == []


def test_no_device_prefill_and_decode_shape_rules() -> None:
    adapter, _, _ = make_adapter()
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="rows <= 2"):
        prefill_rows(adapter, [prompt(5)] * 3, [0, 1, 2])
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="distinct"):
        prefill_rows(adapter, [prompt(5), prompt(6)], [1, 1])
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="no lane"):
        decode_rows(adapter, [5, 0], [10, -1])
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="no live row"):
        decode_rows(adapter, [0, 0], [-1, -1])
    with pytest.raises(TypeError, match="reset_batch"):
        decode_rows(adapter, [0, 0], [-1, -1], reset_batch=True)
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="reload_inputs"):
        adapter.decode_forward(tokens=torch.zeros(2, 1, dtype=torch.long), start_pos=[1, -1], reload_inputs=False)


def test_no_device_a_running_request_left_out_of_a_decode_is_refused() -> None:
    adapter, _, _ = make_adapter()
    runner = Requests(adapter)
    runner.add("a", prompt(40, 1))
    runner.add("b", prompt(22, 2))
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="does not name"):
        decode_rows(adapter, [runner.tokens["a"][-1], 0], [runner.position["a"], -1], params=rows_params([greedy_params()], 2))


def test_no_device_a_position_mismatch_or_a_device_fault_fails_the_lanes() -> None:
    adapter, _, device = make_adapter()
    runner = Requests(adapter)
    ids = prompt(40, 1)
    runner.add("a", ids)
    with pytest.raises(Qwen38ChatChainError, match="runner position"):
        decode_rows(adapter, [runner.tokens["a"][-1], 0], [len(ids) + 1, -1], params=rows_params([greedy_params()], 2))
    adapter2, _, device2 = make_adapter()
    runner2 = Requests(adapter2)
    runner2.add("a", ids)
    device2.fail_next_replay = True
    with pytest.raises(RuntimeError, match="device fault"):
        runner2.step()
    with pytest.raises(Qwen38ChatChainError, match="not usable"):
        runner2.step()


def test_no_device_a_continuation_chunk_supersedes_the_slots_lane() -> None:
    """A second prefill for a slot that decodes (a continuation chunk / a re-prefill): the lane is re-imported from the
    chain, which meets the longer history from its own state (the reuse rule)."""

    adapter, chain, device = make_adapter()
    ids = prompt(64, 3)
    out, _ = adapter.prefill_forward(
        tokens=torch.tensor([ids]), start_pos=[0], prompt_lens=[40], empty_slots=[0], sampling_params=rows_params([greedy_params()])
    )
    out, _ = adapter.prefill_forward(
        tokens=torch.tensor([ids]), start_pos=[40], prompt_lens=[64], empty_slots=[0], sampling_params=rows_params([greedy_params()])
    )
    assert int(out[0, 0]) == next_token(ids)
    assert adapter.sequence.last_prefill.reuse == "extends" and adapter.sequence.last_prefill.prefix_reused == 40
    assert adapter.lanes.active_lanes() == [adapter.lanes.lane_of(0)]
    out = decode_rows(adapter, [int(out[0, 0]), 0], [64, -1], params=rows_params([greedy_params()], 2))
    assert int(out[0, 0]) == reference(ids, 2)[1]


def test_no_device_an_idle_lane_is_parked_before_it_runs_off_its_slab() -> None:
    adapter, _, device = make_adapter()
    lanes = adapter.lanes
    lanes.positions[1] = CONTEXT - batch.IDLE_POSITION_MARGIN  # an idle lane near its slab's end
    runner = Requests(adapter)
    runner.add("a", prompt(40, 1))
    runner.step()
    assert device.log[-2][0] == "positions" and device.log[-2][1][1] == 0


def test_no_device_warmup_runs_both_paths_and_leaves_every_lane_free() -> None:
    adapter, chain, device = make_adapter()
    adapter.warmup_model_decode(max_batch_size=2)
    imports = [entry for entry in device.log if entry[0] == "import"]
    assert len(imports) == 2 and imports[1][2] != imports[1][3]  # the second import converts the phase
    assert adapter.lanes.active_lanes() == [] and adapter.lanes.slot_lane == [None, None]
    assert chain.inputs == [] and adapter.warmed
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="max_batch_size"):
        adapter.warmup_model_decode(max_batch_size=3)


def test_no_device_release_request_logs_the_request_timing(caplog) -> None:
    import logging

    adapter, _, _ = make_adapter()
    runner = Requests(adapter)
    runner.add("a", prompt(40, 1))
    runner.step()
    with caplog.at_level(logging.INFO, logger="vllm.qwen38_flash_next"):
        runner.finish("a")
    assert any("request timing (slot 0)" in record.getMessage() for record in caplog.records)
    adapter.release_request(1)  # a slot with no lane: nothing


def test_vllm_chain_lanes_compile_the_logits_gather_in_the_warm(monkeypatch):
    """The chain forbids program-cache misses after its captures: the host steps' B-row logits gather must compile in
    the lanes' eager warm, once, and never in a later epilogue (the captures, the steps)."""

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chain_lanes

    outputs = [SimpleNamespace(logits=f"logits{k}") for k in range(6)]
    calls = []

    def warm(self, chain):
        for output in outputs[:4]:
            self._epilogue(output)

    monkeypatch.setattr(qwen38_chain_lanes.Qwen38ChainLanes, "warm", warm)
    monkeypatch.setattr(qwen38_chain_lanes.Qwen38ChainLanes, "_epilogue", lambda self, output: ("row", output.logits))
    lanes = batch.vllm_chain_lanes(2)
    # no parked images (M4 W14b): the flat lanes' import keeps its one host slot, the paged lanes have no pager
    assert isinstance(lanes, qwen38_chain_lanes.Qwen38ChainLanes) and lanes.lanes == 2 and lanes.host_slots == 0
    chain = SimpleNamespace(sampling=SimpleNamespace(read_full_logits_rows=calls.append))
    lanes.warm(chain)
    assert calls == ["logits0"]
    assert lanes._epilogue(outputs[4]) == ("row", "logits4") and calls == ["logits0"]
    lanes.warm(SimpleNamespace(sampling=None))  # greedy-only chain: nothing to gather
    assert calls == ["logits0"]
    assert batch.Qwen38BatchForCausalLM.lanes_extension(3).lanes == 3


def test_no_device_text_prompts_with_empty_multimodal_kwargs_are_served() -> None:
    """The plugin passes ``pixel_values`` / ``image_grid_thw`` on text prompts too (None, or per-row Nones): only a
    present image is refused (the first TP2 serve refused every text prompt)."""

    assert not batch.image_input_present(None) and not batch.image_input_present([None, None])
    assert not batch.image_input_present(torch.zeros(0)) and not batch.image_input_present(([], (None,)))
    assert batch.image_input_present([None, torch.zeros(1)]) and batch.image_input_present(torch.zeros(1, 3))
    adapter, chain, device = make_adapter()
    out = prefill_rows(
        adapter, [prompt(20), prompt(23)], [0, 1], rows_params([greedy_params(), greedy_params()]),
        pixel_values=None, image_grid_thw=[None, None])  # fmt: skip
    assert out is not None and len(chain.log) > 0
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="image"):
        prefill_rows(make_adapter()[0], [prompt(20)], [0], rows_params([greedy_params()]), pixel_values=[torch.zeros(1)])
