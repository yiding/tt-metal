# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M4 D3: a lone request on a ``--max-num-seqs`` B > 1 server decodes on the chain's 1-row trace, without a device.

The paged lanes' fake (``test_lanes_pool_no_device``) with the lone-request path on: the chain is the one-sequence
adapter tests' fake device (its HEAD / TAIL steps consume tokens), the lanes the fake lane device (a replay checks each
live lane's ring phase and table row).  A request moves between its lane and the chain as others arrive and finish;
every request's tokens (greedy, seeded sampled, host logits) must equal its single-stream run and the lanes-only run.
"""

from __future__ import annotations

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.chat import TOKENIZER_SIZE, VOCAB_SIZE
from models.demos.blackhole.qwen38_flash_next.tests.test_lanes_pool_no_device import PagedRequests, make_paged
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_batch_no_device import (
    decode_rows,
    prefill_rows,
    rows_params,
)
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import (
    greedy_params,
    make_adapter as make_one,
    prompt,
    reference,
    sampled_params,
    vllm_sampled,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_batch as batch


class FakePools:
    """The chain's paged pools as the lone path sees them: the table the chain's steps read."""

    def __init__(self) -> None:
        self.block_ids: tuple = ()
        self.writes = 0

    def write(self, block_ids, *, force: bool = False) -> bool:
        ids = tuple(int(b) for b in block_ids)
        if ids == self.block_ids and not force:
            return False
        self.block_ids, self.writes = ids, self.writes + 1
        return True


def make_lone(lanes: int = 2, *, spread: bool = False):
    pools = FakePools()

    class Adapter(batch.Qwen38BatchForCausalLM):
        paged_chain = property(lambda self: pools)

    adapter, chain, device, prefills = make_paged(lanes, lone_chain=True, spread=spread, adapter_class=Adapter)
    runner = PagedRequests(adapter, device)
    original = chain.execute_head

    def execute_head(residue):
        # every decode step on the chain reads the on-chain request's own blocks (a prefill's forced steps have none)
        owner = adapter.lanes.on_chain()
        if owner is not None:
            name = next(n for n, slot in runner.slot_of.items() if slot == owner.slot)
            assert pools.block_ids == tuple(runner.blocks[name]), (pools.block_ids, runner.blocks[name])
            chain.decode_steps += 1
        original(residue)

    chain.execute_head = execute_head
    chain.decode_steps = 0
    return adapter, chain, device, runner, pools


def kinds(device, kind):
    return [entry for entry in device.log if entry[0] == kind]


def test_no_device_lone_chain_switch_from_env() -> None:
    assert batch.lone_chain_from_env({}) is True
    assert batch.lone_chain_from_env({batch.LONE_CHAIN_ENV: "0"}) is False
    assert batch.lone_chain_from_env({batch.LONE_CHAIN_ENV: "1"}) is True
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match=batch.LONE_CHAIN_ENV):
        batch.lone_chain_from_env({batch.LONE_CHAIN_ENV: "yes"})


def test_no_device_a_lone_request_decodes_on_the_chain_without_a_lane_replay() -> None:
    adapter, chain, device, runner, pools = make_lone()
    ids = prompt(120, 1)  # crosses a page as it decodes: the chain's table grows
    runner.add("a", ids)
    owner = adapter.lanes.owners[adapter.lanes.lane_of(0)]
    assert owner.on_chain and kinds(device, "import") == []  # nothing moved at the admission
    for _ in range(12):
        runner.step()
    assert runner.tokens["a"] == reference(ids, 13)
    assert device.replays == 0 and kinds(device, "export") == [] and chain.guard_depth == 0
    assert chain.decode_steps == 12
    assert len(runner.blocks["a"]) == 2 and pools.block_ids == tuple(runner.blocks["a"])
    assert adapter.sequence.position == len(ids) + 12 and owner.position == len(ids) + 12
    runner.finish("a")
    assert adapter.lanes.active_lanes() == [] and not adapter.sequence.active


def test_no_device_a_second_arrival_moves_the_lone_request_to_its_lane_and_back() -> None:
    """lone a (chain) -> b arrives (a to its lane, both in the lanes) -> b finishes (a back on the chain) -> c arrives
    at another residue -> a finishes (c alone, onto the chain).  Every request equals its single-stream run."""

    adapter, chain, device, runner, _ = make_lone()
    a, b, c = prompt(41, 1), prompt(22, 2), prompt(35, 3)
    runner.add("a", a)
    for _ in range(3):
        runner.step()
    assert device.replays == 0
    runner.add("b", b)  # a leaves the chain before b's prefill
    imports = kinds(device, "import")
    assert imports[0] == ("import", 0, (41 + 3) % 4, (41 + 3) % 4)  # a: no running lane, the ring follows it
    assert imports[1] == ("import", 1, 22 % 4, (41 + 3) % 4)  # b converted to the ring
    for _ in range(5):
        runner.step()
    assert device.replays == 5
    runner.finish("b")
    runner.step()  # a alone again: exported onto the chain, no replay
    exports = kinds(device, "export")
    assert len(exports) == 1 and exports[0][1] == 0 and exports[0][3] == 41 + 3 + 5
    assert device.replays == 5
    for _ in range(3):
        runner.step()
    runner.add("c", c)
    _pack(runner)
    for _ in range(4):
        runner.step()
    runner.finish("a")
    _pack(runner)
    for _ in range(3):
        runner.step()
    assert runner.tokens["a"] == reference(a, len(runner.tokens["a"]))
    assert runner.tokens["b"] == reference(b, len(runner.tokens["b"]))
    assert runner.tokens["c"] == reference(c, len(runner.tokens["c"]))
    assert len(kinds(device, "export")) == 2  # c left alone in lane 1: onto the chain
    assert adapter.lanes.on_chain() is not None and adapter.lanes.on_chain().slot == runner.slot_of["c"]


def _pack(runner) -> None:
    """The plugin's compaction: live requests in slots 0..n-1 (a remap carried by the next decode, applied here)."""

    names = sorted(runner.slot_of, key=lambda n: runner.slot_of[n])
    remap = [runner.slot_of[n] for n in names]
    if remap == list(range(len(names))):
        return
    remap += [s for s in range(runner.lanes) if s not in remap]
    moves = runner.adapter.lanes.apply_remap(remap)
    runner.adapter.lanes.check_moves(moves)
    for new, name in enumerate(names):
        runner.slot_of[name] = new


@pytest.mark.parametrize("lone_chain", [True, False])
def test_no_device_seeded_sampled_requests_across_the_moves_equal_their_single_streams(lone_chain) -> None:
    steps = {"a": 24, "b": 10}  # b arrives after a's 4th step and finishes first: a goes chain -> lane -> chain
    a, b = prompt(41, 1), prompt(26, 2)
    pa, pb = sampled_params(seed=11), sampled_params(temperature=0.9, top_k=5, top_p=0.8, seed=12)
    expected = {}
    for name, ids, params in (("a", a, pa), ("b", b, pb)):
        one, _ = make_one(spread=True)
        expected[name] = vllm_sampled(one, ids, steps[name], params)
    if lone_chain:
        adapter, chain, device, runner, _ = make_lone(spread=True)
    else:
        adapter, chain, device, _ = make_paged(spread=True)
        runner = PagedRequests(adapter, device)
    runner.add("a", a, pa)
    for _ in range(4):
        runner.step()
    runner.add("b", b, pb)
    while len(runner.tokens["b"]) < steps["b"]:
        runner.step()
    runner.finish("b")
    while len(runner.tokens["a"]) < steps["a"]:
        runner.step()
    assert runner.tokens["a"][: steps["a"]] == expected["a"]
    assert runner.tokens["b"][: steps["b"]] == expected["b"]
    if lone_chain:
        assert len(kinds(device, "export")) == 1 and adapter.lanes.on_chain() is not None


def test_no_device_host_logits_on_the_chain_equal_the_lanes() -> None:
    """vllm-host rows (sampling_params None): the chain's full logits, padding rows at -inf, as the lanes give them."""

    results = {}
    for lone_chain in (True, False):
        if lone_chain:
            adapter, _, device, runner, _ = make_lone(spread=True)
        else:
            adapter, _, device, _ = make_paged(spread=True)
            runner = PagedRequests(adapter, device)
        ids = prompt(37, 4)
        runner.blocks["a"] = []
        runner.grow("a", len(ids) + 1)
        out = prefill_rows(adapter, [ids], [0], None, page_table=runner.table(["a"]))
        token, position, rows = int(out[0, 0, :TOKENIZER_SIZE].argmax()), len(ids), []
        runner.slot_of["a"], runner.position["a"], runner.tokens["a"] = 0, position, [token]
        for _ in range(4):
            runner.grow("a", position + 1)
            out = decode_rows(adapter, [token, 0], [position, -1], page_table=runner.table(["a"]))
            assert tuple(out.shape) == (2, 1, VOCAB_SIZE) and torch.all(out[0, 0, TOKENIZER_SIZE:] == float("-inf"))
            rows.append(out[0, 0].clone())
            token, position = int(out[0, 0].argmax()), position + 1
        results[lone_chain] = torch.stack(rows)
        assert (device.replays == 0) == lone_chain
    assert torch.equal(results[True], results[False])


def test_no_device_a_lone_request_in_slot_one_reads_its_own_row() -> None:
    adapter, chain, device, runner, pools = make_lone()
    a, b = prompt(30, 1), prompt(45, 2)
    runner.add("a", a)
    runner.add("b", b)
    runner.step()
    runner.finish("a")  # b alone in slot 1, no compaction
    width = adapter.lanes.device.paging.max_blocks
    table = torch.zeros((2, width), dtype=torch.int32)
    table[1, : len(runner.blocks["b"])] = torch.tensor(runner.blocks["b"], dtype=torch.int32)
    out = decode_rows(
        adapter,
        [0, runner.tokens["b"][-1]],
        [-1, runner.position["b"]],
        params=rows_params([greedy_params(), greedy_params()], 2),
        page_table=table,
    )
    assert int(out[1, 0]) == reference(b, 3)[2] and int(out[0, 0]) == 0
    assert pools.block_ids == tuple(runner.blocks["b"]) and adapter.lanes.on_chain().slot == 1


def test_no_device_a_prompt_under_way_keeps_the_lone_request_in_its_lane() -> None:
    adapter, chain, device, runner, _ = make_lone()
    a, b = prompt(30, 1), prompt(45, 2)
    runner.add("a", a)
    runner.add("b", b)
    runner.finish("b")
    adapter.sequence.partial = object()  # an interleaved prompt's chunks hold the chain (W18)
    replays = device.replays
    runner.step()
    assert device.replays == replays + 1 and adapter.lanes.on_chain() is None
    adapter.sequence.partial = None
    runner.step()
    assert device.replays == replays + 1 and adapter.lanes.on_chain() is not None
    assert runner.tokens["a"] == reference(a, 3)


def test_no_device_a_finished_chain_request_leaves_its_prefix_for_a_continuation() -> None:
    """The chain's state is the lone request's after its steps (as on a B=1 server): its continuation extends it."""

    adapter, chain, device, runner, _ = make_lone()
    a = prompt(40, 1)
    runner.add("a", a)
    for _ in range(5):
        runner.step()
    consumed = a + runner.tokens["a"][:5]
    runner.finish("a")
    follow = consumed + prompt(9, 5)
    runner.add("a2", follow)
    assert adapter.sequence.last_prefill.reuse == "extends" and adapter.sequence.last_prefill.prefix_reused == 45
    for _ in range(3):
        runner.step()
    assert runner.tokens["a2"] == reference(follow, 4)


def test_no_device_an_exported_request_is_the_chains_prefix_and_others_are_not() -> None:
    """After b's export the chain's host mirror is b's (its ids, no snapshot of a's prompt): a prompt extending a's
    prompt is not reused from the chain, one extending b's is."""

    adapter, chain, device, runner, _ = make_lone()
    a, b = prompt(40, 1), prompt(33, 2)
    runner.add("a", a)
    runner.add("b", b)
    runner.step()
    runner.finish("a")
    _pack(runner)
    runner.step()  # b exported onto the chain
    assert adapter.sequence.session.committed == b + runner.tokens["b"][:2] and adapter.sequence.session.snapshot is None
    runner.finish("b")
    runner.add("a2", a + prompt(6, 7))
    assert adapter.sequence.last_prefill.reuse == "reset"
    runner.finish("a2")


def test_no_device_a_re_prefill_of_the_chain_request_supersedes_it() -> None:
    adapter, chain, device, runner, _ = make_lone()
    ids = prompt(64, 3)
    runner.blocks["a"] = []
    runner.grow("a", 65)
    out = prefill_rows(adapter, [ids[:40]], [0], rows_params([greedy_params()]), page_table=runner.table(["a"]))
    assert adapter.lanes.on_chain() is not None
    out = adapter.prefill_forward(
        tokens=torch.tensor([ids]),
        start_pos=[40],
        prompt_lens=[64],
        empty_slots=[0],
        sampling_params=rows_params([greedy_params()]),
        page_table=runner.table(["a"]),
    )
    assert kinds(device, "import") == []  # released where it was, not moved first
    assert adapter.lanes.on_chain() is not None and adapter.lanes.on_chain().position == 64
    runner.slot_of["a"], runner.position["a"], runner.tokens["a"] = 0, 64, [int(out[0, 0])]
    runner.params["a"] = greedy_params()
    runner.step()
    assert runner.tokens["a"] == reference(ids, 2)


def test_no_device_a_chain_fault_fails_the_lanes() -> None:
    adapter, chain, device, runner, _ = make_lone()
    runner.add("a", prompt(40, 1))
    chain.fail_next_head = True
    with pytest.raises(RuntimeError, match="device fault"):
        runner.step()
    assert adapter.lanes.failed
