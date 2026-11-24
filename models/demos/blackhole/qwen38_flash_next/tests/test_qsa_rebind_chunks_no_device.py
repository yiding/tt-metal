# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M4 W30: a B=2 continuation longer than one interleave chunk reuses the resident prefix.

vLLM schedules the continuation's whole prompt in chunks (it does not know the adapter reuses the prefix), so the first
chunk's block list is shorter than the reused prefix's pages. The move waits (``Qwen38PartialPrefill.deferred``) for
the first chunk whose list covers every page; the intermediate chunks compute nothing meanwhile (they end below the
reused prefix), and the chain's table keeps the old ids. A lane handed one of the old blocks before the move clears
the reuse: the prompt then prefills from position 0. On the batched adapter's scripted chain with a paged lane device
and a host model of the pool (each block's content: the page it holds)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from models.demos.blackhole.qwen38_flash_next.tests.test_lanes_pool_no_device import PAGE, FakePagedLaneDevice
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_batch_no_device import rows_params
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_interleave_no_device import FakeRunner
from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import (
    FakeChain,
    greedy_params,
    next_token,
    reference,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_batch as batch
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa_paged as qp


class FakePool:
    """The chain's paged pools on the host: the table, and per block the page it holds (copied by the passes)."""

    def __init__(self, num_pages: int) -> None:
        self.paging = SimpleNamespace(page_size=PAGE, num_pages=num_pages)
        self.page_table = SimpleNamespace(block_ids=())
        self.memory: dict[int, object] = {}
        self.moves: list[list[list[tuple[int, int]]]] = []
        self.writes: list[tuple[int, ...]] = []

    def write(self, block_ids, force=False):
        ids = tuple(int(b) for b in block_ids)
        changed = ids != self.page_table.block_ids
        self.page_table.block_ids = ids
        self.writes.append(ids)
        return changed

    def copy_passes(self, passes):
        self.moves.append([list(pairs) for pairs in passes])
        for pairs in passes:
            before = dict(self.memory)
            for src, dst in pairs:
                self.memory[dst] = None if src == qp.ZERO_FILL else before.get(src)


class Runner:
    """vLLM over the batched adapter: per request its blocks (from one free list, freed blocks back at its front in
    reverse, as vLLM's free queue hands them out), chunked prefills with the whole sequence, lane decodes."""

    def __init__(self, num_pages: int = 64) -> None:
        self.chain = FakeChain()
        self.chain.prefill_runner = FakeRunner()
        self.pool = FakePool(num_pages)
        self.chain.built_target = SimpleNamespace(model=SimpleNamespace(paged_chain=self.pool))
        session = Qwen38ChatSession(self.chain, None, prefill_mode="chunked")
        self.sequence = vllm_adapter.Qwen38VLLMSequence(session)
        self.device = FakePagedLaneDevice(self.chain, 2, expected=self.lane_ids)
        self.adapter = batch.Qwen38BatchForCausalLM(self.sequence, lane_device=self.device, mrope=False)
        self.free = list(range(1, num_pages))
        self.blocks: dict[str, list[int]] = {}
        self.slot: dict[str, int] = {}
        self.history: dict[str, list[int]] = {}

    def lane_ids(self, lane: int) -> list[int]:
        owner = self.adapter.lanes.owners[lane]
        return self.blocks[next(n for n, s in self.slot.items() if s == owner.slot)]

    def grow(self, name: str, rows: int) -> None:
        blocks = self.blocks.setdefault(name, [])
        while len(blocks) * PAGE < rows:
            blocks.append(self.free.pop(0))

    def table(self, names) -> torch.Tensor:
        table = torch.zeros((2, self.device.paging.max_blocks), dtype=torch.int32)
        for row, name in enumerate(names):
            table[row, : len(self.blocks[name])] = torch.tensor(self.blocks[name], dtype=torch.int32)
        return table

    def chunk(self, name: str, whole: list[int], start: int, end: int, slot: int):
        """One prefill step of one row: chunk ``[start, end)`` of ``whole``; the request's token at its last chunk."""

        self.slot[name] = slot
        self.grow(name, end)
        tokens = torch.zeros((1, len(whole)), dtype=torch.int64)
        tokens[0] = torch.tensor(whole)
        out = self.adapter.prefill_forward(
            tokens=tokens,
            start_pos=[start],
            prompt_lens=[end],
            empty_slots=[slot],
            sampling_params=rows_params([greedy_params()]),
            sequence_lens=np.array([len(whole)], dtype=np.int64),
            page_table=self.table([name]),
        )
        if end < len(whole):
            return None
        token = int(out.reshape(-1)[0])
        self.history[name] = list(whole) + [token]
        if self.pool.page_table.block_ids == tuple(self.blocks[name]):
            # the pages the prefill wrote (a whole prompt or its computed suffix): content = (prompt, page)
            for page in range(-(-len(whole) // PAGE)):
                if self.pool.memory.get(self.blocks[name][page]) is None or page * PAGE >= self.reused(name):
                    self.pool.memory[self.blocks[name][page]] = (tuple(whole[: (page + 1) * PAGE]), page)
        return token

    def reused(self, name: str) -> int:
        record = self.sequence.last_prefill
        return record.prefix_reused if record is not None else 0

    def step(self, name: str) -> int:
        """One decode of ``name`` alone in its lane (row 0)."""

        history = self.history[name]
        self.grow(name, len(history))
        table = self.table([name])
        out = self.adapter.decode_forward(
            tokens=torch.tensor([[history[-1]], [0]], dtype=torch.int64),
            start_pos=torch.tensor([len(history) - 1, -1]),
            slot_remap=None,
            reload_inputs=True,
            sampling_params=rows_params([greedy_params()], 2),
            page_table=table,
        )
        token = int(out[0, 0])
        history.append(token)
        return token

    def finish(self, name: str) -> None:
        self.adapter.release_request(self.slot.pop(name))
        self.free[:0] = self.blocks.pop(name)[::-1]  # vLLM's free queue: the freed blocks first, last block first


def _prompt(count, salt=0):
    return [1000 + (i * 7919 + salt * 31) % 50000 for i in range(count)]


def _conversation(runner: Runner):
    """a1 (1000 tokens, prefilled alone) finished; x decodes in lane 0 (slot 0) while a2 continues it in slot 1."""

    x = _prompt(40, salt=3)
    runner.chunk("x", x, 0, len(x), 0)
    a1 = _prompt(1000, salt=1)
    runner.chunk("a1", a1, 0, len(a1), 1)
    old = list(runner.blocks["a1"])
    assert runner.pool.page_table.block_ids == tuple(old)
    runner.finish("a1")
    a2 = runner.history["a1"] + _prompt(600, salt=2)
    return x, a1, a2, old


def test_a_long_continuation_moves_its_pages_at_the_chunk_that_holds_them_no_device() -> None:
    runner = Runner()
    x, a1, a2, old = _conversation(runner)
    pages = -(-len(a1) // PAGE)  # 8 pages of 128 (the chain holds a1's prompt end)
    calls = len(runner.chain.chunk_calls)
    assert runner.chunk("a2", a2, 0, 500, 1) is None
    partial = runner.sequence.partial
    assert partial.reuse == "extends" and partial.common == len(a1) and partial.deferred == tuple(old)
    assert runner.blocks["a2"] == old[::-1][:4]  # vLLM's first chunk: 4 of the 8 freed blocks, reversed
    assert runner.pool.page_table.block_ids == tuple(old) and runner.pool.moves == []  # the table keeps the old ids
    runner.step("x")  # x decodes between the chunks (its next block is not one of a1's)
    assert runner.chunk("a2", a2, 500, 1000, 1) is None
    assert partial.deferred is None and len(runner.pool.moves) == 1  # the list covers the 8 pages now
    assert runner.pool.page_table.block_ids == tuple(runner.blocks["a2"])
    assert len(runner.chain.chunk_calls) == calls  # nothing computed under the reuse so far
    runner.step("x")
    token = runner.chunk("a2", a2, 1000, len(a2), 1)
    assert token == next_token(a2) and runner.chain.inputs == a2
    record = runner.sequence.last_prefill
    assert (record.reuse, record.prefix_reused, record.chunks) == ("extends", len(a1), 3)
    assert runner.chain.chunk_calls[calls:][0][0] == len(a1)  # the computed rows start at the reused prefix's end
    for page in range(pages):  # every reused page landed in the block the request's table names for it
        assert runner.pool.memory[runner.blocks["a2"][page]] == (tuple(a1[: (page + 1) * PAGE]), page)
    assert runner.history["x"] == x + reference(x, 3)


def test_a_lane_handed_an_old_block_before_the_move_prefills_anew_no_device() -> None:
    runner = Runner()
    x, a1, a2, old = _conversation(runner)
    runner.chunk("a2", a2, 0, 500, 1)
    assert runner.sequence.partial.deferred == tuple(old)
    # x grows into one of a1's freed blocks that a2 has not been given yet
    taken = old[::-1][4]
    runner.free.remove(taken)
    runner.blocks["x"].append(taken)
    runner.step("x")
    assert runner.adapter.chain_blocks_clobbered
    calls = len(runner.chain.chunk_calls)
    runner.chunk("a2", a2, 500, 1000, 1)
    partial = runner.sequence.partial
    assert (partial.reuse, partial.common, partial.deferred) == ("reset", 0, None) and runner.pool.moves == []
    token = runner.chunk("a2", a2, 1000, len(a2), 1)
    assert token == next_token(a2) and runner.chain.inputs == a2
    assert runner.chain.chunk_calls[calls][0] == 0  # the prompt computed from position 0
    assert runner.sequence.last_prefill.reuse == "reset"


def test_a_continuation_whose_first_chunk_covers_its_pages_moves_at_once_no_device() -> None:
    runner = Runner()
    _, a1, a2, old = _conversation(runner)
    runner.chunk("a2", a2, 0, 1200, 1)  # a list of 10 blocks covers the 8 reused pages
    assert runner.sequence.partial.deferred is None and len(runner.pool.moves) == 1
    assert runner.chunk("a2", a2, 1200, len(a2), 1) == next_token(a2)
    assert runner.sequence.last_prefill.prefix_reused == len(a1)


def test_the_resident_prefix_wins_over_a_staged_load_while_its_move_waits_no_device() -> None:
    runner = Runner()
    _, a1, a2, old = _conversation(runner)
    sequence = runner.sequence
    first_chunk = old[::-1][:4]
    assert sequence._resident_movable(len(a1), "extends", first_chunk)  # deferrable: the old ids hold every page
    runner.pool.page_table.block_ids = tuple(old[:5])
    assert not sequence._resident_movable(len(a1), "extends", first_chunk)  # the old ids lack pages
    assert sequence._deferred_pages(len(a1), "extends", first_chunk) is None
