# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M4 W50: ``m4.vllm_batch_ref`` (the W15 references) without a device.

* the chain is the ``--max-num-seqs 2`` serve's: its paged pool has the plugin's block count (34 blocks of 2048 at
  32k), exported as the serve exports it;
* the lane procedure on the paged pool: each lane decodes its own conversation's blocks (a fake pool whose blocks
  remember which conversation last wrote them), so the lanes equal the 1-row references in both modes; a procedure that
  imports both lanes on one table (the pre-W50 tool's) fails the check.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.tools.m4 import vllm_batch_ref as tool
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa_paged as qp


def test_serve_pool_pages_is_the_plugins_count():
    # the W15 serve's log: "paged QSA pool: 34 blocks of 2048 tokens" (--max-model-len 32704 --max-num-seqs 2)
    assert tool.serve_pool_pages(32704, 2, 2048) == 34
    assert tool.serve_pool_pages(32704, 1, 2048) == 17


def test_serve_chain_setup_exports_the_serve_pool(monkeypatch):
    monkeypatch.delenv(qp.PAGED_ENV, raising=False)
    monkeypatch.delenv(qp.PAGE_SIZE_ENV, raising=False)
    env = {}
    setup = tool.serve_chain_setup(32768, 2, environ=env)
    assert setup == {"paged": True, "max_model_len": 32704, "page_size": 2048, "pool_pages": 34}
    assert env == {qp.PAGE_SIZE_ENV: "2048", qp.POOL_PAGES_ENV: "34"}
    monkeypatch.setenv(qp.PAGED_ENV, "0")
    env = {}
    assert tool.serve_chain_setup(32768, 2, environ=env)["paged"] is False and env == {}


def stream(key, length):
    """A conversation's token stream (its prompt and its seed decide it)."""

    return [hash((key, i)) % 1000 for i in range(length)]


class FakePool:
    def __init__(self):
        self.table = None  # the chain's table
        self.owner = {}  # block -> the conversation that last wrote it

    def write(self, ids):
        self.table = list(ids)


class FakeSession:
    def __init__(self, pool):
        self.pool = pool
        self.key = None
        self.committed = []
        self.ple_context = None
        self.sampling = SimpleNamespace(device_policy_of=lambda request: ("policy", request.seed))

    def reset(self):
        self.key = None

    def complete(self, ids, count, *, stop_ids=(), sampling=None):
        self.key = (tuple(ids), None if sampling is None else sampling.seed)
        for block in self.pool.table:
            self.pool.owner[block] = self.key
        tokens = stream(self.key, count)
        self.committed = list(ids) + tokens
        return SimpleNamespace(token_ids=tokens, tokens_per_second=1.0)


@dataclass
class Record:
    key: tuple
    blocks: tuple
    start: int
    produced: list = field(default_factory=list)
    emitted: set = field(default_factory=set)


class FakeLanes:
    """Paged lanes: a lane reads its record's blocks; a block another conversation rewrote decodes garbage (-1)."""

    def __init__(self, pool, session, lanes=2):
        self.pool, self.session = pool, session
        self.records = [None] * lanes

    def import_from_chain(self, lane, session, *, slot=0, request=None, policy=None, prompt_tokens=0, block_ids=None):
        blocks = tuple(self.pool.table if block_ids is None else block_ids)
        start = len(session.committed) - len(session.key[0])
        self.records[lane] = Record(session.key, blocks, start)

    def release_lane(self, lane):
        self.records[lane] = None

    def begin(self):
        if any(record is None for record in self.records):
            raise RuntimeError("every lane needs an import")

    def step(self):
        for record in self.records:
            intact = all(self.pool.owner.get(block) == record.key for block in record.blocks)
            index = record.start + len(record.produced)
            record.produced.append(stream(record.key, index + 1)[index] if intact else -1)


REQUESTS = [
    {"label": "a", "ids": list(range(1016)), "seed": 7},
    {"label": "b", "ids": list(range(5, 1024)), "seed": 8},
]


def run(allocator, pool):
    session = FakeSession(pool)
    lanes = FakeLanes(pool, session)
    return tool.reference_pair(
        REQUESTS, session=session, lanes=lanes, allocator=allocator, chain_blocks=pool.write,
        sampling_request=lambda seed: SimpleNamespace(seed=seed), ref_tokens=96, lane_steps=48)  # fmt: skip


def test_reference_pair_lanes_decode_their_own_blocks():
    pool = FakePool()
    allocator = qp.Qwen38QSABlockAllocator(SimpleNamespace(page_size=2048, num_pages=34, max_blocks=16))
    entry = run(allocator, pool)
    assert entry["n"] == [1, 2]  # 1016 + 1 - 1 = 1017 + 2 - 1 = 0 mod 4
    for request, n in zip(entry["requests"], entry["n"]):
        for mode in tool.MODES:
            assert request[f"{mode}_lanes_equal_1row"], (request["label"], mode)
            assert request[f"{mode}_lanes"] == request[f"{mode}_1row"][n : n + 48]
        assert request["greedy_1row"] != request["sampled_1row"]
    blocks = [r["greedy_blocks"] for r in entry["requests"]]
    assert not set(blocks[0]) & set(blocks[1])
    assert sorted(allocator.free) == list(range(1, 34))  # every block back


def test_one_shared_table_fails_the_check():
    """The pre-W50 procedure on the pools: both lanes on the chain's one table (no block ids)."""

    pool = FakePool()
    pool.write([1, 2, 3])
    entry = run(None, pool)
    assert not entry["requests"][0]["greedy_lanes_equal_1row"]
