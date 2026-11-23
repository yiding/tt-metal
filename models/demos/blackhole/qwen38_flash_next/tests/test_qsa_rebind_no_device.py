# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M4 W29: the paged pool's resident rebind (``qsa_paged.rebind_passes``) on a host model of the pool, the vLLM
adapter's use of it (the temporaries it may take) and the pin that the block copy compiles before the captures.

vLLM hands a continuation its finished request's blocks back in reverse order, so the reused prefix's pages form
cycles (``old 1..5 -> new 5..1``); the passes must move any permutation, every pass a valid ``copy_blocks`` call
(distinct destinations, none of them read by the same pass), and leave every block outside the request and its
temporaries untouched."""

import inspect
import random
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as chat_session
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa_paged as qp
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages


def run_passes(passes, pool: int) -> dict[int, tuple]:
    """The pool after ``passes`` (block b starts as ``("block", b)``); checks each pass is one valid copy call."""

    memory = {b: ("block", b) for b in range(pool)}
    for pairs in passes:
        dsts = [dst for _, dst in pairs]
        sources = {src for src, _ in pairs if src != qp.ZERO_FILL}
        assert len(set(dsts)) == len(dsts), pairs
        assert not sources & set(dsts), pairs
        assert 0 < len(pairs) <= qsa_pages.MAX_PAIRS * 64
        before = dict(memory)
        for src, dst in pairs:
            memory[dst] = ("zero",) if src == qp.ZERO_FILL else before[src]
    return memory


def check_rebind(old, new, blocks, pool, spares=()):
    passes = qp.rebind_passes(old, new, blocks, spares=spares)
    assert passes is not None
    memory = run_passes(passes, pool)
    for j in range(blocks):
        assert memory[new[j]] == ("block", old[j]), f"page {j}"
    assert memory[qp.NULL_BLOCK] in (("block", qp.NULL_BLOCK), ("zero",))  # the null block ends zero if written
    if any(dst == qp.NULL_BLOCK for pairs in passes for _, dst in pairs):
        assert passes[-1] == [(qp.ZERO_FILL, qp.NULL_BLOCK)]
    allowed = set(new) | set(spares) | {qp.NULL_BLOCK}
    for block in range(pool):
        if block not in allowed:
            assert memory[block] == ("block", block), f"block {block} outside the request and its temporaries"
    return passes


def test_no_device_zero_fill_is_the_copy_programs_zero_source() -> None:
    assert qp.ZERO_FILL == qsa_pages.ZERO_SOURCE


@pytest.mark.parametrize("blocks", [2, 5, 16, 128])
def test_no_device_rebind_reversed(blocks) -> None:
    """vLLM's order for a continuation: the freed blocks back in reverse (2-cycles, a middle block fixed)."""

    old = list(range(1, blocks + 1))
    new = old[::-1]
    pool = 2 * blocks + 2  # room for a spare per cycle
    null_only = check_rebind(old, new, blocks, pool)
    with_spares = check_rebind(old, new, blocks, pool, spares=list(range(blocks + 1, pool)))
    assert len(with_spares) == 3  # every cycle broken at once: aside, the chain, back
    assert len(null_only) <= 3 * (blocks // 2) + 1  # one cycle at a time through the null block, then its zero fill


def test_no_device_rebind_cycles_chains_and_partial_prefixes() -> None:
    check_rebind([1, 2, 3, 4, 5, 6], [2, 3, 1, 5, 4, 6], 6, 10)  # a 3-cycle, a 2-cycle, a fixed block
    check_rebind([1, 2, 3], [2, 3, 7], 3, 10)  # a chain: 3 -> 7 first, then 2 -> 3, then 1 -> 2
    check_rebind([1, 2, 3, 4], [4, 1, 2, 3], 4, 10, spares=[9])  # one 4-cycle, a spare
    check_rebind([1, 2, 3, 4, 8], [4, 3, 2, 1, 9], 3, 12)  # only the reused prefix's pages move
    assert qp.rebind_passes([1, 2, 3], [1, 2, 3], 3) == []
    assert qp.rebind_passes([1, 2, 3], [3, 2, 1], 0) == []


def test_no_device_rebind_refuses_missing_or_null_pages() -> None:
    assert qp.rebind_passes([1, 2], [2, 1, 3], 3) is None  # the old ids lack page 2
    assert qp.rebind_passes([1, qp.NULL_BLOCK], [2, 1], 2) is None
    assert qp.rebind_passes([1, 2], [2, qp.NULL_BLOCK], 2) is None
    assert qp.rebind_passes([1, 1], [2, 3], 2) is None


def test_no_device_rebind_random_permutations() -> None:
    rng = random.Random(29)
    for _ in range(2000):
        pool = rng.randint(4, 60)
        ids = list(range(1, pool))
        rng.shuffle(ids)
        held = ids[: rng.randint(1, pool - 1)]
        rng.shuffle(ids)
        new = ids[: rng.randint(len(held), pool - 1)] if len(held) < pool - 1 else ids[: pool - 1]
        blocks = rng.randint(0, min(len(held), len(new)))
        free = [b for b in range(1, pool) if b not in new]
        spares = rng.sample(free, rng.randint(0, len(free))) if free and rng.random() < 0.5 else []
        check_rebind(held, new, blocks, pool, spares)


# -- the adapter --------------------------------------------------------------------------------------------------------


class FakePagedChain:
    def __init__(self, held, num_pages=40, page_size=128):
        self.paging = SimpleNamespace(page_size=page_size, num_pages=num_pages)
        self.page_table = SimpleNamespace(block_ids=tuple(held))
        self.passes = []

    def copy_passes(self, passes):
        self.passes.append([list(pairs) for pairs in passes])

    def write(self, block_ids, force=False):
        self.page_table.block_ids = tuple(int(b) for b in block_ids)
        return True


def sequence_over(chain, **kwargs):
    model = SimpleNamespace(paged_chain=chain)
    session = SimpleNamespace(chain=SimpleNamespace(built_target=SimpleNamespace(model=model)))
    return vllm_adapter.Qwen38VLLMSequence(session, **kwargs)


@pytest.mark.parametrize("exclusive", [True, False])
def test_no_device_adapter_reuses_a_reversed_prefix(exclusive) -> None:
    held = [1, 2, 3, 4, 5]
    new = [5, 4, 3, 2, 1, 6]
    chain = FakePagedChain(held)
    sequence = sequence_over(chain, pool_exclusive=exclusive)
    assert sequence._rebind_blocks(5 * 128, "extends", new) == (5 * 128, "extends")
    assert chain.page_table.block_ids == tuple(new)
    (passes,) = chain.passes
    memory = run_passes(passes, 40)
    assert [memory[b] for b in new[:5]] == [("block", b) for b in held]
    temps = {dst for pairs in passes for _, dst in pairs} - set(new)
    if exclusive:
        assert len(passes) == 3 and qp.NULL_BLOCK not in temps and not temps & set(held)
    else:
        # B > 1: other lanes own blocks the sequence cannot see, so only the null block parks a cycle's block
        assert temps == {qp.NULL_BLOCK} and passes[-1] == [(qp.ZERO_FILL, qp.NULL_BLOCK)]


def test_no_device_adapter_prefix_store_takes_no_spares() -> None:
    """Prefix caching on: free blocks may hold cached prefixes, so only the null block is a temporary."""

    flushed = []
    store = SimpleNamespace(flush=lambda written=(): flushed.append(sorted(written)))
    chain = FakePagedChain([1, 2, 3])
    sequence = sequence_over(chain, pool_exclusive=True, prefix_store=store)
    sequence._rebind_blocks(3 * 128, "extends", [3, 2, 1])
    temps = {dst for pairs in chain.passes[0] for _, dst in pairs} - {1, 2, 3}
    assert temps == {qp.NULL_BLOCK}
    assert flushed == [[1, 3]]  # the moved pages' blocks were written whole (block 2 kept its page)


def test_no_device_adapter_resets_when_the_old_ids_lack_a_page() -> None:
    chain = FakePagedChain([1, 2])
    sequence = sequence_over(chain, pool_exclusive=True)
    assert sequence._rebind_blocks(3 * 128, "extends", [3, 2, 1]) == (0, "reset")
    assert chain.passes == [] and chain.page_table.block_ids == (3, 2, 1)


def test_no_device_adapter_is_pool_exclusive_only_at_one_sequence() -> None:
    source = inspect.getsource(vllm_adapter.Qwen38ForCausalLM.initialize_vllm_model)
    assert "pool_exclusive=lanes is None" in source


# -- the warm pin -------------------------------------------------------------------------------------------------------


def test_no_device_block_copy_compiles_before_the_captures() -> None:
    """The rebind copies run at serve time, after the chain forbade program cache misses: the copy program must
    compile in the open's warm (every B, MTP on and off: the chain open, not the lanes' warm, runs it)."""

    source = inspect.getsource(chat_session.Qwen38TracedChain.open)
    warm = source.index("model.paged_chain.warm_copies()")
    assert warm < source.index("set_misses_allowed(False)")
    assert source.index('marker("after-chat-snapshot-warm-pass")') < warm  # after every warm pass: every pool bound
    # the warm is outside the lanes / MTP branches
    line = next(l for l in source.splitlines() if "model.paged_chain.warm_copies()" in l)
    assert len(line) - len(line.lstrip()) == 12


def test_no_device_warm_copies_zero_fills_the_null_block() -> None:
    calls = []

    class Pools:
        kv, index = "kv", "index"

    chain = qp.Qwen38QSAPagedChain(SimpleNamespace(page_size=128), page_table=None)
    chain.pools = {1: (None, Pools()), 2: (None, Pools())}
    original = qsa_pages.copy_blocks
    try:
        qsa_pages.copy_blocks = lambda kv, index, pairs, *, page_size: calls.append((kv, index, list(pairs)))
        chain.warm_copies()
    finally:
        qsa_pages.copy_blocks = original
    assert calls == [("kv", "index", [(qp.ZERO_FILL, qp.NULL_BLOCK)])] * 2
