# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the vLLM adapter's prefix caching (M4 W17b, ``tools/qwen38_vllm_prefix.py``):

- the declaration: the attention page is the paged pool's block, the GDN ``MambaSpec`` fits it, align mode, the MTP
  depth's speculative blocks, one checkpoint block; off without ``QWEN38_VLLM_PREFIX_CACHING`` or prefix caching;
- the block layout fits a restore point at TP1 and TP2 (block size 2048);
- the streamed planner's windows: the pieces of a prompt split at its pass boundaries run exactly its passes;
- the split decisions (own reuse, restore, reset; valid and poisoned cuts);
- the adapter's prefill with state blocks on the fake chain: the pieces, the saves and the restores give the tokens and
  the device inputs of the unsplit prefill.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_no_device import FakeChain, next_token
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm as vllm_adapter
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_prefix as prefix
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession
from models.demos.blackhole.qwen38_flash_next.ttnn import streamed_prefill as streamed_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

BS = 2048
GROUPS = ((0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14), (16, 17, 18, 20, 21, 22, 24, 25, 26, 28, 29, 30))
GROUPS += ((32, 33, 34, 36, 37, 38, 40, 41, 42, 44, 45, 46),)


# ------------------------------------------------------------------------------------------------------ declaration


def _vllm_config(*, prefix_caching=True, mode="align", k=0, block_size=BS, budget=32768, max_model_len=32768):
    return SimpleNamespace(
        cache_config=SimpleNamespace(
            enable_prefix_caching=prefix_caching, mamba_cache_mode=mode, block_size=block_size
        ),
        speculative_config=None if not k else SimpleNamespace(num_speculative_tokens=k),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=budget),
        model_config=SimpleNamespace(max_model_len=max_model_len),
    )


def test_kv_cache_spec_no_device(monkeypatch) -> None:
    pytest.importorskip("vllm")
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    from models.demos.blackhole.qwen38_flash_next.config import LAYER_PATTERN
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa

    monkeypatch.delenv(prefix.PREFIX_CACHING_VARIABLE, raising=False)
    assert vllm_adapter.Qwen38ForCausalLM.get_kv_cache_spec(_vllm_config()) is None
    monkeypatch.setenv(prefix.PREFIX_CACHING_VARIABLE, "1")
    assert vllm_adapter.Qwen38ForCausalLM.get_kv_cache_spec(_vllm_config(prefix_caching=False)) is None
    specs = vllm_adapter.Qwen38ForCausalLM.get_kv_cache_spec(_vllm_config(k=4))
    assert len(specs) == len(LAYER_PATTERN) == 48
    attention = specs["model.layers.3.self_attn"]
    gdn = specs["model.layers.0.linear_attn"]
    assert isinstance(attention, FullAttentionSpec) and isinstance(gdn, MambaSpec)
    # one block of one QSA layer's paged pool: the KV rows and the index rows (bs / 4 rows of 128 bf16)
    assert attention.page_size_bytes == BS * (qsa.KV_ROW_WIDTH * 2) + (BS // 4) * 128 * 2
    assert attention.head_size == {1: 528, 2: 272, 4: 272}[TP_SIZE] or TP_SIZE not in (1, 2)
    assert gdn.page_size_bytes == attention.page_size_bytes >= gdn.state_content_size_bytes
    assert (gdn.block_size, gdn.mamba_cache_mode, gdn.num_speculative_blocks) == (BS, "align", 4)
    assert (gdn.num_prefill_checkpoint_blocks, gdn.prefill_checkpoint_alignment) == (1, BS)
    assert sum(isinstance(spec, MambaSpec) for spec in specs.values()) == 36
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="align"):
        vllm_adapter.Qwen38ForCausalLM.get_kv_cache_spec(_vllm_config(mode="none"))
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="block-size"):
        vllm_adapter.Qwen38ForCausalLM.get_kv_cache_spec(_vllm_config(block_size=512))


def test_env_and_launch_checks_no_device() -> None:
    assert prefix.prefix_caching_from_env({}) is False
    assert prefix.prefix_caching_from_env({prefix.PREFIX_CACHING_VARIABLE: "1"}) is True
    with pytest.raises(prefix.Qwen38PrefixCacheError):
        prefix.prefix_caching_from_env({prefix.PREFIX_CACHING_VARIABLE: "maybe"})
    prefix.check_launch(_vllm_config(budget=8192), mtp=False, max_num_seqs=2)
    prefix.check_launch(_vllm_config(budget=32768), mtp=True, max_num_seqs=1)
    with pytest.raises(prefix.Qwen38PrefixCacheError, match="max-num-batched-tokens"):
        prefix.check_launch(_vllm_config(budget=8192), mtp=True, max_num_seqs=1)
    with pytest.raises(prefix.Qwen38PrefixCacheError, match="one sequence"):
        prefix.check_launch(_vllm_config(), mtp=True, max_num_seqs=2)


# ------------------------------------------------------------------------------------------------------ the block layout


@pytest.mark.parametrize("tp", [1, 2])
def test_state_layout_fits_no_device(tp: int) -> None:
    """The restore point of the TP1 / TP2 chains in 2048-row blocks of the paged pool (sizes per device)."""

    row_bytes = {1: 2048, 2: 1024}[tp]
    recurrent = (48 // tp) * 128 * 128 * 4
    conv_scratch = 32 * (2 * 2048 + 4096) // tp * 2  # one [32, QKV / TP] bf16 tile row grid (row 0 of 4 slots packed)
    ple_scratch = 64 * (2560 // tp) * 2  # 9 slots x 4 rows packed: 36 rows, a 64-row tile grid
    staging, ring = 32 * (row_bytes // 2) * 2, 32 * 128 * 2
    slot_of = {layer: position for group in GROUPS for position, layer in enumerate(group)}
    extras = [("ple", -(-ple_scratch // row_bytes))]
    for key in [f"layer {4 * j + 3}" for j in range(12)] + ["mtp"]:
        extras += [(f"{key} staging", staging // row_bytes), (f"{key} ring", -(-ring // row_bytes))]
    layout = prefix.plan_state_layout(
        GROUPS,
        slot_of,
        block_rows=BS,
        recurrent_rows=recurrent // row_bytes,
        conv_rows=conv_scratch // row_bytes,
        extras=extras,
    )
    assert set(layout.extras) == {key for key, _ in extras}
    used = {}
    for key, rows in extras:
        group, slot, row = layout.extras[key]
        assert row >= layout.recurrent_rows + layout.conv_rows and row + rows <= BS
        for r in range(row, row + rows):
            assert (group, slot, r) not in used, key
            used[(group, slot, r)] = key
    for group, (slot, row) in enumerate(layout.headers):
        assert row == BS - 1 and (group, slot, row) not in used
    # too small a block refuses
    with pytest.raises(prefix.Qwen38PrefixCacheError):
        prefix.plan_state_layout(GROUPS, slot_of, block_rows=1024, recurrent_rows=1536, conv_rows=320, extras=())


def test_header_and_rows_no_device() -> None:
    words = prefix.header_words(4096, prefix.token_checksum(range(4096)), valid=True, group=1, groups=3)
    assert prefix.header_valid(words, position=4096, checksum=prefix.token_checksum(range(4096)), group=1, groups=3)
    assert not prefix.header_valid(words, position=2048, checksum=prefix.token_checksum(range(4096)), group=1, groups=3)
    poisoned = prefix.header_words(4096, 0, valid=False, group=1, groups=3)
    assert not prefix.header_valid(poisoned, position=4096, checksum=0, group=1, groups=3)
    assert prefix.layer_index("model.layers.17.linear_attn") == 17
    with pytest.raises(prefix.Qwen38PrefixCacheError):
        prefix.layer_index("lm_head")
    state = mamba_state(start=2048, end=5000, start_block=7, end_block=9, checkpoint=4096, checkpoint_block=8)
    row = prefix.mamba_row(state, 0, start=2048, end=5000)
    assert row.groups == GROUPS and row.start_blocks == (7, 107, 207) and row.checkpoint_blocks == (8, 108, 208)
    assert row.end_blocks == (9, 109, 209) and not row.intermediate
    with pytest.raises(prefix.Qwen38PrefixCacheError):
        prefix.mamba_row(state, 0, start=0, end=5000)  # a start block for a row with no earlier state


def mamba_state(*, start, end, start_block=0, end_block=1, checkpoint=0, checkpoint_block=0, intermediate=False):
    """One row's ``MambaStepState`` (the plugin's fields): group g's blocks are the given ones + 100 g."""

    groups = []
    for g, layers in enumerate(GROUPS):
        groups.append(
            SimpleNamespace(
                layer_names=tuple(f"model.layers.{layer}.linear_attn" for layer in layers),
                start_blocks=torch.tensor([start_block + 100 * g if start_block else 0], dtype=torch.int32),
                windows=torch.tensor([[end_block + 100 * g]], dtype=torch.int32),
                checkpoint_blocks=None
                if not checkpoint
                else torch.tensor([[checkpoint_block + 100 * g]], dtype=torch.int32),
            )
        )
    return SimpleNamespace(
        groups=tuple(groups),
        checkpoint_positions=None if not checkpoint else torch.tensor([[checkpoint]], dtype=torch.int32),
        intermediate_prefill_mask=torch.tensor([intermediate]),
    )


# ------------------------------------------------------------------------------------------------------ the planner windows


class _Form:
    def __init__(self, rows: int) -> None:
        self.rows = rows


@pytest.mark.parametrize("tp, row_groups", [(1, False), (2, False), (2, True)])
def test_plan_window_pieces_are_the_plan_no_device(tp: int, row_groups: bool) -> None:
    """Every split of a cold prompt (from 0, and a continuation from 128) at its block-aligned pass boundaries runs,
    piece by piece, exactly the prompt's passes (form, rows, real rows, accept count, position, tokens); a split inside
    a pass is refused.  ``row_groups``: the TP2 serving plan, slabs priced by the row-group schedule (W44)."""

    costs = streamed_module.PASS_COSTS[tp]
    prices = (
        streamed_module.planner_row_groups(streamed_module.ROW_GROUP_SIZES_DEFAULT[tp], True, tp=tp)
        if row_groups
        else None
    )
    assert (prices is not None) == row_groups
    forms = dict(
        chunk_state=_Form(32), long_chunk_state=_Form(128), slab_state=(_Form(2048), _Form(512)), row_groups=prices
    )
    checked = refused = 0
    for origin, count in [(0, n) for n in [2048, 2049, 4095, 4096, 4289, 6000, 8192 + 7, 17474, 32000, 65536 + 1234]] + [
        (128, n) for n in [4095, 17474, 30000]
    ]:
        tokens = [1000 + (i * 7919) % 50000 for i in range(count)]
        whole = streamed_module.plan_passes(tokens, origin, pass_costs=costs, **forms)
        starts = {item.position for item in whole} | {origin + count}
        for cut in range(BS, origin + count, BS):
            if cut not in starts:
                with pytest.raises(ValueError, match="pass boundaries"):
                    streamed_module.plan_passes(
                        tokens[: cut - origin], origin, pass_costs=costs, window=(origin, count), **forms
                    )
                refused += 1
                continue
            first = streamed_module.plan_passes(
                tokens[: cut - origin], origin, pass_costs=costs, window=(origin, count), **forms
            )
            second = streamed_module.plan_passes(
                tokens[cut - origin :], cut, pass_costs=costs, window=(origin, count), **forms
            )
            pieces = [(p.kind, p.rows, p.real_rows, p.accepted, p.position, p.tokens) for p in first + second]
            assert pieces == [(p.kind, p.rows, p.real_rows, p.accepted, p.position, p.tokens) for p in whole]
            assert [p.start for p in second] == [p.position - cut for p in second]
            checked += 1
    assert checked > 20 and refused > 0
    # a window from an unaligned origin (a continuation after decode): its forced steps come first
    tokens = list(range(5000))
    whole = streamed_module.plan_passes(tokens[3008:], 3008, pass_costs=costs, **forms)
    windowed = streamed_module.plan_passes(tokens[3008:], 3008, pass_costs=costs, window=(3000, 2000), **forms)
    assert [(p.kind, p.position) for p in whole] == [(p.kind, p.position) for p in windowed]


# ------------------------------------------------------------------------------------------------------ split decisions


def _stops(origin, count):
    return frozenset([origin, origin + count, *range(-(-origin // BS) * BS, origin + count, BS)])


def _row(**kwargs):
    defaults = dict(start=0, end=5000, groups=GROUPS, start_blocks=(0, 0, 0), end_blocks=(9, 109, 209))
    defaults.update(kwargs)
    return prefix.Qwen38MambaRow(**defaults)


def test_split_decisions_no_device() -> None:
    plan = prefix.plan_prefill_split
    # cold with a checkpoint: from 0, the cold plan, a valid cut
    split = plan(_row(checkpoint=4096, checkpoint_blocks=(8, 108, 208)), common=0, reuse="reset",
                 resident_cold=False, boundaries=_stops)
    assert (split.mode, split.start, split.window) == ("reset", 0, (0, 4999))
    assert split.cuts == ((4096, (8, 108, 208), True),)
    # a hit at 2048, no resident state: restore, the cold plan
    hit = _row(start=2048, start_blocks=(7, 107, 207), checkpoint=4096, checkpoint_blocks=(8, 108, 208))
    split = plan(hit, common=0, reuse="reset", resident_cold=False, boundaries=_stops)
    assert (split.mode, split.start, split.window, split.cuts[0][2]) == ("restore", 2048, (0, 4999), True)
    # the resident state covers the hit (multi-turn): its own reuse; a checkpoint it already passed is poisoned
    split = plan(hit, common=4500, reuse="extends", resident_cold=False, boundaries=_stops)
    assert (split.mode, split.start, split.window, split.cuts[0][2]) == ("own", 4500, (4500, 499), False)
    # resident state short of the hit: restore
    split = plan(hit, common=1000, reuse="extends", resident_cold=False, boundaries=_stops)
    assert split.mode == "restore"
    # the hit inside a pass of the prompt's plan: from position 0, cuts still at boundaries
    split = plan(hit, common=0, reuse="reset", resident_cold=False, boundaries=lambda o, c: frozenset((o, o + c, 4096)))
    assert (split.mode, split.start, split.cuts[0][2]) == ("reset", 0, True)
    # an intermediate chunk ending at 4096, then its continuation from the resident cold state
    chunk = _row(end=4096, intermediate=True)
    split = plan(chunk, common=0, reuse="reset", resident_cold=False, boundaries=_stops)
    assert split.window == (0, 4096) and split.cuts == ((4096, (9, 109, 209), True),)
    follow = _row(start=4096, end=9000, start_blocks=(9, 109, 209))
    split = plan(follow, common=4096, reuse="extends", resident_cold=True, boundaries=_stops)
    assert (split.mode, split.window) == ("own", (0, 8999))
    split = plan(follow, common=4096, reuse="extends", resident_cold=False, boundaries=_stops)
    assert (split.mode, split.window) == ("own", (4096, 4903))


# ------------------------------------------------------------------------------------------------------ the adapter


class FakeStore:
    """Blocks as host copies of the fake chain's inputs; poisoned blocks hold None."""

    def __init__(self, chain) -> None:
        self.chain = chain
        self.blocks: dict[int, list[int] | None] = {}
        self.log: list[tuple] = []
        self.refuse = False

    def save(self, groups, blocks, *, token_ids):
        assert self.chain.inputs == list(token_ids), "the state saved is not the state after the cut"
        for block in blocks:
            self.blocks[block] = list(token_ids)
        self.log.append(("save", len(token_ids), tuple(blocks)))

    def poison(self, groups, blocks, *, position):
        for block in blocks:
            self.blocks[block] = None
        self.log.append(("poison", position, tuple(blocks)))

    def restore(self, groups, blocks, *, token_ids):
        held = [self.blocks.get(block) for block in blocks]
        if self.refuse or any(h != list(token_ids) for h in held):
            self.log.append(("refused", len(token_ids)))
            return False
        self.chain.inputs = list(token_ids)
        self.log.append(("restore", len(token_ids), tuple(blocks)))
        return True


class FakeRunner:
    @staticmethod
    def pass_boundaries(chain, origin, count):
        return _stops(origin, count)


def make_prefix_adapter():
    chain = FakeChain()
    chain.prefill_runner = FakeRunner()
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    store = FakeStore(chain)
    sequence = vllm_adapter.Qwen38VLLMSequence(session, prefix_store=store)
    return vllm_adapter.Qwen38ForCausalLM(sequence, mrope=False), chain, store


def prefill_rows(adapter, ids, *, start=0, **state):
    tokens = torch.tensor([list(ids)], dtype=torch.int64)
    return adapter.prefill_forward(
        tokens=tokens,
        start_pos=[start],
        prompt_lens=[len(ids)],
        page_table=None,
        kv_cache=[],
        empty_slots=[0],
        mamba_state=mamba_state(start=start, end=len(ids), **state),
    )


def _prompt(count, salt=0):
    return [1000 + (i * 7919 + salt * 31) % 50000 for i in range(count)]


def test_adapter_checkpoint_and_hit_no_device() -> None:
    adapter, chain, store = make_prefix_adapter()
    shared = _prompt(4096)
    first = shared + _prompt(904, salt=1)
    out = prefill_rows(adapter, first, start_block=0, checkpoint=4096, checkpoint_block=8)
    # the cold prompt ran as [0, 4096) and [4096, 4999) of the one plan, then the forced last step
    assert chain.chunk_calls == [(0, 4096), (4096, 903)]
    assert store.log == [("save", 4096, (8, 108, 208))]
    assert chain.inputs == first and adapter.sequence.last_prefill.reuse == "reset"
    cold_token = int(out.reshape(-1).argmax()) if out.dtype != torch.int32 else int(out)
    # a second prompt shares the first 4096 tokens: vLLM hits at 4096, the resident state does not cover it
    second = shared + _prompt(700, salt=2)
    chain.chunk_calls.clear()
    prefill_rows(adapter, second, start=4096, start_block=8)
    assert store.log[-1] == ("restore", 4096, (8, 108, 208))
    assert chain.chunk_calls == [(4096, 699)] and chain.inputs == second
    record = adapter.sequence.last_prefill
    assert (record.reuse, record.prefix_reused) == ("restore", 4096)
    assert cold_token == next_token(first)


def test_adapter_refused_hit_and_poison_no_device() -> None:
    adapter, chain, store = make_prefix_adapter()
    prompt = _prompt(5000)
    store.refuse = True
    prefill_rows(adapter, prompt, start=4096, start_block=8)  # a header that does not hold the state
    assert store.log == [("refused", 4096)] and chain.inputs == prompt
    assert chain.chunk_calls == [(0, 4999)] and adapter.sequence.last_prefill.reuse == "reset"
    # the next turn extends the resident conversation past its checkpoint: own reuse, the checkpoint poisoned
    store.refuse = False
    adapter.sequence.release()
    turn = prompt + [next_token(prompt)] + _prompt(3000, salt=3)
    chain.chunk_calls.clear()
    prefill_rows(adapter, turn, start=2048, start_block=8, checkpoint=4096, checkpoint_block=11)
    assert store.log[-1] == ("poison", 4096, (11, 111, 211))
    assert adapter.sequence.last_prefill.reuse == "extends" and chain.inputs == turn
    # a checkpoint ahead of the resident state, at a boundary of its own plan: saved on the way
    adapter.sequence.release()
    third = turn + [next_token(turn)] + _prompt(3000, salt=4)
    prefill_rows(adapter, third, start=4096, start_block=8, checkpoint=10240, checkpoint_block=12)
    assert store.log[-1] == ("save", 10240, (12, 112, 212)) and chain.inputs == third


def test_adapter_intermediate_chunks_no_device() -> None:
    adapter, chain, store = make_prefix_adapter()
    prompt = _prompt(9000)
    out = prefill_rows(adapter, prompt[:4096], end_block=9, intermediate=True)
    assert tuple(out.shape) == (1, 1, vllm_adapter.VOCAB_SIZE) and not out.any()
    assert store.log == [("save", 4096, (9, 109, 209))] and chain.inputs == prompt[:4096]
    assert adapter.sequence.resident_cold
    prefill_rows(adapter, prompt, start=4096, start_block=9, end_block=10)
    assert chain.chunk_calls == [(0, 4096), (4096, 4903)] and chain.inputs == prompt
    assert not adapter.sequence.resident_cold
    # the same continuation on another chain state restores the chunk's end
    other, other_chain, other_store = make_prefix_adapter()
    other_store.blocks = dict(store.blocks)
    prefill_rows(other, prompt, start=4096, start_block=9, end_block=10)
    assert other_store.log == [("restore", 4096, (9, 109, 209))] and other_chain.chunk_calls == [(4096, 4903)]


def make_mtp_prefix_adapter():
    """The MTP class over a prefix store; its chain records each chunk call's following token (the MTP layer's token
    after the chunk's last row) and plan window."""

    from models.demos.blackhole.qwen38_flash_next.tests.test_qwen38_vllm_mtp_no_device import FakeMTPChain
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_mtp as mtp_adapter

    class Chain(FakeMTPChain):
        def __init__(self) -> None:
            super().__init__()
            self.following: list[tuple[int, int, int | None, tuple[int, int] | None]] = []

        def chunk_prefill(self, token_ids, *, start_position, ple_context, forced_step, following_token=None, **hooks):
            self.following.append((start_position, len(token_ids), following_token, hooks.get("window")))
            return super().chunk_prefill(
                token_ids, start_position=start_position, ple_context=ple_context, forced_step=forced_step,
                following_token=following_token, **hooks
            )

    chain = Chain()
    chain.prefill_runner = FakeRunner()
    session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
    store = FakeStore(chain)
    sequence = vllm_adapter.Qwen38VLLMSequence(session, prefix_store=store)
    return mtp_adapter.Qwen38MTPForCausalLM(sequence), chain, store


def test_mtp_adapter_chunked_prompt_reads_the_whole_sequence_no_device() -> None:
    """D9: vLLM's align scheduler stops an MTP prompt's chunk at a shared-prefix junction (an attention hit whose GDN
    state is not cached) even within the step budget. The MTP class over a prefix store declares
    ``prefill_reads_whole_sequence`` on the instance (the class keeps the registered declaration), so the plugin passes
    the whole sequence: the chunk runs the whole prompt's plan up to its last boundary, its MTP rows get their following
    tokens from the sequence, and the next chunk finishes the prompt as the unchunked prefill does."""

    adapter, chain, store = make_mtp_prefix_adapter()
    assert adapter.model_capabilities["prefill_reads_whole_sequence"] is True
    assert not type(adapter).model_capabilities.get("prefill_reads_whole_sequence", False) or (
        vllm_adapter.interleave_from_env()
    )
    prompt = _prompt(9000)
    tokens = torch.tensor([prompt], dtype=torch.int64)
    sequence_lens = torch.tensor([len(prompt)], dtype=torch.int64)
    common = dict(page_table=None, kv_cache=[], empty_slots=[0], sequence_lens=sequence_lens)
    adapter.prefill_forward(
        tokens=tokens, start_pos=[0], prompt_lens=[6144],
        mamba_state=mamba_state(start=0, end=6144, end_block=9, intermediate=True), **common
    )
    assert store.log == [("save", 6144, (9, 109, 209))] and chain.inputs == prompt[:6144]
    adapter.prefill_forward(
        tokens=tokens, start_pos=[6144], prompt_lens=[len(prompt)],
        mamba_state=mamba_state(start=6144, start_block=9, end=len(prompt), end_block=10), **common
    )
    assert chain.inputs == prompt and adapter.sequence.last_prefill.reuse == "extends"
    # the pieces of the whole prompt's plan, each MTP row's following token the sequence's next one
    assert [(start, rows) for start, rows, _, _ in chain.following] == [(0, 6144), (6144, 2855)]
    assert all(window == (0, len(prompt) - 1) for *_, window in chain.following)
    assert all(following == prompt[start + rows] for start, rows, following, _ in chain.following)
    # the unchunked prompt on a fresh chain: the same tokens out
    whole, whole_chain, _ = make_mtp_prefix_adapter()
    whole.prefill_forward(
        tokens=tokens, start_pos=[0], prompt_lens=[len(prompt)],
        mamba_state=mamba_state(start=0, end=len(prompt)), **common
    )
    assert whole_chain.inputs == chain.inputs and whole_chain.row == chain.row


def test_mtp_adapter_chunk_without_the_whole_sequence_is_refused_no_device() -> None:
    """Without ``sequence_lens`` (a plugin that does not read the declaration) an MTP chunk is refused as before: its
    last row's MTP token is unknown."""

    adapter, _, _ = make_mtp_prefix_adapter()
    prompt = _prompt(9000)
    with pytest.raises(vllm_adapter.Qwen38VLLMError, match="whole sequence"):
        prefill_rows(adapter, prompt[:6144], end_block=9, intermediate=True)
