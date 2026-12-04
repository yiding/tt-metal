# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D37 without a device: the drafter batch's switches (registered bitwise, default on, each turned off by its name in
``QWEN38_FUSED_OFF``), item 3a's chunk segments, and the resolutions of items 3a, 4, 7b and 8."""

from __future__ import annotations

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import LM_HEAD_CHUNK_COLUMNS, LOCAL_VOCAB_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import drafter_switches as sw
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail, registry

SWITCHES = {
    sw.MTP_MIXER_DS: {2},
    sw.MTP_TAIL_REUSE_INPUTS: {1, 2, 4},
    sw.MTP_LM_HEAD_CHUNKS: {1, 2, 4},
    sw.MTP_SAMPLER_MERGE: {1, 2, 4},
    sw.MTP_TAIL_ROW_A: {1, 2, 4},
    sw.MTP_FINAL_POST_2D: {1, 2, 4},
}


@pytest.mark.parametrize("name", sorted(SWITCHES))
def test_no_device_switch_registered_bitwise_default_on(name: str) -> None:
    assert registry.kernel(name).tolerance == registry.BITWISE
    assert name in registry.DEFAULT_ON
    for tp in (1, 2, 4):
        on = {"QWEN38_TP": str(tp)}
        assert sw.switch_on(name, on) == (tp in SWITCHES[name])
        assert not sw.switch_on(name, {**on, "QWEN38_FUSED_OFF": name})
        assert not sw.switch_on(name, {**on, "QWEN38_FUSED_OFF": "all"})
        # another item's name leaves it on
        other = next(n for n in SWITCHES if n != name)
        assert sw.switch_on(name, {**on, "QWEN38_FUSED_OFF": other}) == (tp in SWITCHES[name])


class _Chunk:
    def __init__(self, width: int, address: int, rows: int = 1) -> None:
        import ttnn

        self.shape = (1, 1, rows, width)
        self.dtype, self.layout = ttnn.bfloat16, ttnn.TILE_LAYOUT
        self._address = address
        self._memory = ttnn.DRAM_MEMORY_CONFIG

    def memory_config(self):
        return self._memory

    def buffer_address(self) -> int:
        return self._address


def _chunks(plan, rows: int = 1):
    return greedy_tail.LogitChunks([_Chunk(w, 0x10000 * (i + 1), rows) for i, w in enumerate(plan)])


@pytest.mark.parametrize("plan", [LM_HEAD_CHUNK_COLUMNS, (32, 96, 64, 32 * 7)], ids=["lm_head", "small"])
def test_no_device_chunk_segments_cover_each_range(plan) -> None:
    chunks = _chunks(plan)
    tiles = sum(plan) // 32
    assert chunks.shape == (1, 1, 1, sum(plan)) and chunks.tiles == tuple(w // 32 for w in plan)
    starts = [sum(chunks.tiles[:i]) for i in range(len(plan))]
    for first, count in [(0, tiles), (0, 1), (tiles - 1, 1), (3, 5), (max(0, starts[-1] - 2), min(4, tiles - starts[-1] + 2))]:
        seg = chunks.segments(first, count)
        n = seg[0]
        assert len(seg) == 1 + 3 * n and sum(seg[3::3]) == count
        # each segment's pages map back to consecutive global tiles first .. first + count - 1, in order
        global_tiles = []
        for s in range(n):
            addr, page, pages = seg[1 + 3 * s : 4 + 3 * s]
            c = [0x10000 * (i + 1) for i in range(len(plan))].index(addr)
            assert 0 <= page and page + pages <= chunks.tiles[c] and pages > 0
            global_tiles += [starts[c] + page + i for i in range(pages)]
        assert global_tiles == list(range(first, first + count))
    with pytest.raises(ValueError):
        chunks.segments(tiles - 1, 2)


def test_no_device_chunks_refuse_mixed_rows() -> None:
    with pytest.raises(ValueError):
        greedy_tail.LogitChunks([_Chunk(64, 1, rows=1), _Chunk(64, 2, rows=2)])
    with pytest.raises(ValueError):
        greedy_tail.LogitChunks([_Chunk(48, 1)])
    assert sum(LM_HEAD_CHUNK_COLUMNS) == LOCAL_VOCAB_SIZE


def test_no_device_draft_step_chunks_resolution(monkeypatch) -> None:
    fused = type("H", (), {"greedy_tail_fused": True, "logit_chunks": lambda self, hidden: None})()
    no_chunks = type("H", (), {"greedy_tail_fused": True})()
    chain = type("H", (), {"greedy_tail_fused": False})()
    split = type("S", (), {"fused_candidates": True})()
    topk = type("S", (), {"fused_candidates": False})()
    monkeypatch.delenv("QWEN38_FUSED_OFF", raising=False)
    assert mtp_v2.draft_step_chunks(fused, split, sampled=True)
    assert mtp_v2.draft_step_chunks(fused, None, sampled=False)
    assert not mtp_v2.draft_step_chunks(chain, split, sampled=False)  # the chain's greedy reads the concat
    assert not mtp_v2.draft_step_chunks(fused, topk, sampled=True)  # the topk chain's candidates read the concat
    assert not mtp_v2.draft_step_chunks(no_chunks, None, sampled=False)  # a head without chunk outputs
    monkeypatch.setenv("QWEN38_FUSED_OFF", sw.MTP_LM_HEAD_CHUNKS)
    assert not mtp_v2.draft_step_chunks(fused, split, sampled=True)
    assert not mtp_v2.logit_chunks_enabled()


def test_no_device_fused_form_warm_resolution() -> None:
    fused = type("H", (), {"greedy_tail_fused": True, "logit_chunks": lambda self, hidden: None})()
    chain = type("H", (), {"greedy_tail_fused": False})()
    on = {"QWEN38_TP": "2"}
    assert mtp_v2.fused_form_warm_needed(fused, on)  # the fused form's chunk scans are not the split forms' programs
    assert not mtp_v2.fused_form_warm_needed(fused, {**on, "QWEN38_FUSED_OFF": sw.MTP_LM_HEAD_CHUNKS})  # main's warm
    assert not mtp_v2.fused_form_warm_needed(chain, on)
    from_row = type("S", (), {"greedy_from_row": True})()
    keep_chain = type("S", (), {"greedy_from_row": False})()
    off_3a = {**on, "QWEN38_FUSED_OFF": sw.MTP_LM_HEAD_CHUNKS}
    assert mtp_v2.fused_form_warm_needed(fused, off_3a, split=from_row)  # item 2: the split drafts drop the chain
    assert mtp_v2.fused_form_warm_needed(chain, on, split=from_row)
    assert not mtp_v2.fused_form_warm_needed(fused, off_3a, split=keep_chain)  # main's warm


def test_no_device_sampler_merge_resolution() -> None:
    on = {"QWEN38_TP": "2"}
    assert mtp_v2.sampler_merge_resolved(fused_candidates=True, environ=on)
    assert not mtp_v2.sampler_merge_resolved(fused_candidates=False, environ=on)  # topk rows are not canonical
    assert not mtp_v2.sampler_merge_resolved(
        fused_candidates=True, environ={**on, "QWEN38_FUSED_OFF": sw.MTP_SAMPLER_MERGE}
    )
    from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_draft_sampling

    field = mtp_draft_sampling.Qwen38TTNNDraftSampler.__dataclass_fields__["sorted_rows"]
    assert field.default is False


def test_no_device_tail_row_a_resolution() -> None:
    on = {"QWEN38_TP": "2"}
    assert mtp_v2.tail_row_a_enabled(on)
    assert not mtp_v2.tail_row_a_enabled({**on, "QWEN38_FUSED_OFF": sw.MTP_TAIL_ROW_A})
