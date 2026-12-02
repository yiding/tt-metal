# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D32 without a device: ``QWEN38_MTP_FUSED_CANDIDATES`` (default on since D34), the split's candidate-row dispatch, the
greedy_tail candidate rows' geometry (groups, staging) and the kernels' selection rule (a host model of rows_scan +
rows_merge against the canonical top 32), and the argument that every consumer is blind to the order inside a tie
group."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.ttnn import device_sampler as ds
from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import LOCAL_VOCAB_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail

K = greedy_tail.CANDIDATES


def test_no_device_switch_defaults_on(expect_error) -> None:
    # D34: unset / empty is on (the default), 1 on, 0 off, anything else an error (the D31 switches' parse)
    env = mtp_v2.FUSED_CANDIDATES_ENV
    assert env == "QWEN38_MTP_FUSED_CANDIDATES"
    assert mtp_v2.fused_candidates_from_env({}) is True
    assert mtp_v2.fused_candidates_from_env({env: ""}) is True
    assert mtp_v2.fused_candidates_from_env({env: " "}) is True
    assert mtp_v2.fused_candidates_from_env({env: "0"}) is False
    assert mtp_v2.fused_candidates_from_env({env: " 0 "}) is False
    assert mtp_v2.fused_candidates_from_env({env: "1"}) is True
    assert mtp_v2.fused_candidates_from_env({env: " 1 "}) is True
    for bad in ("on", "true", "2", "yes", "off"):
        with expect_error(ValueError, match=env):
            mtp_v2.fused_candidates_from_env({env: bad})


def test_no_device_default_follows_the_candidate_row_kernel() -> None:
    # D34: the default needs the candidate_row fused kernel; QWEN38_FUSED_OFF naming it turns the default off, while an
    # explicit 1 stays on (the split's allocate then refuses it)
    env = mtp_v2.FUSED_CANDIDATES_ENV
    for tp in ("1", "2", "4"):
        assert mtp_v2.fused_candidates_resolved({"QWEN38_TP": tp}) is True
        assert mtp_v2.fused_candidates_resolved({"QWEN38_TP": tp, env: "0"}) is False
    off = {"QWEN38_TP": "2", "QWEN38_FUSED_OFF": greedy_tail.CANDIDATE_ROW}
    assert mtp_v2.fused_candidates_resolved(off) is False
    assert mtp_v2.fused_candidates_resolved({**off, env: ""}) is False
    assert mtp_v2.fused_candidates_resolved({**off, env: "1"}) is True


def test_no_device_split_dispatch(monkeypatch) -> None:
    calls = []

    class LMHead:
        def sampling_candidates(self, logits, constants, *, into=None, candidates=None):
            calls.append(("chain", logits, constants, into, candidates))
            return "chain-row"

    def fused(lm_head, logits, constants, *, into=None):
        calls.append(("fused", logits, constants, into))
        return "fused-row"

    monkeypatch.setattr(greedy_tail, "sampling_candidates_rows_fused", fused)
    head = LMHead()
    off = SimpleNamespace(fused_candidates=False, candidates_constants="constants")
    on = SimpleNamespace(fused_candidates=True, candidates_constants="constants")
    assert mtp_v2.split_candidate_rows(head, "logits", off, into="into") == "chain-row"
    assert mtp_v2.split_candidate_rows(head, "logits", on, into="into") == "fused-row"
    assert calls == [("chain", "logits", "constants", "into", None), ("fused", "logits", "constants", "into")]


def test_no_device_split_default_is_off() -> None:
    field = mtp_v2.Qwen38TTNNVerifySplit.__dataclass_fields__["fused_candidates"]
    assert field.default is False


@pytest.mark.parametrize("rows", [1, 2, 5, 10, 32])
@pytest.mark.parametrize("cores", [110, 130])
def test_no_device_groups_and_staging(rows: int, cores: int) -> None:
    tiles = LOCAL_VOCAB_SIZE // 32
    groups = greedy_tail.rows_scan_groups(rows, tiles, cores)
    assert 1 <= groups and rows * groups <= greedy_tail.ROWS_SCAN_RISCS * cores
    per_core = -(-tiles // groups)
    pages = greedy_tail.rows_scan_stage_pages(per_core)
    assert pages * 2048 >= ((128 * per_core + 63) & ~63) + 8 * K
    assert pages * 2048 <= 512 * 1024, "the scan's staging must fit L1 beside the firmware"
    merge = greedy_tail.rows_merge_stage_pages(groups)
    assert merge * 2048 >= ((groups * 8 * K + 63) & ~63) + 64 + 8 * K
    # one tile per group at most: a narrow shard still gives every group a tile
    assert greedy_tail.rows_scan_groups(1, 16, cores) == 16


def _key(bits: int) -> int:
    bits = bits if bits & 0x7FFF else 0
    return (~bits & 0xFFFF) if bits & 0x8000 else (bits | 0x8000)


def _scan_merge_model(row: torch.Tensor, groups: int) -> list[tuple[int, int]]:
    """rows_scan.cpp + rows_merge.cpp on one bf16 row: (value bits, local id) of the shard's top K."""

    bits = row.view(torch.int16).to(torch.int64) & 0xFFFF
    tiles = row.numel() // 32
    base, extra = divmod(tiles, groups)
    lists, start = [], 0
    for g in range(groups):
        count = base + (1 if g < extra else 0)
        kept: list[tuple[int, int, int]] = []  # (key, bits, id)
        for i in range(start * 32, (start + count) * 32):
            b = int(bits[i])
            b = b if b & 0x7FFF else 0
            k = _key(b)
            if len(kept) == K and k <= kept[-1][0]:
                continue
            at = len(kept) if len(kept) < K else K - 1
            if len(kept) < K:
                kept.append((0, 0, 0))
            while at > 0 and kept[at - 1][0] < k:
                kept[at] = kept[at - 1]
                at -= 1
            kept[at] = (k, b, i)
        lists.append(kept)
        start += count
    out, nxt = [], [0] * groups
    for _ in range(K):
        best = None
        for g in range(groups):
            if nxt[g] < len(lists[g]) and (best is None or lists[g][nxt[g]][0] > lists[best][nxt[best]][0]):
                best = g
        out.append(lists[best][nxt[best]][1:])
        nxt[best] += 1
    return out


@pytest.mark.parametrize("groups", [1, 3, 7, 16])
def test_no_device_selection_rule_is_the_canonical_top_k(groups: int) -> None:
    g = torch.Generator().manual_seed(groups)
    row = (torch.randn(16 * 32, generator=g) * 2).to(torch.bfloat16)
    perm = torch.randperm(row.numel(), generator=g)
    top = float(row.float().max()) + 3
    row[perm[:4]] = top
    row[perm[4:50]] = top - 1  # a tie group cut by the 32nd place
    row[perm[50]] = -0.0
    model = _scan_merge_model(row, groups)
    values = torch.where(row.float() == 0, torch.zeros(()), row.float())
    order = torch.sort(-values, stable=True).indices[:K]
    expected = [(int(values[i].to(torch.bfloat16).view(torch.int16)) & 0xFFFF, int(i)) for i in order]
    assert model == expected


def test_no_device_consumers_ignore_the_order_inside_a_tie_group() -> None:
    # the device sampler's host model on a row and on the same row with each shard's tie groups permuted: the same
    # draw, kept count and guard (it orders by (value desc, id asc) first, as row_kept_set and _candidate_scores)
    shards = ds.LANES // K
    g = torch.Generator().manual_seed(3)
    values = (torch.randn((shards, K), generator=g) * 2).round().sort(dim=1, descending=True).values.reshape(-1)
    ids = torch.cat([shard * 100_000 + torch.randperm(1000, generator=g)[:K] for shard in range(shards)])
    shuffled = ids.clone()
    for shard in range(shards):
        v, i = values[shard * K : (shard + 1) * K], shuffled[shard * K : (shard + 1) * K]
        for value in v.unique():
            where = torch.nonzero(v == value).reshape(-1)
            i[where] = i[where[torch.randperm(where.numel(), generator=g)]].clone()
    assert not torch.equal(ids, shuffled), "the row must have a reordered tie group"
    policy = ds.Qwen38DeviceSamplerPolicy(temperature=1.0, top_k=20, top_p=0.95, min_p=0.0)
    for u in (0.0, 0.25, 0.5, 0.75, 0.9375):
        a = ds.device_sampler_reference(values, ids.to(torch.int64), policy, u)
        b = ds.device_sampler_reference(values, shuffled.to(torch.int64), policy, u)
        assert (a.token_id, a.kept, a.sorted_lane, a.guard) == (b.token_id, b.kept, b.sorted_lane, b.guard)
