# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D37 item 3a on the device: the greedy_tail scans read the LM head's column chunks (``greedy_tail.LogitChunks``)
instead of their concat.

The same bf16 logits are uploaded whole and as column chunks (the LM head's ``LM_HEAD_CHUNK_COLUMNS`` at the
process's TP, and an uneven plan of odd tile widths so every scan core's range crosses chunk boundaries). Every output
of ``greedy_candidates`` (one row with and without the candidate row; lanes rows in the lane-split and the all-rows
forms) and of ``candidate_rows`` (1, 5 and 10 rows) is bitwise the concat's: values, ids, packed rows, lists.
Logits carry planted ties at the top and across chunk boundaries (the lowest id must win across a seam), signed zeros
and constant rows.

    QWEN38_FUSED_DEVICE_TEST=1 QWEN38_TP=1 TT_METAL_SIMULATOR=/data/config/libttsim_bh.so \\
        TT_METAL_DISABLE_SFPLOADMACRO=1 pytest models/demos/blackhole/qwen38_flash_next/tests/test_d37_logit_chunks_device.py
"""

import os

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, replicate_tensor_2d_mesh_mapper
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import LM_HEAD_CHUNK_COLUMNS, LOCAL_VOCAB_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail

pytestmark = pytest.mark.skipif(os.environ.get("QWEN38_FUSED_DEVICE_TEST") != "1", reason="requires a held mesh")

TILE = 32
SIM = bool(os.environ.get("TT_METAL_SIMULATOR"))


def _uneven(width: int) -> tuple[int, ...]:
    """Odd tile widths (1, 3, 7, 13, ... tiles) summing to ``width``: seams everywhere."""

    tiles, out, step = width // TILE, [], 0
    sizes = (1, 3, 7, 13, 29, 61, 127, 251, 509)
    while sum(out) < tiles:
        out.append(min(sizes[step % len(sizes)], tiles - sum(out)))
        step += 1
    return tuple(TILE * t for t in out)


def _upload(mesh, host: torch.Tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(
        host.contiguous(),
        dtype=dtype,
        layout=layout,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
    )


def _first(tensor) -> torch.Tensor:
    return ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])


def _bits(tensor) -> torch.Tensor:
    host = _first(tensor)
    if host.dtype == torch.bfloat16:
        return host.view(torch.int16).to(torch.int32)
    if host.dtype in (torch.float32,):
        return host.view(torch.int32)
    return host.to(torch.int64)


def _logits(rows: int, plan: tuple[int, ...], seed: int) -> torch.Tensor:
    width = sum(plan)
    g = torch.Generator().manual_seed(seed)
    host = (torch.randn((rows, width), generator=g) * 3).to(torch.bfloat16)
    seams = [sum(plan[: i + 1]) for i in range(len(plan) - 1)]
    for r in range(rows):
        if r == 1:
            host[r] = -(host[r].abs() + 0.5).to(torch.bfloat16)
            for seam in seams[:6]:  # signed zeros as the maximum on both sides of seams
                host[r, seam - 1], host[r, seam] = -0.0, 0.0
            continue
        if r == 2:
            host[r] = 1.25
            continue
        top = float(host[r].float().max()) + 4.0
        seam = seams[(7 * r) % len(seams)] if seams else width // 2
        host[r, seam - 1] = top  # a tie at the top across a seam: the lower id (left of the seam) wins
        host[r, seam] = top
        host[r, seams[-1] if seams else 5] = top
        perm = torch.randperm(width, generator=g)
        host[r, perm[:40]] = top - 2.0  # a tie group across the candidates' 32nd place
    return host.reshape(1, 1, rows, width)


def _chunks(mesh, host: torch.Tensor, plan):
    tensors, at = [], 0
    for width in plan:
        tensors.append(_upload(mesh, host[..., at : at + width]))
        at += width
    return greedy_tail.LogitChunks(tensors)


def _release(*items):
    for item in items:
        if isinstance(item, greedy_tail.LogitChunks):
            for tensor in item.tensors:
                ttnn.deallocate(tensor)
        elif item is not None:
            ttnn.deallocate(item)


def _equal(left, right, label):
    a, b = _bits(left), _bits(right)
    assert a.shape == b.shape and torch.equal(a, b), f"{label}: {torch.nonzero(a != b)[:8].tolist()}"


PLANS = {"lm_head": LM_HEAD_CHUNK_COLUMNS, "uneven": _uneven(LOCAL_VOCAB_SIZE)}


def test_no_device_plans_cover_the_shard():
    for plan in PLANS.values():
        assert sum(plan) == LOCAL_VOCAB_SIZE and all(w % TILE == 0 for w in plan)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("plan", list(PLANS))
@pytest.mark.parametrize("candidates", [0, greedy_tail.CANDIDATES])
def test_one_row_scan_reads_the_chunks(mesh_device, plan: str, candidates: int):
    host = _logits(1, PLANS[plan], seed=11 + candidates)
    whole = _upload(mesh_device, host)
    chunks = _chunks(mesh_device, host, PLANS[plan])
    vocab_start = _upload(mesh_device, torch.full((1, 1, 1, 1), 124160.0), ttnn.float32) if candidates else None
    kwargs = dict(packed_lanes=greedy_tail.PACKED_LANES_ROWS, candidates=candidates, vocab_start=vocab_start)
    want = greedy_tail.greedy_candidates(whole, **kwargs)
    got = greedy_tail.greedy_candidates(chunks, **kwargs)
    for name, a, b in zip(("values", "indices", "packed", "row"), got, want):
        _equal(a, b, f"{plan} one-row {name}")
    expected_id = int(torch.nonzero(host[0, 0, 0].float() == host[0, 0, 0].float().max())[0])
    assert int(_first(got[1]).reshape(-1)[0]) == expected_id
    print(f"D37 chunks one-row scan ({plan}, {len(PLANS[plan])} chunks, candidates {candidates}): equal")
    _release(whole, chunks, vocab_start, *want, *got)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("plan", list(PLANS))
@pytest.mark.parametrize("split", ["1", "0"], ids=["lane_split", "all_rows"])
def test_rows_scan_reads_the_chunks(mesh_device, monkeypatch, plan: str, split: str):
    monkeypatch.setenv(greedy_tail.LANE_SPLIT_ENV, split)
    rows = 5
    host = _logits(rows, PLANS[plan], seed=23)
    whole = _upload(mesh_device, host)
    chunks = _chunks(mesh_device, host, PLANS[plan])
    want = greedy_tail.greedy_candidates(whole, packed_lanes=greedy_tail.PACKED_LANES_ROWS)
    got = greedy_tail.greedy_candidates(chunks, packed_lanes=greedy_tail.PACKED_LANES_ROWS)
    for name, a, b in zip(("values", "indices", "packed"), got, want):
        _equal(a, b, f"{plan} rows {rows} split {split} {name}")
    print(f"D37 chunks {rows}-row scan ({plan}, lane_split {split}): equal")
    _release(whole, chunks, *want, *got)


@pytest.mark.parametrize("mesh_device", [MESH_SHAPE], indirect=True)
@pytest.mark.parametrize("plan", list(PLANS))
@pytest.mark.parametrize("rows", [1, 5, 10])
def test_candidate_rows_read_the_chunks(mesh_device, plan: str, rows: int):
    host = _logits(rows, PLANS[plan], seed=31 + rows)
    whole = _upload(mesh_device, host)
    chunks = _chunks(mesh_device, host, PLANS[plan])
    vocab_start = _upload(mesh_device, torch.full((1, 1, 1, 1), 124160.0), ttnn.float32)
    want = greedy_tail.candidate_rows(whole, vocab_start=vocab_start)
    got = greedy_tail.candidate_rows(chunks, vocab_start=vocab_start)
    _equal(got, want, f"{plan} candidate rows {rows}")
    print(f"D37 chunks candidate rows ({plan}, {rows} rows): equal")
    _release(whole, chunks, vocab_start, want, got)
