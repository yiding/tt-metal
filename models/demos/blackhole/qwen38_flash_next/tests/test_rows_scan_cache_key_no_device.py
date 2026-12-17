# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""rows_scan's program cache key distinguishes its per-core runtime-arg counts (no device).

generic_op's program hash (``ttnn.compute_program_descriptor_hash``) counts the cores with runtime args but not each
core's arg count; a cache hit then requires every core's count to equal the cached program's
(``validate_cached_runtime_arg_counts``, a TT_FATAL "Runtime args size mismatch"). greedy_tail's rows_scan over the LM
head's chunks (``candidate_rows`` on ``LogitChunks``) has 6 + 1 + 3 n args per core, n = the chunks its tile range
spans. Two row counts with the same items, cores and stage pages split the tiles differently: q38 TP2 (16 chunks) on
the P150's 130-core grid at rows 1 and 2, TP4 (8 chunks) at rows 2 and 4. ``key_runtime_arg_counts`` (the
descriptor's ``custom_program_hash``: the structural hash with the per-core counts) must make their program hashes
differ, without touching the kernels' compile-time args (no extra JIT builds).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import greedy_tail
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

TILE = 32
CHUNK_COLUMNS = (8192,) * 5 + (7040,) * 3  # LM_HEAD_CHUNK_COLUMNS at TP4; x2 at TP2
GRID = (13, 10)  # the P150's compute grid


class _Mesh:
    def compute_with_storage_grid_size(self):
        return SimpleNamespace(x=GRID[0], y=GRID[1])


class _Chunk:
    """A DRAM interleaved bf16 TILE chunk ``[1,1,rows,width]`` at a fixed fake address."""

    def __init__(self, rows: int, width: int, address: int) -> None:
        self.shape = (1, 1, rows, width)
        self.dtype, self.layout = ttnn.bfloat16, ttnn.TILE_LAYOUT
        self._address = address

    def memory_config(self):
        return ttnn.DRAM_MEMORY_CONFIG

    def buffer_address(self) -> int:
        return self._address


def _program(rows: int, chunk_columns):
    chunks = [_Chunk(rows, w, 0x100000 * (c + 1)) for c, w in enumerate(chunk_columns)]
    logits = greedy_tail.LogitChunks(chunks)
    lists = SimpleNamespace(buffer_address=lambda: 0x4000000)
    return greedy_tail.rows_scan_program(logits, lists, _Mesh(), rows=rows)


def _arg_counts(descriptor) -> list[dict[tuple[int, int], int]]:
    out = []
    for kernel in descriptor.kernels:
        counts = {}
        for core_range in kernel.core_ranges.ranges():
            for x in range(core_range.start.x, core_range.end.x + 1):
                for y in range(core_range.start.y, core_range.end.y + 1):
                    counts[(x, y)] = len(list(kernel.runtime_args[x][y]))
        out.append(counts)
    return out


@pytest.fixture(autouse=True)
def _fake_accessor(monkeypatch):
    # the same accessor compile-time args for every tensor (no device): the hash sees what it sees on the device
    monkeypatch.setattr(fp, "tensor_accessor_args", lambda tensor: [1, 2, 3])


@pytest.mark.parametrize(
    "label, chunk_columns, rows_pair",
    [("tp2", CHUNK_COLUMNS * 2, (1, 2)), ("tp4", CHUNK_COLUMNS, (2, 4))],
)
def test_rows_scan_hash_tracks_runtime_arg_counts_no_device(label, chunk_columns, rows_pair) -> None:
    a, b = (_program(rows, chunk_columns) for rows in rows_pair)
    # the colliding pair: same kernels on the same cores with the same CB sizes ...
    assert [str(k.core_ranges) for k in a.kernels] == [str(k.core_ranges) for k in b.kernels], label
    assert [c.total_size for c in a.cbs] == [c.total_size for c in b.cbs], label
    # ... but some core's runtime-arg count differs (the segment lists)
    counts_a, counts_b = _arg_counts(a), _arg_counts(b)
    assert [set(c) for c in counts_a] == [set(c) for c in counts_b], label
    assert counts_a != counts_b, f"{label}: rows {rows_pair} have the same per-core arg counts"
    # so the program hashes must differ, or the second launch's cache hit fails the arg-count check
    assert ttnn.compute_program_descriptor_hash(a) != ttnn.compute_program_descriptor_hash(
        b
    ), f"{label}: rows {rows_pair} hash equal with different per-core runtime-arg counts"
    # the kernels compile the same (one JIT build per RISC for both row counts)
    for ka, kb in zip(a.kernels, b.kernels):
        assert list(ka.compile_time_args) == list(kb.compile_time_args), label
        assert sorted(ka.named_compile_time_args) == sorted(kb.named_compile_time_args), label
        assert sorted(ka.defines) == sorted(kb.defines), label


def test_rows_scan_hash_stable_for_equal_layouts_no_device() -> None:
    # equal arg layouts keep one program (only the addresses differ): no extra cache entries or JIT builds
    a = _program(2, CHUNK_COLUMNS * 2)
    chunks = [_Chunk(2, w, 0x200000 * (c + 1)) for c, w in enumerate(CHUNK_COLUMNS * 2)]
    lists = SimpleNamespace(buffer_address=lambda: 0x8000000)
    b = greedy_tail.rows_scan_program(greedy_tail.LogitChunks(chunks), lists, _Mesh(), rows=2)
    assert ttnn.compute_program_descriptor_hash(a) == ttnn.compute_program_descriptor_hash(b)
