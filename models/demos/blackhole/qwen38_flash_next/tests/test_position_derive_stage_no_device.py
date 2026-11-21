# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The fused position derive's L1 staging without a device (M4 W6, [[2026-11-21 - q38fn derive l1]]).

Before W6 both kernels staged the whole bf16 mask row (blocks * 2 bytes) in a fixed 24 / 26-page CB, so the 128k and
262k builds wrote past the CB into L1 the program had not reserved. The row now streams through at most two
``MASK_CHUNK_BYTES`` buffers, the CB is sized from the kernels' layout, and the kernels ``static_assert`` the layout
against the CB size the host passes. Checked here:

1. the host mirrors (``stage_bytes`` / ``lanes_stage_bytes``) equal the kernels' own constexpr layout, compiled with the
   host C++ compiler from the kernel sources at every build, and the kernels' ``static_assert`` refuses a CB one byte
   short (and accepts the exact size);
2. the staging stays under 48 KB at every build (8k .. 262k) and the host validator refuses a CB that cannot hold it,
   including the pre-W6 layout at 128k / 262k in the old 24 / 26 pages;
3. the kernels' chunked mask assembly, emulated step by step (MASK chunk, the zeros grains, the RISC remainder),
   writes exactly the mask row (bitwise) for positions on and around every chunk and grain boundary.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.ttnn import qsa
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import position_derive as pd

BUILDS = (8192, 32768, 65536, 131072, 262144)  # allocated contexts; blocks = context / 4 (TP-free: replicated rows)
KERNELS = {"derive": (pd.KERNEL, pd.stage_bytes), "derive_lanes": (pd.LANES_KERNEL, pd.lanes_stage_bytes)}
OLD_PAGES = {"derive": 24, "derive_lanes": 26}  # the pre-W6 fixed CBs
OLD_FIXED = {"derive": 13312, "derive_lanes": 11712}  # the pre-W6 layout's bytes past the whole bf16 row


def _layout_source(kernel: str) -> str:
    """The kernel's staging layout: its constexpr lines from the read grain through the CB static_assert."""

    text = (fp.REPO_ROOT / kernel).read_text()
    start = text.index("constexpr uint32_t dram_read_grain")
    end = text.index("\n", text.index('static_assert(stage_bytes <= stage_capacity, "CB cb_stage'))
    return text[start:end]


def _compile_layout(tmp_path, kernel: str, blocks: int, capacity: int):
    """Compile the kernel's layout with the named args; (ok, {name: value}) of the layout constants."""

    named = {
        "blocks": blocks,
        "slots": qsa.SPARSE_INDEX_CAPACITY,
        "rope_dim": pd.ROPE_DIM,
        "mask_chunk_limit": pd.MASK_CHUNK_BYTES,
        "stage_capacity": capacity,
    }
    names = ("stage_bytes", "mask_chunk_bytes", "mask_chunks", "mask_buffers", "stage_u32")
    source = "\n".join(
        ["#include <cstdint>", "#include <cstdio>"]
        + [f"constexpr uint32_t {k} = {v}u;" for k, v in named.items()]
        + [_layout_source(kernel)]
        + ["int main() {"]
        + [f'    std::printf("{n} %u\\n", (unsigned){n});' for n in names]
        + ["}"]
    )
    src, exe = tmp_path / "layout.cpp", tmp_path / "layout"
    src.write_text(source)
    built = subprocess.run(["g++", "-std=c++17", "-o", str(exe), str(src)], capture_output=True, text=True)
    if built.returncode:
        assert "cannot hold the staging layout" in built.stderr, built.stderr
        return False, {}
    out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
    return True, {k: int(v) for k, v in (line.split() for line in out.splitlines())}


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs a host C++ compiler")
@pytest.mark.parametrize("label", sorted(KERNELS))
@pytest.mark.parametrize("context", BUILDS)
def test_host_mirror_is_the_kernel_layout_and_the_kernel_refuses_a_short_cb(tmp_path, label, context):
    kernel, mirror = KERNELS[label]
    blocks = context // qsa.COMPRESS_RATIO
    needed = mirror(blocks)
    ok, layout = _compile_layout(tmp_path, kernel, blocks, needed)
    assert ok and layout["stage_bytes"] == needed, (label, context, layout)
    assert layout["stage_u32"] == pd.mask_staging_bytes(blocks)
    row = 2 * blocks
    assert layout["mask_chunks"] == -(-row // pd.MASK_CHUNK_BYTES)
    assert layout["mask_buffers"] == (1 if row <= pd.MASK_CHUNK_BYTES else 2)
    short, _ = _compile_layout(tmp_path, kernel, blocks, needed - 1)
    assert not short, f"{label} at {context}: the kernel's static_assert accepted a CB one byte short"


@pytest.mark.parametrize("label", sorted(KERNELS))
def test_staging_is_small_at_every_build_and_the_validator_refuses_short_cbs(label):
    _, mirror = KERNELS[label]
    for context in BUILDS:
        blocks = context // qsa.COMPRESS_RATIO
        needed = mirror(blocks)
        pages = pd.stage_pages(needed)
        assert needed <= 48 * 1024 and pages * pd.STAGE_PAGE_BYTES >= needed
        assert pd.check_stage(label, needed, pages) == pages * pd.STAGE_PAGE_BYTES
        with pytest.raises(ValueError, match="cannot hold"):
            pd.check_stage(label, needed, pages - 1)
        # the pre-W6 layout (whole row staged) in the pre-W6 CB: fits up to the 64k build, refused at 128k and 262k
        old = 2 * blocks + OLD_FIXED[label]
        if context >= 131072:
            with pytest.raises(ValueError, match="cannot hold"):
                pd.check_stage(label, old, OLD_PAGES[label])
        else:
            pd.check_stage(label, old, OLD_PAGES[label])
    # the 32k build and below stage the row in one buffer, as before W6 (same layout, so the same program shape)
    assert pd.mask_staging_bytes(8192) == 2 * 8192
    assert pd.mask_staging_bytes(65536) == 2 * pd.MASK_CHUNK_BYTES


def _mask_reference(blocks: int, position: int) -> torch.Tensor:
    complete = min((position + 1) >> 2, blocks)
    row = torch.full((blocks,), qsa.INDEXER_MASK_VALUE).to(torch.bfloat16)
    row[:complete] = 0.0
    return row.view(torch.int16)


def _mask_chunked(blocks: int, position: int) -> torch.Tensor:
    """derive.cpp / derive_lanes.cpp's mask loop on a model of the staging and the DRAM row (int16 lanes)."""

    template = torch.cat(
        [torch.zeros(blocks), torch.full((blocks,), qsa.INDEXER_MASK_VALUE)]
    ).to(torch.bfloat16).view(torch.int16)
    row_bytes = 2 * blocks
    chunk_bytes = min(row_bytes, pd.MASK_CHUNK_BYTES)
    chunks = -(-row_bytes // chunk_bytes)
    stage = torch.full((2 * chunk_bytes // 2,), 0x5A5A, dtype=torch.int16)  # garbage: every lane must be written
    out = torch.full((blocks,), 0x1234, dtype=torch.int16)
    zero_bytes = ((position + 1) >> 2) * 2
    for chunk in range(chunks):
        start = chunk * chunk_bytes
        size = min(chunk_bytes, row_bytes - start)
        buf = (chunk & 1) * chunk_bytes // 2
        stage[buf : buf + size // 2] = template[(row_bytes + start) // 2 : (row_bytes + start + size) // 2]
        zero_end = 0 if zero_bytes <= start else min(zero_bytes - start, size)
        bulk = zero_end & ~63
        stage[buf : buf + bulk // 2] = template[start // 2 : (start + bulk) // 2]
        stage[buf + bulk // 2 : buf + zero_end // 2] = 0
        out[start // 2 : (start + size) // 2] = stage[buf : buf + size // 2]
    return out


@pytest.mark.parametrize("context", (2048, 8192, 32768, 65536, 262144))
def test_chunked_mask_assembly_is_the_mask_row(context):
    blocks = context // qsa.COMPRESS_RATIO
    chunk_blocks = pd.MASK_CHUNK_BYTES // 2
    positions = {0, 3, 4, 5, 127, 128, 131, context - 1}
    for edge in range(0, blocks + 1, chunk_blocks):  # around every chunk boundary, and grain boundaries near it
        for delta in (-33, -32, -31, -1, 0, 1, 31, 32, 33):
            complete = edge + delta
            if 0 <= complete <= blocks:
                positions.update(p for p in (4 * complete - 1, 4 * complete, 4 * complete + 3) if 0 <= p < context)
    for position in sorted(positions):
        assert torch.equal(_mask_chunked(blocks, position), _mask_reference(blocks, position)), (context, position)


def test_both_programs_size_their_cb_from_the_layout_and_pass_its_size():
    source = Path(pd.__file__).read_text()
    assert 'cbs, stage_named = _stage("derive", stage_bytes(blocks), grid)' in source
    assert 'cbs, stage_named = _stage("derive_lanes", lanes_stage_bytes(blocks), grid_set)' in source
    assert source.count("named.update(stage_named)") == 2
    assert not re.search(r"STAGE_PAGES\s*=", source)  # no fixed page counts left
    for kernel in (pd.KERNEL, pd.LANES_KERNEL):
        text = (fp.REPO_ROOT / kernel).read_text()
        assert 'get_named_compile_time_arg_val("stage_capacity")' in text
        assert 'get_named_compile_time_arg_val("mask_chunk_limit")' in text
