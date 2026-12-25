# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Padding audit (XI1 half, 12-25), no device: the producer-side fixes stay in place.

The device evidence is tools/pad_audit_xi.py on the simulator (planted NaN / +inf / 3e38 in every non-live place must
leave the live outputs bitwise unchanged; a planted live value must change them). These tests pin the code facts the
verdicts rest on, so a later edit that reopens a leak fails here first."""

import pathlib
import re

ROOT = pathlib.Path(__file__).resolve().parents[1]
DSK = ROOT / "tt" / "fused" / "dsa_select" / "kernels"


def code(path: pathlib.Path) -> str:
    """the source without // comments"""
    return "\n".join(line.split("//")[0] for line in path.read_text().splitlines())


def test_dsa_gathers_never_read_cache_row_0_for_a_sentinel():
    # the composed attention's gathers used to read cache row 0 for a sentinel (0xFFFFFFFF); row 0 is the pool's null
    # block (or another key), and a non-finite value there became a NaN score (q . k + (-inf)) and a NaN softmax row
    for name in ("gather.cpp", "gather_rows.cpp", "gather_tl_reader.cpp"):
        src = code(DSK / name)
        assert not re.search(r"0xFFFFFFFFu\s*\?\s*0\s*:\s*id", src), name  # no "sentinel -> row 0" address
        assert re.search(r"(id|ids\[c\])\s*==\s*0xFFFFFFFFu", src), name


def test_dsa_gathers_zero_the_sentinel_rows():
    assert re.search(r"if \(id == 0xFFFFFFFFu\) \{[^}]*z\[w\] = 0;", code(DSK / "gather_rows.cpp"), re.S)
    assert re.search(r"if \(id == 0xFFFFFFFFu\) \{[^}]*z\[w\] = 0;", code(DSK / "gather_tl_reader.cpp"), re.S)
    src = code(DSK / "gather.cpp")
    assert "dst[w] = sent ? 0u : src[w];" in src and re.search(r"if \(id == 0xFFFFFFFFu\) \{\s*continue;", src)


def test_experts_idx_slot_validity_is_the_exact_weight_bits():
    # experts_idx treats a slot as valid when its fp32 weight's bits are nonzero; moe_route writes exactly 0u for an
    # off-card / not-cached slot and zeroes the whole ws tile first (so ws padding is never read as a valid slot)
    rd = code(ROOT / "tt" / "fused" / "experts_idx" / "kernels" / "reader.cpp")
    assert "!= 0)" in rd and "for (uint32_t s = 0; s < S; ++s)" in rd
    wr = code(ROOT / "tt" / "fused" / "moe_route" / "kernels" / "mc_writer.cpp")
    assert "zero_l1(ws_l1, WST * fp32_tile_bytes);" in wr
    assert wr.count("? wv : 0u") + wr.count(": 0u;") >= 2


def test_experts_idx_p_rows_zeroed_before_the_slot_rows():
    # P_j rows t < T are zeroed for every j before the valid slots' rows land, so the SFPU P_j * W_j (IEEE under fp32
    # dest) never sees an L1 leftover in a live row
    wr = code(ROOT / "tt" / "fused" / "experts_idx" / "kernels" / "writer.cpp")
    i = wr.index("CircularBuffer(cb_p).reserve_back(KK);")
    assert "p[o + c] = 0;" in wr[i: i + 600]
