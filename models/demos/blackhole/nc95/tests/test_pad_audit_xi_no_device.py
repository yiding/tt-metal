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
