# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Padding audit (XI1 half, 12-25), no device: the producer-side fixes stay in place.

The device evidence is tools/pad_audit_xi.py on the simulator (planted NaN / +inf / 3e38 in every non-live place must
leave the live outputs bitwise unchanged; a planted live value must change them). These tests pin the code facts the
verdicts rest on, so a later edit that reopens a leak fails here first."""

import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]


def code(path: pathlib.Path) -> str:
    """the source without // comments"""
    return "\n".join(line.split("//")[0] for line in path.read_text().splitlines())


def test_experts_idx_slot_validity_is_the_exact_weight_bits():
    # experts_idx takes a slot as "here" when the bits of its fp32 weight aren't 0. moe_route writes zeros to every row of the weights' tiles
    # first and then the weights of the experts that are here, so no row without a slot can look like one
    experts = code(ROOT / "tt" / "fused" / "experts_idx" / "kernels" / "experts_idx.rs")
    assert "if weight(s as u32).value().to_bits() == 0 { continue }" in experts
    route = code(ROOT / "tt" / "fused" / "moe_route" / "kernels" / "rows.rs")
    assert "let end = if last { SLOTS.next_multiple_of(32) } else { slot + TOP };" in route
    zeros = "for s in slot..end { slots.fill_row(s / 32 - page, s % 32, Element::new(0.0)) }"
    weights = "for i in 0..TOP { if ids[i as usize] != NONE { let s = slot + i; slots.set("
    assert route.index(zeros) < route.index(weights) < route.index("slots.done().push();")


def test_experts_idx_rows_without_an_expert_are_zeros():
    # the sum over the ranks sees a row for every (row, rank): the experts' own, and zeros for the ones that aren't here, all of them before
    # the tiles go on. So are the rows from LIVE on, which no product reads: tools/unused_rows.py looks at them after each call, in
    # rs_xidx_check.py and in the poison gate
    src = code(ROOT / "tt" / "fused" / "experts_idx" / "kernels" / "experts_idx.rs")
    assert "const FILLED: u32 = 32;" in src
    assert "let mut absent = (0..FILLED * K).filter(|&i| here[i as usize / 32] >> i % 32 & 1 == 0);" in src
    rest = "for i in absent { ranked.fill_row(i % K, i / K, Element::new(0.0)) }"
    assert src.index(rest) < src.index("ranked.done()")
