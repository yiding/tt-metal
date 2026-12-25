# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of N44: gdp_step's prologue (gates, l2 norms) runs its element-wise SFPU work over the live rows
and only this head's beta tiles (imports ttnn; opens no device). The kernel itself: tools/n44_prologue_check.py on the
simulator (bitwise vs the int kernel, NaN-poisoned db padding rows and unread gate tiles)."""

import re
from pathlib import Path

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import runtime as R  # noqa: E402

FUSED = Path(R.__file__).resolve().parent / "fused"
KDIR = FUSED / "gdp_step" / "kernels"
WHOLE = r"\b(softplus_tile|exp_tile|sigmoid_tile|rsqrt_tile|mul_binary_tile|add_binary_tile|sub_binary_tile|" \
        r"mul_unary_tile|add_unary_tile|gdp_split_tile)\s*(<[^>]*>)?\s*\("


def _code(text):
    return "\n".join(line.split("//")[0] for line in text.splitlines())


def _body(code, name):
    """Source of the function `name` (from its signature to the matching closing brace)."""
    m = re.search(r"\bALWI void " + name + r"\(", code)
    assert m, name
    i = code.index("{", m.end())
    depth = 0
    for j in range(i, len(code)):
        depth += {"{": 1, "}": -1}.get(code[j], 0)
        if depth == 0:
            return code[m.start(): j + 1]
    raise AssertionError(name)


def _non_debug(code):
    """Drop #ifdef GDP_DEBUG ... #else branches (the diagnostics build keeps whole tiles)."""
    out, skip = [], False
    for line in code.splitlines():
        s = line.strip()
        if s.startswith("#ifdef GDP_DEBUG"):
            skip = True
            continue
        if skip and (s.startswith("#else") or s.startswith("#endif")):
            skip = False
            continue
        if not skip:
            out.append(line)
    return "\n".join(out)


@pytest.mark.parametrize("fn", ["gates", "row_stat", "l2_norm"])
def test_prologue_sfpu_ops_are_row_limited(fn):
    """gates / row_stat / l2_norm call no whole-tile element-wise SFPU op (only the *_init()s and gdp_rows:: /
    gdp_rows::split forms); the row reduce stays whole (per row)."""
    body = _body(_non_debug(_code((KDIR / "compute.cpp").read_text())), fn)
    calls = [m.group(0) for m in re.finditer(WHOLE, body)]
    assert calls == [], (fn, calls)
    assert "gdp_rows::" in body


def test_live_rows_constant_and_gated_norm_whole():
    code = _code((KDIR / "compute.cpp").read_text())
    assert re.search(r"#ifdef GDP_DEBUG\s*constexpr uint32_t lr = 32;\s*#else\s*constexpr uint32_t lr = rows;", code)
    assert "row_stat<lr>(src, base, head_tiles, false, eps_l2_bits)" in code
    assert "row_stat<32>(cb_g, 0, dv_tiles, true, eps_rms_bits)" in code  # gated norm: whole tiles (output padding)
    assert "gates(head)" in code


def test_gate_tiles_read_are_the_computed_ones():
    """The recurrence reads cb_gall at tile 0 (decay) and tile 1 + c / 32, c = heads + 3 head + i (i < 3); gates()
    computes tiles 1 + k for k in [(heads + 3 head) / 32, (heads + 3 head + 2) / 32]. Every (heads, head) of a dbt
    that holds the columns is covered."""
    code = _code((KDIR / "compute.cpp").read_text())
    assert "read_tile_value(cb_gall, 0, elem(t, head))" in code
    assert "const uint32_t c = heads + 3 * head + i;" in code
    assert "read_tile_value(cb_gall, 1 + c / 32, elem(t, c % 32))" in code
    assert "k0 = (heads + 3 * head) / 32, k1 = (heads + 3 * head + 2) / 32;" in code
    for heads in range(1, 33):
        dbt = (4 * heads + 31) // 32
        for head in range(heads):
            k0, k1 = (heads + 3 * head) // 32, (heads + 3 * head + 2) // 32
            assert k1 < dbt
            for i in range(3):
                assert k0 <= (heads + 3 * head + i) // 32 <= k1
    for k in ("reader.cpp", "writer.cpp"):  # no dataflow kernel touches the gate tiles
        assert "cb_gall" not in (KDIR / k).read_text()


def test_row_helpers_match_whole_tile_instantiations():
    """gdp_prologue_rows.h's helpers instantiate the same calculate_* functions as the whole-tile API calls the kernel
    used, with gdp_rows.h's iterations<R> / mode<R> (R = 32: the whole-tile call), and bring in their own headers."""
    h = _code((FUSED / "kernels" / "gdp_prologue_rows.h").read_text())
    assert "R <= 16 ? 2 * ((R + 3) / 4) : 8" in (FUSED / "kernels" / "gdp_rows.h").read_text()
    for frag in ("calculate_softplus,\n        (APPROX, DST_ACCUM_MODE, iterations<R>)",
                 "exp_tile<false, false, ckernel::InputClamping::ClampToNegative, iterations<R>>(idst, mode<R>)",
                 "sigmoid_tile<mode<R>, false, DST_ACCUM_MODE, iterations<R>>(idst)",
                 "calculate_rsqrt, (APPROX, iterations<R>, DST_ACCUM_MODE, false), idst, mode<R>",
                 "(APPROX, OP, iterations<R>, DST_ACCUM_MODE)",
                 "gdp_split_tf32, (iterations<R>), idst,\n        mode<R>"):
        assert frag in h, frag
    for inc in ("exp.h", "softplus.h", "rsqrt.h", "binop_with_scalar.h", "gdp_rows.h", "gdp_split.h"):
        assert inc + '"' in h, inc


def test_prologue_header_only_in_gdp_step():
    """Only gdp_step's compute includes gdp_prologue_rows.h; the other kernels that include gdp_rows.h / gdp_split.h
    (resid, ln, moe_route, experts_idx, gdp_prefill) keep their token streams (a 13:24 card run failed to build them
    when the helpers sat in gdp_rows.h without their headers)."""
    users = sorted(str(p.relative_to(FUSED)) for p in FUSED.rglob("*") if p.suffix in (".cpp", ".h")
                   and "gdp_prologue_rows.h" in p.read_text() and p.name != "gdp_prologue_rows.h")
    assert users == ["gdp_step/kernels/compute.cpp"], users
    for name in ("gdp_rows.h", "gdp_split.h"):
        assert "N44" not in (FUSED / "kernels" / name).read_text()


def test_poison_define_is_check_only():
    src = (FUSED / "gdp_step" / "__init__.py").read_text()
    assert 'os.environ.get("NC95_GDP_POISON_GALL") == "1"' in src
    k = _code((KDIR / "compute.cpp").read_text())
    assert k.count("GDP_POISON_GALL") == 2  # the fill.h include and the NaN fill of the unread gate tiles
