# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``fp.live_rows_defines`` and ``fp.live_rows_hint`` (no device): the GR live-rows define from a tensor's logical rows,
capped by the MTP verify / batch passes' hint (their GR reads and writes run on the padded 32-row tile), and the verify
and batch layer bodies calling their four GR reads / writes inside the hint; the MoE views of those bodies (their block's
padding rows are zero under the hint) and the unhinted lane verify keeping the slice / pad."""

from __future__ import annotations

import ast
import inspect
import textwrap
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_batch, mtp_lanes, mtp_v2
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp


def _tensor(rows: int, padded: int):
    return SimpleNamespace(shape=(1, 4, rows, 640), padded_shape=(1, 4, padded, 640))


@pytest.mark.parametrize(
    ("rows", "padded", "hint", "expected"),
    [
        (5, 32, None, "5"),
        (16, 32, None, "16"),
        (17, 32, None, None),
        (32, 32, None, None),
        (128, 128, None, None),
        (32, 32, 5, "5"),
        (32, 32, 10, "10"),
        (32, 32, 16, "16"),
        (32, 32, 20, None),
        (32, 32, 32, None),
        (1, 32, 5, "1"),
        (128, 128, 5, None),
    ],
)
def test_live_rows_defines(rows, padded, hint, expected):
    tensor = _tensor(rows, padded)
    if hint is None:
        got = fp.live_rows_defines(tensor)
    else:
        with fp.live_rows_hint(hint):
            got = fp.live_rows_defines(tensor)
    assert got == (() if expected is None else ((fp.LIVE_ROWS_DEFINE, expected),))


def test_live_rows_hint_restores_and_nests():
    tensor = _tensor(32, 32)
    assert fp.live_rows_defines(tensor) == ()
    with fp.live_rows_hint(10):
        with fp.live_rows_hint(5):
            assert fp.live_rows_defines(tensor) == ((fp.LIVE_ROWS_DEFINE, "5"),)
        assert fp.live_rows_defines(tensor) == ((fp.LIVE_ROWS_DEFINE, "10"),)
    assert fp.live_rows_defines(tensor) == ()
    with pytest.raises(RuntimeError):
        with fp.live_rows_hint(5):
            raise RuntimeError("inside")
    assert fp.live_rows_defines(tensor) == ()


@pytest.mark.parametrize("rows", [0, 33, True, 5.0])
def test_live_rows_hint_rejects(rows):
    with pytest.raises(ValueError):
        with fp.live_rows_hint(rows):
            pass


@pytest.mark.parametrize(
    ("function", "hint"),
    [(mtp_v2._forward_layer_verify, "layer_verify.rows"), (mtp_batch._forward_layer_batch, "moe.rows")],
)
def test_verify_bodies_run_their_gr_calls_inside_the_hint(function, hint):
    """Every GR read_rows / write_rows of the verify and batch layer bodies sits inside ``live_rows_hint(<R>)``."""

    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    calls, hinted = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in ("read_rows", "write_rows"):
            calls.append(node)
        if isinstance(node, ast.With):
            for item in node.items:
                expr = item.context_expr
                if isinstance(expr, ast.Call) and ast.unparse(expr.func) == "fused_program.live_rows_hint":
                    assert ast.unparse(expr.args[0]) == hint
                    hinted += [n for b in node.body for n in ast.walk(b) if isinstance(n, ast.Call)]
    assert len(calls) == 4
    assert all(c in hinted for c in calls)


def _calls(function) -> list[str]:
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    return [ast.unparse(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)]


def _hinted(function) -> bool:
    return "fused_program.live_rows_hint" in _calls(function)


@pytest.mark.parametrize("function", [mtp_v2._forward_layer_verify, mtp_batch._forward_layer_batch])
def test_hinted_bodies_take_the_moe_rows_as_views(function):
    """Under the hint the block's rows [R, 32) are zero: the MoE input is a view of the block's first rows and its
    output a 32-row view (no slice into a persistent buffer, no pad, no gather rekey)."""

    calls = _calls(function)
    assert _hinted(function)
    assert calls.count("_moe_rows_view") == 1 and calls.count("_block_rows_view") == 1
    assert "fused_gr_read.rekey_gathered" not in calls
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    for node in ast.walk(tree):  # the PLE layer's head slice and pad stay; nothing slices or pads the MoE rows
        if isinstance(node, ast.Call) and ast.unparse(node.func) in ("_pad_rows", "ttnn.slice"):
            assert "moe" not in ast.unparse(node).lower(), ast.unparse(node)
            assert not any(keyword.arg == "output_tensor" for keyword in node.keywords), ast.unparse(node)
    read = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.With)
        and any(ast.unparse(item.context_expr.func) == "fused_program.live_rows_hint" for item in node.items)
        and any(isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "read_rows" for b in node.body for n in ast.walk(b))
        and any("gather_into" in ast.unparse(item.context_expr) for item in node.items)
    )
    view = next(node for node in ast.walk(tree) if isinstance(node, ast.Call) and ast.unparse(node.func) == "_moe_rows_view")
    assert read.lineno < view.lineno and ast.unparse(view.args[0]) == "mlp_input"


def test_unhinted_lane_verify_keeps_the_slice_and_pad():
    """The lane verify runs its GR calls without the hint (its block's padding rows are not shown zero): it keeps the
    slice into the persistent MoE input and the pad of the MoE output."""

    calls = _calls(mtp_lanes._forward_layer_verify_lanes)
    assert not _hinted(mtp_lanes._forward_layer_verify_lanes)
    assert "_moe_rows_view" not in calls and "_block_rows_view" not in calls
    assert "ttnn.slice" in calls and "_pad_rows" in calls


def test_no_verify_state_holds_a_moe_input_buffer():
    """The B=1 verify / draft layer state and the batch layer hold no persistent MoE input (the views replaced it)."""

    import dataclasses

    for cls in (mtp_v2.Qwen38TTNNVerifyLayerState, mtp_batch.Qwen38TTNNBatchLayer):
        assert "moe_input" not in {field.name for field in dataclasses.fields(cls)}, cls.__name__
