# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4 W11: the model's multi-core block top-k policy (``qsa.topk_row_splits``, ``QWEN38_TOPK_MULTICORE``).

1-row decode and draft steps ask topk_large_indices for 32 row splits; the MTP verify's R live rows for 64 (the op caps
at cores / R) on the live rows only; prefill chunks, slabs and lanes stay unsplit. ``QWEN38_TOPK_MULTICORE=0`` turns
every call back into the one-core-per-row program. The op's own tests: tests/ttnn/nightly/unit_tests/operations/
experimental/test_topk_large_indices.py (``row_splits``).
"""

from __future__ import annotations

import ast
import inspect
import os
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.qsa import CHUNK_ROWS, Qwen38TTNNQSA, topk_row_splits


@pytest.fixture
def policy_on(monkeypatch):
    monkeypatch.setattr(qsa_module, "TOPK_MULTICORE", True)
    monkeypatch.setattr(qsa_module, "TOPK_MULTICORE_OVERRIDE", None)
    monkeypatch.setattr(qsa_module, "TOPK_MULTICORE_ROLES", {"decode": True, "verify": True, "draft": True})


@pytest.mark.parametrize("role", ["decode", "verify", "draft"])
@pytest.mark.parametrize("rows, expected", [(1, 32), (2, 64), (5, 64), (CHUNK_ROWS - 1, 64), (CHUNK_ROWS, None), (128, None)])
def test_no_device_split_counts(policy_on, role, rows, expected) -> None:
    assert topk_row_splits(rows, role) == expected


def test_no_device_off_switch_override_and_roles(policy_on, monkeypatch) -> None:
    monkeypatch.setattr(qsa_module, "TOPK_MULTICORE_OVERRIDE", 8)
    assert topk_row_splits(1, "decode") == 8 and topk_row_splits(CHUNK_ROWS, "decode") is None
    monkeypatch.setattr(qsa_module, "TOPK_MULTICORE_ROLES", {"decode": True, "verify": False, "draft": True})
    assert topk_row_splits(5, "verify") is None and topk_row_splits(5, "draft") == 8
    monkeypatch.setattr(qsa_module, "TOPK_MULTICORE", False)
    assert all(topk_row_splits(1, role) is None for role in ("decode", "verify", "draft"))
    with pytest.raises(ValueError):
        topk_row_splits(1, "lanes")


@pytest.mark.parametrize(
    "source_kind, rows, verify, expected",
    [
        ("backbone", 1, False, 32),
        ("backbone", 5, True, 64),
        ("backbone", 32, False, None),  # a prefill chunk or the fused lanes (several rows, not a verify)
        ("backbone", 5, False, None),
        ("mtp", 1, False, 32),
        ("mtp", 5, True, 64),
    ],
)
def test_no_device_call_site_roles(policy_on, monkeypatch, source_kind, rows, verify, expected) -> None:
    layer = SimpleNamespace(weights=SimpleNamespace(source_kind=source_kind))
    assert Qwen38TTNNQSA._topk_row_splits(layer, rows, verify=verify) == expected
    monkeypatch.setattr(
        qsa_module, "TOPK_MULTICORE_ROLES", {"decode": True, "verify": True, "draft": source_kind != "mtp"}
    )
    if source_kind == "mtp":
        assert Qwen38TTNNQSA._topk_row_splits(layer, rows, verify=verify) is None


def _calls(function, name: str) -> list[ast.Call]:
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    return [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == name
    ]


@pytest.mark.parametrize(
    "site, splits",
    [
        # the fused row: the shared call (the lanes take the 1-row splits per row under qsa.LANES_AS_DECODE), and the
        # per-lane-row call of LANES_AS_DECODE's own bounds (M4 W14a)
        ("_materialize_row_fused", ("self._topk_row_splits(1)", "self._topk_row_splits(rows, lanes=lanes)")),
        ("_materialize_row_generic", "self._topk_row_splits(1)"),
        ("_materialize_rows_chunk", "splits"),
    ],
)
def test_no_device_decode_verify_draft_sites_pass_the_split(site, splits) -> None:
    calls = _calls(getattr(Qwen38TTNNQSA, site), "topk_large_indices")
    found = sorted(ast.unparse(k.value) for call in calls for k in call.keywords if k.arg == "num_row_splits")
    assert len(found) == len(calls) and found == sorted(splits if isinstance(splits, tuple) else (splits,))


def test_no_device_only_the_verify_passes_live_rows_and_other_sites_are_unsplit() -> None:
    # the verify passes: the B=1 body and (DQ1) the shared batch body, whose lanes each run the B=1 verify tails
    verify_bodies = ("forward_verify_generic", "forward_verify_shared")
    for name in verify_bodies:
        (verify_call,) = _calls(getattr(Qwen38TTNNQSA, name), "_materialize_rows_chunk")
        assert [ast.unparse(k.value) for k in verify_call.keywords if k.arg == "live_rows"] == ["verify.rows"], name
    for name, member in inspect.getmembers(Qwen38TTNNQSA, inspect.isfunction):
        if name in verify_bodies:
            continue
        for call in _calls(member, "_materialize_rows_chunk"):
            assert not any(k.arg == "live_rows" for k in call.keywords), name
    for site in ("_materialize_rows_lanes", "_sparse_indices_slab", "_score_complete_blocks"):
        (call,) = _calls(getattr(Qwen38TTNNQSA, site), "topk_large_indices")
        assert not any(k.arg == "num_row_splits" for k in call.keywords), site


@pytest.mark.parametrize(
    "env, expected",
    [({}, (True, None)), ({"QWEN38_TOPK_MULTICORE": "0"}, (False, None)), ({"QWEN38_TOPK_MULTICORE": "16"}, (True, 16))],
)
def test_no_device_switch_is_read_at_import(env, expected) -> None:
    code = (
        "from models.demos.blackhole.qwen38_flash_next.ttnn import qsa;"
        "print(qsa.TOPK_MULTICORE, qsa.TOPK_MULTICORE_OVERRIDE, qsa.TOPK_MULTICORE_ROLES['verify'])"
    )
    child_env = {k: v for k, v in os.environ.items() if not k.startswith("QWEN38_TOPK_MULTICORE")}
    child_env.update(env)
    child_env["QWEN38_TOPK_MULTICORE_VERIFY"] = "0"
    out = subprocess.run([sys.executable, "-c", code], env=child_env, capture_output=True, text=True, check=True)
    assert out.stdout.split()[-3:] == [str(expected[0]), str(expected[1]), "False"]
