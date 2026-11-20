# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""U18: ``tools/qwen38_session_sequence.py compare`` flags any stream difference between two runs (timings may
differ)."""

from __future__ import annotations

import json

from models.demos.blackhole.qwen38_flash_next.tools import qwen38_session_sequence as sequence


def _run(path, **changes):
    request = {
        "label": "json fresh",
        "token_ids": [1, 2, 3],
        "finish_reason": "length",
        "prefix_reused": 0,
        "reset": True,
        "restored": False,
        "position": 88,
        "wall_ms": 10.0,
        "ttft_ms": 1.0,
    }
    request.update(changes)
    path.mkdir()
    (path / "sequence.json").write_text(json.dumps({"requests": [request]}))
    return path


def test_compare_passes_equal_streams_whatever_the_timings(tmp_path, capsys) -> None:
    a = _run(tmp_path / "a")
    b = _run(tmp_path / "b", wall_ms=20.0, ttft_ms=3.0)
    assert sequence.compare(a, b) == 0
    assert capsys.readouterr().out.strip().endswith("identical")


def test_compare_fails_on_a_token_finish_or_reuse_difference(tmp_path) -> None:
    a = _run(tmp_path / "a")
    for index, change in enumerate(
        ({"token_ids": [1, 2, 4]}, {"finish_reason": "stop"}, {"prefix_reused": 1}, {"position": 89})
    ):
        assert sequence.compare(a, _run(tmp_path / f"b{index}", **change)) == 1
    assert set(sequence.STREAM_KEYS) >= {"token_ids", "finish_reason", "prefix_reused", "restored", "position"}
