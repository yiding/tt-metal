# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N52 r3 b2_res (12-25): an open whose embedding table has no free block is refused by serving.table_fits with the
context, lanes and trace region asked and what would fit, before the allocator's raw out-of-memory error."""

from types import SimpleNamespace

import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import serving as S  # noqa: E402

TABLE = 805306368  # r3 b2_res: 805.3 MB per card


def _view(largest_mb, free_mb=1507.0):
    return {"banks": 8, "largest_free_gb": largest_mb / 1e3, "free_gb": free_mb / 1e3}


def test_r3_b2_res_is_refused_with_what_would_fit(monkeypatch):
    monkeypatch.setenv("NC95_TRACE_RESIDENT", "1")
    monkeypatch.setattr(S.R, "TRACE_MB", 192)
    m = SimpleNamespace(max_ctx=131072, lanes=2)
    with pytest.raises(RuntimeError) as e:
        S.table_fits(m, TABLE, _view(737.7))
    msg = str(e.value)
    for s in ("max_ctx 131072 x 2 lane(s)", "192 MB trace region", "NC95_TRACE_RESIDENT=1", "737.7 MB", "805.3 MB",
              "expert cache", "trace residency off"):
        assert s in msg, (s, msg)
    # the suggested context frees the shortfall (67.6 MB) at ROW_BYTES per row per lane
    ctx = int(msg.split("context of at most ~")[1].split(" ")[0])
    assert ctx % 1024 == 0 and (131072 - ctx) * 2 * S.ROW_BYTES >= TABLE - 737.7e6 and ctx >= 98304


def test_fits_passes_and_counts_bank_rounding():
    m = SimpleNamespace(max_ctx=98304, lanes=2)
    S.table_fits(m, TABLE, _view(1509.0))
    S.table_fits(m, TABLE, _view(TABLE / 1e6))  # exactly the table (8 banks divide it)
    with pytest.raises(RuntimeError):
        S.table_fits(m, TABLE + 1, _view(TABLE / 1e6))  # one byte more needs one more page row per bank


def test_the_messages_name_the_draft_head():
    """tt/draft_head.py's copy comes on top of the table: 226.5 MB per card"""
    from models.demos.blackhole.nc95.config import load_dims
    from models.demos.blackhole.nc95.tools import nc95_vllm_core as core

    m = SimpleNamespace(max_ctx=131072, lanes=2, d=load_dims(), tp=2)
    with pytest.raises(RuntimeError, match=r"MB in all; behind it the LM head of the draft passes takes another 226\.5 MB per card\)"):
        S.table_fits(m, TABLE, _view(737.7))
    assert core.DRAFT_HEAD_MB == 226.5


def test_place_embedding_checks_before_the_upload():
    import inspect

    src = inspect.getsource(S.place_embedding)
    assert src.index("table_fits(") < src.index("emb.upload()")


def test_refusal_only_where_the_table_is_placed():
    """N38 keep_table: an open that keeps the table in place never calls place_embedding, so never asks table_fits;
    place_embedding asks only while the table is not resident (about to be placed)"""
    import inspect

    import re

    src = inspect.getsource(S.open_serving)
    assert re.search(r'if emb is not None and not keep\["kept"\]:\n\s+place_embedding\(m, info\)', src)
    assert src.count("place_embedding(") == 1
    pe = inspect.getsource(S.place_embedding)
    assert re.search(r"if not emb\.resident\b[^\n]*\n\s+table_fits\(", pe)
