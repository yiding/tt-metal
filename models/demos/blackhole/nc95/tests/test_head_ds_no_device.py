# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the N31 column-chunked DRAM-sharded LM head (tt/head.py, tt/fused/head_unshard): the spec
parse, the output shards (they hold every column tile), the weight padding of each plan,
and that every head call site goes through Ops.linear (so the chunked head serves them all and open_serving warms it
through the decoders' own units). Imports ttnn; opens no device."""

import os
import re

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import head as H  # noqa: E402

K, VC = 3072, 131072
RESUME = ["16:8:r3w2", "16:16:r2w2", "8:16:r2w2", "8:16:r3w2", "4:16:r3w2", "4:48:r3w2"]
TT = os.path.join(os.path.dirname(__file__), "..", "tt")


def test_parse_off_and_scale():
    for off in ("0", "off", ""):
        assert H.parse(off, VC, K) is None
    C, plan, G = H.parse("16:16:r2w2", VC, K)
    assert (C, plan.n, plan.cores, plan.variant, G) == (16, 8192, 16, "r2w2", 1)
    C, plan, G = H.parse(H.DEFAULT, VC, K)
    assert (C, plan.n, plan.cores, plan.variant, G) == (4, 32768, 48, "r3w2", 4)
    C, plan, G = H.parse("16:16:r2w2:4", 2 * VC, K)  # TP1: same chunk width, twice the chunks
    assert (C, plan.n, G) == (32, 8192, 4)
    assert H.parse("4:48:r3w2:9", VC, K)[2] == 4  # group clamped to the chunks


def test_default_is_in0_block_w_2():
    # bitwise with the interleaved head only at its K blocking (in0_block_w = 2; N31 simulator)
    _, plan, _ = H.parse(H.DEFAULT, VC, K)
    assert plan.program_config().in0_block_w == 2


@pytest.mark.parametrize("spec", RESUME)
def test_the_shards_hold_every_tile(spec):
    """head_unshard's core i writes tiles i * per to (i + 1) * per - 1 of its chunk, up to the last valid one"""
    C, plan, _ = H.parse(spec, VC, K)
    per, valid = -(-plan.n // (32 * plan.cores)), plan.n // 32
    assert C * valid == VC // 32 and -(-valid // per) <= plan.cores


def test_weight_padding():
    # bytes per card beyond the head's own (per-bank tile rounding of each chunk's DRAM shard), MB
    tile = 1088  # bf8 tile bytes
    pad = {}
    for spec in RESUME:
        C, plan, _ = H.parse(spec, VC, K)
        pad[spec] = C * (8 * plan.bank_tiles - plan.n // 32) * (K // 32) * tile / 1e6
    assert pad["16:16:r2w2"] == pad["8:16:r2w2"] == 0
    assert pad[":".join(H.DEFAULT.split(":")[:3])] < 3.5  # the default 4:48:r3w2: 8 pad tiles per chunk (3.3 MB)
    assert pad["16:8:r3w2"] > 13 and pad["8:16:r3w2"] > 13 and pad["4:16:r3w2"] < 4


def test_every_head_call_goes_through_ops_linear():
    # W["head"] is a ChunkedHead when NC95_HEAD_DS is on: only Ops.linear knows how to run it
    for name in os.listdir(TT):
        if not name.endswith(".py") or name in ("weights.py", "head.py"):
            continue
        src = open(os.path.join(TT, name)).read()
        for m in re.finditer(r'W\["head"\]', src):
            line = src[src.rfind("\n", 0, m.start()) + 1: src.find("\n", m.end())]
            assert "ops.linear(" in line or '"head" in W' in line, (name, line)


def test_ops_linear_dispatches_chunked_head(monkeypatch):
    from models.demos.blackhole.nc95.tt import ops as O

    calls = []
    head = object.__new__(H.ChunkedHead)
    monkeypatch.setattr(H.ChunkedHead, "__call__", lambda self, x, dtype, ck: calls.append((x, dtype, ck)) or "lg")
    ops = object.__new__(O.Ops)
    ops.mm_ck, ops._ds_att = "ck", {}
    monkeypatch.setattr(O.Ops, "bf16", staticmethod(lambda x: x))
    assert ops.linear("x", head, dtype="fp32") == "lg"
    assert calls == [("x", "fp32", "ck")]


def test_ops_linear_hands_the_head_an_attached_shard_once(monkeypatch):
    from types import SimpleNamespace

    from models.demos.blackhole.nc95.tt import ops as O

    calls, freed = [], []
    head = object.__new__(H.ChunkedHead)
    head.plan = H.parse(H.DEFAULT, VC, K)[1]
    assert H.plan_of(dict(head=head)) is head.plan and H.plan_of(dict(head="interleaved")) is None
    monkeypatch.setattr(H.ChunkedHead, "__call__", lambda self, x, dtype, ck, xs=None: calls.append((x, xs)) or "lg")
    monkeypatch.setattr(O.ttnn, "deallocate", freed.append)
    ops = object.__new__(O.Ops)
    ops.mm_ck, ops._ds_att = "ck", {}
    x, other = SimpleNamespace(dtype=ttnn.bfloat16), SimpleNamespace(dtype=ttnn.bfloat16)
    ops.ds_attach(x, "shard", K, 48)
    for h in (other, x, x):  # another tensor doesn't take it, and the second call of x makes its own again
        assert ops.linear(h, head, dtype="fp32") == "lg"
    assert calls == [(other, None), (x, "shard"), (x, None)] and freed == ["shard"] and not ops._ds_att


def test_chunk_bounds_any_rank():
    # the model's W["head"] is rank 2 ([K, Vc]); the tools' heads are rank 4
    assert H.chunk_bounds((3072, 131072), 2, 32768) == ([0, 65536], [3072, 98304])
    assert H.chunk_bounds((1, 1, 3072, 131072), 0, 8192) == ([0, 0, 0, 0], [1, 1, 3072, 8192])
