# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of relu2 and dsa_glue in Rust (tt/fused/relu2, tt/fused/dsa_glue): what each call gives the kernels, one program for
all sizes, and the forms that are refused. The kernels themselves: tools/relu2_glue_rust_check.py, on the simulator or a card."""

import os
import re

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.test_sample_rust_no_device import library  # noqa: E402,F401
from models.demos.blackhole.nc95.tests.test_score_rust_no_device import Shaped, ran  # noqa: E402,F401
from models.demos.blackhole.nc95.tests.test_small_rust_no_device import small  # noqa: E402,F401
from models.demos.blackhole.nc95.tt.fused import dsa_glue, relu2  # noqa: E402

RM = ttnn.ROW_MAJOR_LAYOUT


@pytest.fixture
def calls(ran, monkeypatch):  # noqa: F811
    monkeypatch.setattr(relu2.fp, "allocate", lambda shape, dtype, layout, mesh, config=None: Shaped(tuple(shape), 500 + (config is not None), dtype, layout))
    monkeypatch.setattr(relu2.fp, "run_program", lambda io, d: ran.ran.append([t.address for t in io]))
    return ran


def shard(height=32, width=2048):
    spec = ttnn.ShardSpec(ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(1, 0))]), [height, width], ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.L1, spec)


def test_relu2_of_a_step(calls):
    x = Shaped((1, 1, 3, 4096), 1)
    out, here = relu2.run(x, 16.0, shard=shard())
    ((source, constants, tensors, at, shared),) = calls.built
    assert source == relu2.KERNEL and constants == dict(SHARD=1) and tensors == dict(x=x, out=out, shard=here) and shared == dict(cores=64, columns=128, rows=3)
    assert [a for _, a in at] == [dict(core=i) for i in range(64)] and at[12][0] == (1, 1) and calls.ran == [[1, 500, 501]]
    # More rows: the same program. Without the shard: another
    relu2.run(Shaped((1, 1, 12, 4096), 1), 16.0, shard=shard())
    assert len(calls.built) == 1
    assert relu2.run(x, 16.0).address == 500 and calls.built[1][1] == dict(SHARD=0) and calls.built[1][2]["shard"] is None


def test_relu2_of_a_prompt(calls):
    for rows in (8192, 700, 33):
        out = relu2.run_rows(Shaped((1, 1, rows, 4096), 1), 16.0)
        assert out.shape == (1, 1, rows, 4096)
    ((_, constants, _, at, _),) = calls.built
    assert constants == dict(SHARD=0) and len(at) == 110 and [g[1]["rows"] for g in calls.given] == [8192, 700, 33]
    relu2.run_rows(Shaped((1, 1, 32, 64), 1), 16.0)  # never a core without a tile
    assert len(calls.built[1][3]) == 2


def test_relu2_forms_without_a_kernel(calls):
    x = Shaped((1, 1, 3, 4096), 1)
    for bad, clamp, config in ((x, 0.7, None), (Shaped((1, 1, 3, 4096), 1, ttnn.float32), 16.0, None), (Shaped((1, 1, 3, 4096), 1, layout=RM), 16.0, None),
                               (Shaped((2, 1, 3, 4096), 1), 16.0, None), (Shaped((1, 1, 33, 4096), 1), 16.0, shard()), (x, 16.0, shard(height=64))):
        with pytest.raises(ValueError, match="relu2: there is no kernel for this form"):
            relu2.run(bad, clamp, shard=config)
    assert not calls.built


def test_q_pack(calls):
    for rows in (8192, 4096, 32):
        out = dsa_glue.q_pack(Shaped((1, 1, rows, 2048), 1), 8)
        assert out.shape == (1, 16, rows, 512) and out.layout == RM
    first, short = calls.built
    assert first[0] == dsa_glue.Q_PACK and first[1] == {} and len(first[3]) == 110 and first[4] == dict(cores=110, heads=8, rows=8192)
    assert len(short[3]) == 8 and short[4] == dict(cores=8, heads=8, rows=32)  # a unit is 32 rows of a head
    for x, hq in ((Shaped((1, 1, 32, 2048), 1, ttnn.float32), 8), (Shaped((1, 1, 32, 2048), 1, layout=RM), 8), (Shaped((1, 1, 32, 2048), 1), 4), (Shaped((1, 1, 32, 32 * 256), 1), 32)):
        with pytest.raises(ValueError, match="q_pack: there is no kernel for this form"):
            dsa_glue.q_pack(x, hq)


def test_o_unpack(calls):
    out = Shaped((1, 1, 8192, 2048), 9)
    for r0, rows in ((0, 4096), (4096, 4096), (0, 8192)):
        assert dsa_glue.o_unpack(Shaped((1, 16, rows, 256), 1, layout=RM), out, r0, 8) is out
    ((source, _, _, at, _),) = calls.built
    assert source == dsa_glue.O_UNPACK and len(at) == 110 and [g[1] for g in calls.given] == [dict(cores=110, heads=8, rows=n, start=r // 32) for r, n in ((0, 4096), (4096, 4096), (0, 8192))]
    assert calls.ran == [[1, 9]] * 3
    o = Shaped((1, 16, 4096, 256), 1, layout=RM)
    for bad, to, r0, hq in ((o, out, 16, 8), (o, out, 8160, 8), (o, Shaped((1, 1, 8192, 1024), 9), 0, 8), (Shaped((1, 4, 4096, 256), 1, layout=RM), out, 0, 8), (Shaped((1, 16, 4096, 256), 1), out, 0, 8)):
        with pytest.raises(ValueError, match="o_unpack: there is no kernel for this form"):
            dsa_glue.o_unpack(bad, to, r0, hq)


def test_sources():
    texts = {p: open(p).read() for p in (relu2.KERNEL, dsa_glue.Q_PACK, dsa_glue.O_UNPACK)}
    assert all("#![forbid(unsafe_code)]" in t and "unsafe" not in t.replace("#![forbid(unsafe_code)]", "") for t in texts.values())
    assert f"HEADS: u32 = {dsa_glue.HEADS};" in texts[dsa_glue.Q_PACK] and all(f"HEAD: u32 = {dsa_glue.HEAD};" in texts[p] for p in (dsa_glue.Q_PACK, dsa_glue.O_UNPACK))
    square = open(os.path.join(os.path.dirname(relu2.KERNEL), "../../moe_grouped/kernels/relu_square.rs")).read()
    assert float(re.search(r"LIMIT: f32 = ([\d.]+)", square)[1]) == relu2.LIMIT
