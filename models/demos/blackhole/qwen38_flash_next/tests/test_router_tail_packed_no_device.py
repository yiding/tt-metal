# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``QWEN38_ROUTER_TAIL_PACKED`` (no device): which programs take the packed top-k, that everything else keeps today's
program word for word, and the packed program's cores, buffers and semaphore, standalone and hosted by ``moe_dense``.

Run at each width and for each model: QWEN38_TP=1 / 2 / 4 [QWEN38_MODEL=qwen4-35b-a3b] pytest .../tests/test_router_tail_packed_no_device.py
"""

import re

import pytest

import ttnn
from models.demos.blackhole.qwen38_flash_next.tests import test_fused_plans_no_device as plans
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_read, moe_dense
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import router_tail as rt

BF16, FP32 = ttnn.bfloat16, ttnn.float32
SERVED = rt.TOPK_FIRST and (rt.EXPERTS, rt.TOP_K) == (rt.PACKED_EXPERTS, rt.PACKED_TOP_K)  # q38fn, on bf16 logits
served_only = pytest.mark.skipif(not SERVED, reason="the packed form is written for the first model's router")
ROWS = (1, 2, 5, 10, 17, 32)
NOC = {(x, y): (x + 1, y + 2) for x in range(plans.GRID[0]) for y in range(plans.GRID[1])}
SHARD = (4, [v for x in range(rt.WIDTH_TILES // 4) for v in NOC[(x, 0)]])  # 4 tiles on each core of row 0
PLAN = moe_dense.DensePlan(
    ttnn.CoreRange(ttnn.CoreCoord(8, 4), ttnn.CoreCoord(11, 8)),
    ttnn.CoreRange(ttnn.CoreCoord(0, 5), ttnn.CoreCoord(3, 8)),
    (1, 7, 4, 10),
    ttnn.CoreRange(ttnn.CoreCoord(4, 5), ttnn.CoreCoord(7, 6)),
)


@pytest.fixture(autouse=True)
def fake_device(monkeypatch):
    monkeypatch.setattr(fp, "tensor_accessor_args", plans.fake_accessor_args)
    monkeypatch.setattr(gr_read, "noc_map", lambda mesh: NOC)


def built(monkeypatch, switch, *, user=rt.NAME, rows=5, dtype=BF16, sharded=True, top_k=rt.TOP_K):
    """The descriptor ``user`` would launch."""

    if switch is None:
        monkeypatch.delenv(rt.PACKED_ENV, raising=False)
    else:
        monkeypatch.setenv(rt.PACKED_ENV, switch)
    monkeypatch.setattr(rt, "logits_shards", lambda logits: SHARD if sharded else None)
    h = plans.Harness(plans.FakeMesh(), 0)
    tail = dict(
        logits=h.t((1, 1, rows, rt.EXPERTS), dtype),
        index_template=h.t((1, 1, 32, rt.EXPERTS), ttnn.uint32),
        scores=h.rm((1, 1, rows, top_k)),
        indices=h.rm((1, 1, rows, top_k), ttnn.uint16),
    )
    if user == rt.NAME:
        return rt.router_tail_program(*tail.values(), rows=rows, top_k=top_k, rectangle=PLAN.topk)
    se, hidden = moe_dense.se, moe_dense.HIDDEN
    return moe_dense.moe_dense_program(
        **tail,
        gate_up_scalar_ws=h.t((1, 1, rows, se.CAT_WIDTH)),
        sigmoid=h.t((1, 1, 32, 32)),
        down=h.t((1, 1, se.LOCAL_INTERMEDIATE, hidden), ttnn.bfloat8_b, banks=range(8)),
        partial=h.t((1, 1, rows, hidden)),
        full_hidden=h.t((1, 1, rows, hidden)),
        sparse_rows=h.rm((1, 1, rows, hidden)),
        rows=rows,
        top_k=top_k,
        plan=PLAN,
        fidelity=ttnn.MathFidelity.HiFi2,
    )


def words(*args, **kwargs):
    return fp.describe(built(*args, **kwargs))


def is_packed(descriptor):
    return any("packed_" in kernel.kernel_source for kernel in descriptor.kernels)


def test_switch_values(monkeypatch):
    monkeypatch.delenv(rt.PACKED_ENV, raising=False)
    both = ("router_tail", "moe_dense")
    assert rt.packed_users_from_env() == both  # on by default
    for value, users in (("", both), ("0", ()), ("1", both), ("router_tail", both[:1])):
        monkeypatch.setenv(rt.PACKED_ENV, value)
        assert rt.packed_users_from_env() == users
    monkeypatch.setenv(rt.PACKED_ENV, "yes")
    with pytest.raises(ValueError):
        rt.packed_users_from_env()


@pytest.mark.parametrize("user", [rt.NAME, moe_dense.NAME])
def test_where_the_packed_form_serves(monkeypatch, user):
    for rows in ROWS:
        for sharded in (True, False):
            for switch in ("1", "router_tail"):
                case = dict(user=user, rows=rows, sharded=sharded)
                wanted = SERVED and (user == rt.NAME or switch == "1")
                assert is_packed(built(monkeypatch, switch, **case)) == wanted, (switch, case)
                if not wanted:
                    assert words(monkeypatch, switch, **case) == words(monkeypatch, "0", **case), (switch, case)
                assert words(monkeypatch, "1", **case) == words(monkeypatch, None, **case)
                # fp32 logits (the second model's) keep today's program
                case["dtype"] = FP32
                assert words(monkeypatch, switch, **case) == words(monkeypatch, "0", **case), (switch, case)


@pytest.mark.parametrize("change", [dict(TOPK_FIRST=False), dict(LEAVES=2), dict(LEAVES=1)])
def test_other_trees_keep_their_program(monkeypatch, change):
    for name, value in change.items():
        monkeypatch.setattr(rt, name, value)
    assert not is_packed(built(monkeypatch, "1"))
    assert words(monkeypatch, "1") == words(monkeypatch, "0")


def test_another_top_k_keeps_its_program(monkeypatch):
    other = rt.TOP_K - 1 if SERVED else rt.PACKED_TOP_K
    if other == rt.TOP_K:
        pytest.skip("the model's own top_k")
    assert not is_packed(built(monkeypatch, "1", top_k=other))


def cells(ranges):
    return {
        (x, y) for r in ranges.ranges() for x in range(r.start.x, r.end.x + 1) for y in range(r.start.y, r.end.y + 1)
    }


@served_only
@pytest.mark.parametrize("sharded", [True, False])
@pytest.mark.parametrize("rows", ROWS)
def test_program(monkeypatch, rows, sharded):
    old, new = (built(monkeypatch, s, rows=rows, sharded=sharded) for s in ("0", "1"))
    lanes = rt.lanes_plan(rows)
    cores = {(8 + lane, 4 + leaf) for lane in range(len(lanes)) for leaf in range(4)}
    assert [k.kernel_source.rsplit("/", 1)[1] for k in new.kernels] == [
        f"packed_{name}.cpp" for name in ("reader", "writer", "compute")
    ]
    for ranges in [o.core_ranges for d in (old, new) for o in (*d.kernels, *d.cbs, *d.semaphores)]:
        assert cells(ranges) == cores  # today's cores, and every buffer on all of them (cb_others: one address)
    reader, writer, compute = (dict(k[6]) for k in fp.describe(new)[0])
    for lane, (_pass, tokens) in enumerate(lanes):
        for leaf in range(4):
            core = (8 + lane, 4 + leaf)
            role, shard = (leaf * 4, tokens, leaf), (SHARD[0], *SHARD[1]) if sharded else ()
            assert compute[core] == role
            assert reader[core][2:] == (*role, *shard)
            assert writer[core][2:] == (*role, *NOC[(8 + lane, 4)], *shard)
    # 48 KB of buffers in place of 370; the tile with two consumers has two numbers
    indices = sorted(f.buffer_index for cb in new.cbs for f in cb.format_descriptors)
    assert indices == list(range(8)) and sum(cb.total_size for cb in new.cbs) == 48 * 1024
    assert sum(cb.total_size for cb in old.cbs) > 300 * 1024
    assert [len(cb.format_descriptors) for cb in new.cbs] == [1, 1, 1, 1, 2, 1, 1]


@served_only
@pytest.mark.parametrize("rows", ROWS)
def test_hosted_by_moe_dense(monkeypatch, rows):
    """The top-k group is the standalone packed program, and the other groups are untouched."""

    old, new = (words(monkeypatch, s, user=moe_dense.NAME, rows=rows) for s in ("0", "1"))
    alone_old, alone_new = (words(monkeypatch, s, rows=rows) for s in ("0", "1"))
    for part in range(3):  # kernels, buffers, semaphores
        own = len(alone_new[part])
        assert new[part][own:] == old[part][len(alone_old[part]) :]
        if part:
            assert new[part][:own] == alone_new[part]
        else:  # all but the runtime args, whose addresses are the same here
            assert [k[:9] for k in new[0][:own]] == [k[:9] for k in alone_new[0]]
    ids = [s[0] for s in new[2]]
    assert len(set(ids)) == len(ids)


def _code(text):
    return re.sub(r"\s+", "", re.sub(r"//[^\n]*|/\*.*?\*/", "", text, flags=re.S)).replace("sfpi::", "")


def test_division_is_the_llk_division():
    """packed_sfpu.h's div is the fp32 branch of the LLK's calculate_sfpu_binary_div, on values in registers."""

    llk = (fp.REPO_ROOT / "tt_metal/hw/ckernels/blackhole/metal/llk_api/llk_sfpu/ckernel_sfpu_binary.h").read_text()
    body = llk[llk.index("inline void calculate_sfpu_binary_div(") :]
    body = body[body.index("if constexpr (is_fp32_dest_acc_en) {") : body.index("} else {")]
    body = _code(body.split("{", 1)[1]).replace("sfpu_reciprocal_iter", "ckernel::sfpu::sfpu_reciprocal_iter")
    body = body.replace("result=setexp(q,half)", "vFloatresult=setexp(q,half)")
    ours = _code((fp.REPO_ROOT / fp.kernel_source(rt.NAME, "packed_sfpu.h")).read_text())
    assert len(body) > 400 and body in ours, "the LLK's division changed: re-derive packed_sfpu.h"
