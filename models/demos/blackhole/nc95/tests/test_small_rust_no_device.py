# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the small kernels in Rust (tt/fused/small_rust.py): the switch, what each call gives the kernels, which forms stay
with C++, and when a program is used again. The kernels themselves: tools/small_rust_check.py, on the simulator or a card."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tests.test_sample_rust_no_device import Tensor, library  # noqa: E402,F401
from models.demos.blackhole.nc95.tt.fused import kv_write, small_rust  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.kv_write import rust as kv  # noqa: E402
from models.demos.blackhole.nc95.tt.fused.sparse_attend import rust as attend  # noqa: E402

NONE = kv.NONE


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(small_rust, "RAN", {n: {"rust": 0, "cpp": 0, "cpp_because": {}} for n in small_rust.PARTS})
    monkeypatch.delenv(small_rust.SWITCH, raising=False)


@pytest.fixture
def small(library, monkeypatch):  # noqa: F811
    monkeypatch.setattr(small_rust, "helper", lambda: library)
    return library


def test_the_switch(monkeypatch):
    assert small_rust.wanted() == () and not small_rust.select("kv")
    for v, parts in (("0", ()), ("1", small_rust.PARTS), ("kv", ("kv",)), ("attend,kv", ("attend", "kv"))):
        monkeypatch.setenv(small_rust.SWITCH, v)
        assert small_rust.wanted() == parts and small_rust.select("kv") == bool(parts)
    assert not small_rust.select("kv", "a form") and small_rust.RAN["kv"] == {"rust": 3, "cpp": 3, "cpp_because": {"a form": 1}}
    for v in ("", "yes", "kv,", "attend kv"):
        monkeypatch.setenv(small_rust.SWITCH, v)
        with pytest.raises(ValueError, match=small_rust.SWITCH):
            small_rust.select("kv")


def test_nothing_needs_the_toolchain_with_the_switch_off():
    code = ("import sys; from models.demos.blackhole.nc95.tt.fused import kv_write, small_rust, sparse_attend\n"
            "assert not small_rust.select('kv') and 'ttnn_rust' not in sys.modules")
    env = {k: v for k, v in os.environ.items() if k not in ("TT_METAL_RUST_TOOLCHAIN", small_rust.SWITCH)}
    subprocess.run([sys.executable, "-c", code], env=env, check=True)


def test_attend_is_one_program_for_any_calls(small):
    q, outs = Tensor((1, 1, 6, 1024), 8), [Tensor((1, 32, 3, 512), 16 * i) for i in range(1, 5)]
    attend.q_rows(q, outs[:2], [3, 3], 4)
    source, constants, tensors, at, shared = small.built[0]
    assert source == attend.Q_ROWS and constants == {} and tensors == dict(q=q, outs=[*outs[:2], None, None])
    assert at == [((h, 0), {"head": h}) for h in range(4)] and shared == dict(heads=4, rows=[3, 3, 0, 0])
    # A program is kept under the layouts: as one tensor is a list of one, the library's stand-in has another number of them for another number of calls
    attend.q_rows(q, outs[2:], [1, 6], 4)
    assert len(small.built) == 1
    attend.o_rows([Tensor((1, 32, 3, 256), 5)], q, [3], 4)
    assert small.built[1][0] == attend.O_ROWS and small.built[1][4] == dict(rows=[3, 0, 0, 0])
    for tensors, rows in ((outs, [6, 6, 6, 6]), (outs[:1], [0]), (outs[:2], [3]), (outs + outs[:1], [1] * 5)):
        with pytest.raises(ValueError, match="calls of"):
            attend.q_rows(q, tensors, rows, 4)


def lanes_of(count, *, rows=3, small_rows=2048, paged=True):
    """as dsa._write_pairs makes them"""
    k, v, ki = (Tensor((1, 1, count * rows, w), i) for i, w in ((1, 256), (2, 256), (3, 128)))
    table, ik, kvp = Tensor((1, 1, 32, 128), 4), Tensor((1, 1, 1 << 19, 128), 5), Tensor((1, 1, 1 << 19, 512), 6)
    lanes = []
    for l in range(count):
        pv = SimpleNamespace(table=table, lane=l, lbs=11, rows=262144)
        more = (pv,) if paged else ()
        if not paged:
            ik, kvp = Tensor((1, 1, 131072, 128), 50 + l), Tensor((1, 1, 131072, 512), 60 + l)
        lanes.append(([(k, Tensor((1, 1, small_rows, 256), 10 + l)), (v, Tensor((1, 1, small_rows, 256), 20 + l)), (ki, ik, *((None, pv) if paged else ())),
                       (v, kvp, 0, *more), (k, kvp, 512, *more)], Tensor((1,), 30 + l), l * rows))
    return lanes, (k, v, ki)


@pytest.mark.parametrize("paged", [True, False])
def test_kv_form_of_the_servers_lanes(paged):
    lanes, (k, v, ki) = lanes_of(4, paged=paged)
    tensors, shared = kv.form(lanes, 3)
    assert tensors["inputs"] == [k, v, ki] and [t.address for t in tensors["position"]] == [30, 31, 32, 33]
    ik = [5] * 4 if paged else [50, 51, 52, 53]
    assert [t.address for t in tensors["caches"]] == [a for l in range(4) for a in (10 + l, 20 + l, ik[l])]
    assert [t.address for t in tensors["packed"]] == ([6] * 4 if paged else [60, 61, 62, 63]) and (tensors["table"] is not None) == paged
    # k is the second half of a packed row, v the first one, in numbers; the small caches have no page table
    assert shared["column"] == [256, 0, NONE] and shared["first"] == [0, 3, 6, 9] and shared["rows"] == 3 and shared["lanes"] == 4 and shared["inputs"] == 3
    assert shared["limit"] == [2048, 2048, 262144 if paged else 131072] * 4 and shared["paged"] == (0b100100100100 if paged else 0) and shared["pages"] == paged
    assert (shared["entry"], shared["shift"]) == (([0, 1, 2, 3], 11) if paged else ([0] * 4, 0))


def test_kv_form_without_a_packed_cache():
    (pairs, pos, _), = lanes_of(1, paged=False)[0]
    tensors, shared = kv.form([(pairs[:3], pos, 0)], 3)
    assert tensors["packed"] == [None] * 4 and shared["column"] == [NONE] * 3 and shared["limit"][3:] == [0] * 9 and tensors["caches"][3:] == [None] * 9


def test_kv_forms_that_stay_with_cpp(small, monkeypatch):
    lanes, _ = lanes_of(4)
    other = Tensor((1, 1, 32, 128), 99)
    assert kv.form(lanes + lanes[:1], 3) == "5 lanes"
    pairs, pos, row0 = lanes[1]
    assert kv.form([lanes[0], ([(other, pairs[0][1]), *pairs[1:]], pos, row0)], 3) == "other inputs"
    assert kv.form([lanes[0], (pairs[:3], pos, row0)], 3) == "lanes of different forms"
    assert kv.form([([*pairs, pairs[3]], pos, row0)], 3) == "two packed caches for an input"
    assert kv.form([(pairs[:2] + pairs[3:] + [(other, pairs[3][1], 0)], pos, row0)], 3) == "an input without a cache"
    two = SimpleNamespace(table=other, lane=1, lbs=11, rows=262144)
    assert kv.form([lanes[0], ([*pairs[:2], (pairs[2][0], pairs[2][1], None, two), *((x, c, n, two) for x, c, n, _ in pairs[3:])], pos, row0)], 3) == "two page tables"
    with pytest.raises(ValueError, match="rows 9 to 12"):
        kv.form([(lanes[3][0], lanes[3][1], 9)], 4)


def test_kv_runs_all_lanes_in_one_program(small, monkeypatch):
    monkeypatch.setenv(small_rust.SWITCH, "kv")
    ran = []
    monkeypatch.setattr(kv_write.fp, "run_program", lambda io, d: ran.append((io, d)) or io[-1])
    lanes, _ = lanes_of(4)
    last = kv_write.run_lanes(lanes, 3)
    ((source, constants, _, at, shared),) = small.built
    assert source == kv.KERNEL and constants == dict(TABLE=128) and len(ran) == 1 and last.address == 23
    # 20 tiles of each lane, two for each core
    assert [a for _, a in at] == [dict(core=i) for i in range(40)] and len({c for c, _ in at}) == 40
    assert sorted(t.address for t in ran[0][0]) == sorted([1, 2, 3, 4, 5, 6, *(10 * i + l for i in (1, 2, 3) for l in range(4))])
    # Another number of rows is the same program, another number of lanes isn't
    kv_write.run_lanes(lanes_of(4, rows=1)[0], 1)
    assert len(small.built) == 1
    kv_write.run_lanes(lanes_of(2)[0], 3)
    assert len(small.built) == 2 and len(small.built[1][3]) == 20
    assert small_rust.RAN["kv"] == {"rust": 3, "cpp": 0, "cpp_because": {}}
