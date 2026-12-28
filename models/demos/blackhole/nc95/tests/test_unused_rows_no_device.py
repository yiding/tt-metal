# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Rubbish in rows that nobody reads (tools/unused_rows.py), without a card: what is planted when, what the check notices, and that nothing of it
is on in the served code."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tools import unused_rows as U  # noqa: E402
from models.demos.blackhole.nc95.tools import unused_rows_check as C  # noqa: E402
from models.demos.blackhole.nc95.tools import unused_rows_time as T  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import experts_idx as XI, l1_fill, moe_grouped as MG  # noqa: E402


@pytest.fixture
def log(monkeypatch):
    log = []
    monkeypatch.setattr(MG, "gemm", lambda *a, pass_index, clamp: log.append(("gemm", pass_index)))
    monkeypatch.setattr(MG, "combine", lambda *a, pass_index: log.append(("combine", pass_index)))
    monkeypatch.setattr(XI, "run", lambda lat: log.append("experts") or "out")
    monkeypatch.setattr(XI.rust, "program", lambda size: SimpleNamespace(cbs=[SimpleNamespace(total_size=size)]))
    monkeypatch.setattr(l1_fill, "fill", lambda mesh, n, pattern: log.append(("l1", n, pattern)))
    monkeypatch.setattr(U.UnusedRows, "launch", lambda self, name, tensors, constants, shared, cores: log.append((name, shared)))
    monkeypatch.setattr(U.UnusedRows, "fill", lambda self, x: log.append("fill") or self.stats.update({"sorted fills": self.stats["sorted fills"] + 1}))
    return log


def call():
    d = SimpleNamespace(geo=SimpleNamespace(max_passes=2, cap_rows=8512, tokens=40))
    for k in range(2):
        MG.gemm("lat", d, "rl", "w1", "w2", "sorted", pass_index=k, clamp=16.0)
        MG.combine("sorted", d, "out", pass_index=k)
    return XI.run(SimpleNamespace(device=lambda: "mesh"))


def test_served_code_plants_nothing_and_writes_no_zeros():
    assert (MG.rust.REST, XI.rust.REST) == (0, 0)


def test_what_is_planted_when(log):
    before = MG.gemm, MG.combine, XI.run, XI.rust.program
    plant = U.UnusedRows(float("nan"), leak=True, rest=(1, 2)).install()
    assert (MG.rust.REST, XI.rust.REST) == (1, 6)
    assert call() == "out"
    assert log == ["fill", ("gemm", 0), ("combine", 0), ("gemm", 1), ("combine", 1), ("rows_leak", {"page": 8511, "row": 39}), ("l1", U.L1_BYTES, 0x7FC00000), "experts"]
    assert plant.stats["sorted fills"] == plant.stats["buffer fills"] == plant.stats["sorted leaks"] == 1
    XI.rust.program(1000)
    assert plant.stats["largest buffers"] == 1000
    with pytest.raises(RuntimeError):  # then the fill wouldn't reach all of the buffers
        XI.rust.program(U.L1_BYTES + 1)
    plant.remove()
    assert before == (MG.gemm, MG.combine, XI.run, XI.rust.program) and (MG.rust.REST, XI.rust.REST) == (0, 0)


def test_one_place_or_no_rubbish(log):
    for plant, want in ((U.UnusedRows(3e38, ("buffers",), True), ["l1", "experts"]), (U.UnusedRows(None, ("sorted",), True), ["rows_leak", "experts"]), (U.UnusedRows(None), ["experts"])):
        del log[:]
        plant.install()
        rest = XI.rust.REST
        call()
        plant.remove()
        assert [x[0] if isinstance(x, tuple) else x for x in log if x[0] not in ("gemm", "combine")] == want
        assert rest == (4 if want[0] == "l1" else 0)


def test_what_the_check_notices():
    base, tail = np.zeros((4, 768), np.int32), np.full((2, 768), 0x7FC00000)
    one, two = base.copy(), base.copy()
    one[3], two[2:] = 5, 5
    assert C.judge("nan", base, base, tail) is None and C.judge("read", base, base, tail * 0) is None
    assert C.judge("nan", base, one, tail) and C.judge("nan", base, base, tail * 0) and C.judge("nan", base, base, tail[:0])
    assert C.judge("read nan", base, one, tail) is None and C.judge("read nan", base, base, tail) and C.judge("read nan", base, two, tail)
    for name in ("zeroed", "zeroed read nan"):
        assert C.judge(name, base, base, tail * 0) is None and C.judge(name, base, base, tail) and C.judge(name, base, one, tail * 0)


def test_the_cost_is_against_todays_mean():
    us = {"today": [100.0, 99, 101], "zeros": [103.0, 1, 1], "again": [101.0, 1, 1]}
    assert T.summary(us) == {"today": 100.5, "noise": 1.0, "zeros": 2.5}
