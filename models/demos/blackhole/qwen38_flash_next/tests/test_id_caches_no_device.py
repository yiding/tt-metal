# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the ``id()``-keyed caches outside ``fused/`` (MC2; ``fp.MeshCache``'s rule, MC1).

Each cache is keyed by an object's ``id()``. Its entry holds that object, so the id cannot be reused while the entry
lives, and a value is handed back only to the object that stored it (``is``): a foreign entry under the same id (a
freed object's id reused by a later one) must not be returned."""

from __future__ import annotations

import gc
import weakref
from types import SimpleNamespace


class FakeMesh:
    pass


def test_draft_sampling_history_is_per_mesh_object_no_device(monkeypatch):
    """``mtp_draft_sampling._SHARED_HISTORY``: refcounted per mesh object; a foreign entry under a mesh's id is not
    handed to it or released by it, and the entry keeps its mesh alive until the last release."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import mtp_draft_sampling as mds

    uploads: list[object] = []
    freed: list[object] = []

    def upload(mesh_device, host, dtype, layout=None, memory_config=None):
        tensor = SimpleNamespace(mesh_id=id(mesh_device), n=len(uploads))
        uploads.append(tensor)
        return tensor

    monkeypatch.setattr(mds, "_SHARED_HISTORY", {})
    monkeypatch.setattr(mds, "_upload", upload)
    monkeypatch.setattr(mds.ttnn, "deallocate", freed.append)

    first, second = FakeMesh(), FakeMesh()
    a = mds._acquire_history(first)
    assert mds._acquire_history(first) is a and len(uploads) == 1  # shared, count 2
    b = mds._acquire_history(second)
    assert b is not a and b.mesh_id == id(second)

    mds._SHARED_HISTORY[id(second)] = [first, a, 5]  # another mesh's entry under this mesh's id
    mds._release_history(second)  # not this mesh's: untouched
    assert mds._SHARED_HISTORY[id(second)] == [first, a, 5] and freed == []
    c = mds._acquire_history(second)
    assert c is not a and c.mesh_id == id(second) and mds._SHARED_HISTORY[id(second)] == [second, c, 1]

    mds._release_history(first)
    assert freed == []
    mds._release_history(first)
    assert freed == [a] and id(first) not in mds._SHARED_HISTORY

    held = FakeMesh()
    ref = weakref.ref(held)
    mds._acquire_history(held)
    del held
    gc.collect()
    assert ref() is not None, "the entry must keep its mesh (and so its id) alive"
    mds._release_history(ref())
    gc.collect()
    assert ref() is None


def test_qsa_shared_rows_are_per_mesh_object_no_device(monkeypatch):
    """``Qwen38TTNNQSA._shared_rows``: a row is reused only by the mesh object that built it; a foreign entry under
    the same ``(id(mesh), *key)`` is rebuilt, never handed over, and never evicted (deallocated) by this mesh."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa

    freed: list[object] = []
    monkeypatch.setattr(qsa.Qwen38TTNNQSA, "_shared_rows", {})
    monkeypatch.setattr(qsa.ttnn, "deallocate", freed.append)

    def module(mesh):
        m = object.__new__(qsa.Qwen38TTNNQSA)
        m.mesh_device = mesh
        m._trace_input_retention_active = False
        m._trace_retained_inputs = {}
        return m

    first, second = FakeMesh(), FakeMesh()
    one, two = module(first), module(second)
    built: list[tuple] = []

    def build(name):
        def run():
            built.append(name)
            return SimpleNamespace(name=name)

        return run

    row = one._shared_row(("natural", 7), build(("first", 7)))
    assert one._shared_row(("natural", 7), build(("again",))) is row and built == [("first", 7)]
    other = two._shared_row(("natural", 7), build(("second", 7)))
    assert other is not row and built[-1] == ("second", 7)

    stale = SimpleNamespace(name="stale")
    rows = qsa.Qwen38TTNNQSA._shared_rows
    rows[(id(second), "natural", 9)] = qsa._SharedRow(first, stale, retained=False)  # another mesh's row, this id
    fresh = two._shared_row(("natural", 9), build(("second", 9)))
    assert fresh is not stale and rows[(id(second), "natural", 9)].mesh_device is second

    rows[(id(second), "natural", 11)] = qsa._SharedRow(first, stale, retained=False)
    two._release_shared_rows(keep=0)
    assert stale not in freed and (id(second), "natural", 11) in rows  # not this mesh's to evict
    assert other in freed and fresh in freed and row not in freed

    held = FakeMesh()
    ref = weakref.ref(held)
    module(held)._shared_row(("natural", 1), build(("held",)))
    del held
    gc.collect()
    assert ref() is not None, "a row's entry must keep its mesh (and so its id) alive"


def test_numerics_default_pass_costs_per_runner_object_no_device(monkeypatch):
    """``qwen38_numerics._DEFAULT_PASS_COSTS``: a runner's default pass costs are its own, not a freed runner's at
    the same id."""

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_numerics as qn
    from models.demos.blackhole.qwen38_flash_next.ttnn import ple

    monkeypatch.setattr(ple, "PER_BRANCH_NORM_GAMMA", ple.PER_BRANCH_NORM_GAMMA)
    monkeypatch.setattr(qn, "_DEFAULT_PASS_COSTS", {})
    monkeypatch.setattr(qn, "_log", lambda *a, **k: None)

    runner = SimpleNamespace(pass_costs="own")
    chain = SimpleNamespace(prefill_runner=runner)
    qn._DEFAULT_PASS_COSTS[id(runner)] = (SimpleNamespace(), "stale")  # a freed runner's entry under this id
    qn.apply_fix_set("pad-off", chain)
    assert runner.pass_costs is None
    qn.apply_fix_set("pad-on", chain)
    assert runner.pass_costs == "own"
    assert qn._DEFAULT_PASS_COSTS[id(runner)][0] is runner
