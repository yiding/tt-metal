# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N52 option C, targeted prefill width warm (serving.warm_dsa_widths; q38fn W25's design): each form's whole DSA layer
(and the drafter's DSA) once, at its first width; every other width of the form only through
DSALayer.prefill_select(..., blocks=WARM_BLOCKS) on one projection per form. full=True is today's warm (the whole
layer per (form, width)). The program-set equality of the two is proven on the cards (one open per configuration:
targeted warm, then misses forbidden and the full warm); here: which calls each makes, and that the warm path never
frees a cache or the paged pool's block view."""

import ast
import inspect
from types import SimpleNamespace

import pytest

pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import dsa as DS  # noqa: E402
from models.demos.blackhole.nc95.tt import serving as S  # noqa: E402

COMBOS = {(32, 2048): 0, (128, 2048): 0, (128, 4096): 2048, (128, 8192): 6144, (256, 4096): 2048}


class FakeLayer:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def __call__(self, x, st, pos, masks, parts=False):
        self.log.append((self.name, "whole", x.F, pos.F if hasattr(pos, "F") else None, int(pos)))
        return "out"

    def project(self, x):
        self.log.append((self.name, "project", x.F))
        return ("q", "k", "v", "qi", "ki", "wts")

    def prefill_select(self, q, qi, wts, st, pos, blocks=None):
        self.log.append((self.name, "select", int(pos), blocks))


def _fake_m(log, mtp):
    layer = FakeLayer("dsa", log)
    m = SimpleNamespace(layers={3: {"kind": "dsa", "mixer": layer}}, d=SimpleNamespace(dim=8), mesh=None,
                        masks=SimpleNamespace(clear=lambda: None))
    m.mtp = {"dsa": FakeLayer("mtp", log)} if mtp else None
    return m


@pytest.fixture
def fake_ttnn(monkeypatch):
    freed = []
    ns = SimpleNamespace(from_torch=lambda t, **kw: SimpleNamespace(F=int(t.shape[-2])), deallocate=freed.append,
                         bfloat16=None, TILE_LAYOUT=None, ReplicateTensorToMesh=lambda mesh: None)
    monkeypatch.setattr(S, "ttnn", ns)
    monkeypatch.setattr(S, "PrefillPos", lambda a, F, gran: a)
    monkeypatch.setattr(S.M, "dsa_gran", lambda seg: 2048)
    return freed


@pytest.mark.parametrize("mtp", [False, True])
def test_targeted_runs_each_form_whole_once_and_every_other_width_selected(fake_ttnn, mtp):
    log = []
    m = _fake_m(log, mtp)
    st = {"layers": {3: {}}, "mtp": {}}
    S.warm_dsa_widths(m, st, 8192, COMBOS, mtp)
    targets = ["dsa", "mtp"] if mtp else ["dsa"]
    wholes = [(e[0], e[2], e[4]) for e in log if e[1] == "whole"]
    # the first (smallest) width of each form, whole: the target layer and the drafter's DSA
    assert wholes == [(t, F, a) for F, a in ((32, 0), (128, 0), (256, 2048)) for t in targets]
    sel = sorted((e[0], e[2], e[3]) for e in log if e[1] == "select")
    want = sorted((t, a, S.WARM_BLOCKS) for (F, W), a in COMBOS.items() if (F, W) not in ((32, 2048), (128, 2048),
                                                                                           (256, 4096)) for t in targets)
    assert sel == want and S.WARM_BLOCKS == 1
    # one projection per target per form with more than one width
    assert sorted((e[0], e[2]) for e in log if e[1] == "project") == sorted((t, 128) for t in targets)
    # the projection's outputs are freed (q, qi, wts after the widths; k, v, ki at once)
    assert sorted(x for x in fake_ttnn if isinstance(x, str) and x != "out") == sorted(["q", "k", "v", "qi", "ki", "wts"] * len(targets))


@pytest.mark.parametrize("mtp", [False, True])
def test_full_is_todays_warm(fake_ttnn, mtp):
    log = []
    m = _fake_m(log, mtp)
    S.warm_dsa_widths(m, {"layers": {3: {}}, "mtp": {}}, 8192, COMBOS, mtp, full=True)
    assert [e for e in log if e[1] != "whole"] == []
    assert len(log) == len(COMBOS) * (2 if mtp else 1)


def test_warm_prefill_uses_the_targeted_warm_by_default():
    sig = inspect.signature(S.warm_prefill)
    assert sig.parameters["full_widths"].default is False
    assert "warm_dsa_widths(m, st, seg, combos, mtp, full=full_widths)" in inspect.getsource(S.warm_prefill)


def test_blocks_path_never_frees_a_cache_or_the_pool_view():
    """prefill_select(blocks=...): only the IK slice made in the call is freed, never st["ik"] (the cache) or
    st["ikb"] (N54: the paged pool's block view); the row loop is cut to the first `blocks` row blocks"""
    src = inspect.getsource(DS.DSALayer.prefill_select)
    assert "for r0 in range(0, Tp, rb)[:blocks]:" in src
    assert 'own_ik = IK is not st.get("ik") and IK is not st.get("ikb")' in src
    tree = ast.parse(src.strip() if not src.startswith(" ") else "class _X:\n" + src)
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and getattr(n.func, "attr", None) == "deallocate":
            txt = ast.unparse(n.args[0])
            assert 'st["ik' not in txt and "st.get" not in txt, txt


def test_blocks_none_is_the_served_path():
    sig = inspect.signature(DS.DSALayer.prefill_select)
    assert sig.parameters["blocks"].default is None
    assert range(0, 4096, 1024)[:None] == range(0, 4096, 1024)  # the served loop is unchanged


# ------------------------------------------------------------------------------------------- the card tool's main()
@pytest.mark.parametrize("lanes", [1, 2])
def test_warm_proof_main_runs_for_one_and_two_lanes(lanes, tmp_path, monkeypatch):
    """tools/n52_warm_proof.main() itself (not a copy of its steps; wp job A died in a LaneDriver at 1 lane): the open
    goes through the server's backend with the tool's lane count, the targeted warm runs in the open, today's full
    warm after it, then the prefill sequences on every lane's state; PASS with no new entries"""
    import json
    import sys

    from models.demos.blackhole.nc95.tools import n52_warm_proof as WP
    from models.demos.blackhole.nc95.tools import nc95_vllm as NV
    from models.demos.blackhole.nc95.tt import model as MD
    from models.demos.blackhole.nc95.tt import runtime as R

    calls = []
    mesh = SimpleNamespace(num_program_cache_entries=lambda: 100)
    monkeypatch.setattr(R, "open_mesh", lambda n, trace_region_size=0: mesh)
    monkeypatch.setattr(R, "close_mesh", lambda m: calls.append("close"))
    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(synchronize_device=lambda m: None))

    class FakeM:
        def __init__(self, mesh_, max_ctx, load_mtp, load_head, lanes):
            assert mesh_ is mesh
            self.max_ctx, self.lanes, self.mtp = max_ctx, lanes, None

        def cache_rows(self):
            return self.max_ctx

        def reset_state(self, st):
            st["pos"] = 0

        def prefill(self, toks, st, mtp=False):
            calls.append(("prefill", st["i"], st["pos"], len(toks)))
            st["pos"] = len(toks)

    class FakeBackend:
        def __init__(self, m, lanes_, depth, spec, seg=None, open_serving=True):
            assert lanes_ == lanes and spec and open_serving
            self.states = [{"i": i, "pos": 0} for i in range(lanes_)]
            self.one, self.multi, self.plain = ["spec"] * lanes_, ("multi" if lanes_ > 1 else None), ["plain"]
            S.warm_dsa_widths(m, self.states[0], 8192, {(32, 2048): 0}, False)  # the open's warm (the tool's spy)
            self.serving = {"seg": 8192, "forbidden": True, "programs": 7}

    monkeypatch.setattr(MD, "NC95Device", FakeM)
    monkeypatch.setattr(NV, "NC95DeviceBackend", FakeBackend)
    monkeypatch.setattr(S, "dsa_combos", lambda m, st, seg: {(32, 2048): 0})
    monkeypatch.setattr(S, "warm_dsa_widths", lambda m, st, seg, combos, mtp, full=False: calls.append(("warm", full)))
    tok = tmp_path / "t.json"
    tok.write_text(json.dumps([{"id": "x", "tokens": list(range(9000))}]))
    out = tmp_path / "o.json"
    monkeypatch.setattr(sys, "argv", ["n52_warm_proof", "--max-ctx", "8192", "--lanes", str(lanes), "--tokens",
                                      str(tok), "--seqs", "1000,4000", "300", "--out", str(out)])
    assert WP.main() == 0
    r = json.loads(out.read_text())
    assert r["ok"] and r["targeted"]["full"] is False
    assert [c for c in calls if c[0] == "warm"] == [("warm", False), ("warm", True)]  # targeted in the open, then full
    pf = [c for c in calls if c[0] == "prefill"]
    assert {c[1] for c in pf} == set(range(lanes)) and pf[0][1:] == (0, 0, 1000) and pf[1][1:] == (0, 1000, 4000)
    assert calls[-1] == "close"
