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

    def prefill_select(self, q, qi, wts, st, pos, blocks=None, warm_rb=None):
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
            self.masks = SimpleNamespace(clear=lambda: None)
            emb = SimpleNamespace(resident=True)
            emb.release = lambda: (calls.append("release"), setattr(emb, "resident", False))
            emb.upload = lambda: (calls.append("upload"), setattr(emb, "resident", True))
            self.emb_dev = emb  # the open released / placed it; resident when the tool starts (not kept: released)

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
    monkeypatch.setattr(MD, "LANE_MAX_CTX", MD.LANE_MAX_CTX)  # --lift-lane-cap (not passed here) must not leak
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
    # the full warm with the table released (as the open's warm; wp3 D ran out of DRAM with it resident), then back
    seq = [c if isinstance(c, str) else c[0] for c in calls]
    i = seq.index("release")
    assert seq[i:i + 3] == ["release", "warm", "upload"] and seq.index("prefill") > i + 2 and r["table_released_for_warm"]
    pf = [c for c in calls if c[0] == "prefill"]
    assert {c[1] for c in pf} == set(range(lanes)) and pf[0][1:] == (0, 0, 1000) and pf[1][1:] == (0, 1000, 4000)
    assert calls[-1] == "close"


# ------------------------------------------------------------- the program set: targeted vs full (wp D, 12-25)
class _T:
    """a fake device tensor: shape, layout, dtype (what the op keys below read)"""

    def __init__(self, shape, layout="TILE", dtype="bf16"):
        self.shape, self.padded_shape, self.layout, self.dtype = tuple(shape), tuple(shape), layout, dtype

    def update_tensor_topology(self, t):
        pass

    def tensor_topology(self):
        return None


def _keyed_ttnn(progs):
    """ttnn for tt/dsa.py whose ops add their program-cache key (as the op's compute_program_hash) to `progs`:
    slice keys on start / end + the input's shape / layout / dtype (slice_device_operation.cpp); indexer_score_dsa
    without chunk_start_idx; topk_large_indices without the valid_length value; sparse_sdpa without kv_valid_rows"""
    sh = lambda t: (t.shape, t.layout, t.dtype)  # noqa: E731

    def slice_(t, s, e):
        progs.add(("slice", tuple(s), tuple(e)) + sh(t))
        return _T([b - a for a, b in zip(s, e)], t.layout, t.dtype)

    def permute(t, p):
        progs.add(("permute", tuple(p)) + sh(t))
        return _T([t.shape[i] for i in p], t.layout, t.dtype)

    def reshape(t, s):
        progs.add(("reshape", tuple(s)) + sh(t))
        return _T(s, t.layout, t.dtype)

    def pad(t, p, v):
        progs.add(("pad", tuple(map(tuple, p))) + sh(t))
        return _T([d + a + b for d, (a, b) in zip(t.shape, p)], t.layout, t.dtype)

    def score(qib, IK, wb, chunk_start_idx, compute_kernel_config=None, seq_shard_axes=None, **pg):
        progs.add(("score", sh(qib), sh(IK), sh(wb), "page_table" in pg))
        W = pg.get("paged_user_rows") or IK.shape[-2]
        return _T((1, 1, qib.shape[-2], W))

    def topk(sc, k, valid_length=None, **kw):
        progs.add(("topk", sh(sc), k, tuple(sorted(kw.items()))))
        return _T((1, 1, sc.shape[-2], k), "RM", "u32")

    def sdpa(qb, kv, idx, hd, kv_l1_stage_rows=None, kv_valid_rows=None, **kw):
        progs.add(("sdpa", sh(qb), sh(idx), kv_l1_stage_rows))
        return _T((1, 16, qb.shape[-2], 256), "RM")

    return SimpleNamespace(
        slice=slice_, permute=permute, reshape=reshape, pad=pad, deallocate=lambda t: None,
        ROW_MAJOR_LAYOUT="RM", TILE_LAYOUT="TILE", bfloat16="bf16", uint32="u32",
        experimental=SimpleNamespace(indexer_score_dsa=score, topk_large_indices=topk),
        transformer=SimpleNamespace(sparse_sdpa=sdpa, SparseKVFormat=SimpleNamespace(BF16="bf16")),
        to_layout=lambda t, layout: _T(t.shape, layout, t.dtype), concat=lambda ts, dim: ts[0],
        from_torch=lambda t, **kw: _T(tuple(t.shape)), ReplicateTensorToMesh=lambda mesh: None)


def _real_layer(progs, pool):
    """DSALayer with nc95's per-card dims; prefill_select is the real one, project / _sparse_inputs are keyed fakes"""
    L = DS.DSALayer.__new__(DS.DSALayer)
    L.Hq, L.hd, L.ihd, L.ih, L.topk = 8, 256, 128, 4, 2048
    L.ops = SimpleNamespace(bf16=lambda t: t, mesh=SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=13, y=10)))
    L._prefill_cks = lambda: (None, None)

    def project(x):
        F = x.shape[-2]
        progs.add(("project", F))
        return (_T((1, 1, F, 8 * 256)), _T((1, 1, F, 256)), _T((1, 1, F, 256)), _T((1, 1, F, 512)),
                _T((1, 1, F, 128)), _T((1, 1, F, 4)))

    def sparse_inputs(q, st, W, Tp):
        progs.add(("kv_pack", None if "kvp" in st else W))  # the persistent packed cache when kvp (no W)
        progs.add(("q_pack", Tp))
        return _T((1, 1, W, 512), "RM"), _T((1, 16, Tp, 512), "RM")

    def call(x, st, pos, masks, parts=False):  # the int-position select path of DSALayer.__call__ (PREFILL_SELECT 2)
        q, k, v, qi, ki, wts = project(x)
        progs.add(("write_cache", x.shape[-2]))
        o = L.prefill_select(q, qi, wts, st, pos)
        progs.add(("wo", x.shape[-2]))
        return o

    L.project, L._sparse_inputs = project, sparse_inputs
    return L, call


def _program_set(monkeypatch, max_ctx, pool, full):
    from models.demos.blackhole.nc95.tt import fused as FU
    from models.demos.blackhole.nc95.tt.fused import dsa_glue, page_rows

    progs = set()
    fk = _keyed_ttnn(progs)
    monkeypatch.setattr(DS, "ttnn", fk)
    monkeypatch.setattr(S, "ttnn", SimpleNamespace(from_torch=fk.from_torch, deallocate=fk.deallocate,
                                                   bfloat16="bf16", TILE_LAYOUT="TILE",
                                                   ReplicateTensorToMesh=fk.ReplicateTensorToMesh))
    monkeypatch.setattr(DS, "PREFILL_SELECT", 2)
    monkeypatch.setattr(DS, "GLUE", True)
    monkeypatch.setattr(FU, "allocate", lambda shape, dtype, layout, mesh: _T(shape, "TILE"))
    monkeypatch.setattr(dsa_glue, "o_unpack", lambda o, out, r0, hq: progs.add(("o_unpack", o.shape, hq)))  # r0: rt arg
    monkeypatch.setattr(page_rows, "translate", lambda idx, pv: progs.add(("translate", idx.shape)) or idx)
    L, call = _real_layer(progs, pool)
    if pool:
        pv = SimpleNamespace(rows=max_ctx, table=_T((1, 64), "RM", "u32"), bs=2048, lane=0,
                             pool=SimpleNamespace(row=lambda lane, r: r))
        ls = {"pv": pv, "ikb": _T((1, 1, 2048, 128)), "kvp": _T((1, 1, max_ctx, 512), "RM")}
    else:
        ls = {"ik": _T((1, 1, max_ctx, 128)), "kvp": _T((1, 1, max_ctx, 512), "RM")}
    layer = SimpleNamespace(smax=L.smax, topk=2048)
    m = SimpleNamespace(layers={3: {"kind": "dsa", "mixer": layer}}, d=SimpleNamespace(dim=8), mesh=None,
                        masks=SimpleNamespace(clear=lambda: None), mtp=None, cache_rows=lambda: max_ctx)
    st = {"layers": {3: ls}}
    combos = S.dsa_combos(m, st, 8192)
    m.layers[3]["mixer"] = type("Mixer", (), {"__call__": staticmethod(call), "project": staticmethod(L.project),
                                              "prefill_select": staticmethod(L.prefill_select)})()
    S.warm_dsa_widths(m, st, 8192, combos, False, full=full)
    return progs, combos


@pytest.mark.parametrize("pool", [False, True])
@pytest.mark.parametrize("max_ctx", [262144, 131072])  # 262k x 1, 131k x 2 (a lane's rows)
def test_targeted_warm_makes_the_full_warms_program_set(monkeypatch, max_ctx, pool):
    """wp D (12-25): the targeted warm ran prefill_select's first row block only, but SliceDeviceOperation keys on
    slice_start / slice_end (slice_device_operation.cpp:466-468), so the qi / wts / qh row slices of the other blocks
    were never built. Here the real prefill_select runs under ops that key as the device ops do; the targeted warm's
    program set must equal the full warm's (every width of every form, the paged pool on and off)."""
    full, combos = _program_set(monkeypatch, max_ctx, pool, True)
    targeted, _ = _program_set(monkeypatch, max_ctx, pool, False)
    assert len(combos) > 20 and any(k[0] == "slice" and k[1][2] > 0 for k in full)  # row blocks past r0 = 0 exist
    assert full - targeted == set(), sorted(full - targeted)[:5]
    assert targeted == full


def test_warm_proof_gaps_lists_every_combo_with_a_miss(monkeypatch):
    """tools/n52_warm_proof.gaps: per (form, width) with misses forbidden; each missing combo records its op and is
    filled with misses allowed; the whole full warm again then has no miss"""
    import sys

    from models.demos.blackhole.nc95.tools import n52_warm_proof as WP

    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(synchronize_device=lambda m: None))
    cache, allowed = {"n": 0, "have": set()}, [False]
    lack = {(128, 4096): "SliceDeviceOperation", (256, 8192): "SliceDeviceOperation", (512, 8192): "PadDeviceOperation"}
    mesh = SimpleNamespace(set_program_cache_misses_allowed=lambda v: allowed.__setitem__(0, v))

    def wd(m, st, seg, combos, mtp, full=False):
        assert full
        for c in combos:
            if c in lack and c not in cache["have"]:
                if not allowed[0]:
                    raise RuntimeError(f'TT_THROW\ninfo:\nDevice operation "{lack[c]}": program cache miss '
                                       'occurred, but cache misses are forbidden')
                cache["have"].add(c)
                cache["n"] += 3

    m = SimpleNamespace(masks=SimpleNamespace(clear=lambda: None), reset_state=lambda st: None)
    combos = {(32, 2048): 0, (128, 4096): 2048, (256, 8192): 6144, (512, 8192): 6144, (512, 2048): 0}
    g = WP.gaps(m, mesh, wd, {}, 8192, combos, False, lambda: cache["n"])
    assert [(r["F"], r["W"], r["op"], r["new_entries"]) for r in g["rows"]] == [
        (128, 4096, "SliceDeviceOperation", 3), (256, 8192, "SliceDeviceOperation", 3), (512, 8192, "PadDeviceOperation", 3)]
    s = g["summary"]
    assert s["combos_missing"] == 3 and s["new_entries"] == 9 and s["first_miss_ops"] == {"SliceDeviceOperation": 2,
                                                                                         "PadDeviceOperation": 1}
    assert s["full_again_new_entries"] == 0 and s["full_again_error"] is None and allowed[0] is False


def test_warm_proof_gaps_stops_at_a_failure_that_is_not_a_miss(monkeypatch):
    """wp3 D (12-25): an out-of-memory in the per-combo warm is no gap: recorded as other_error, the listing stops"""
    import sys

    from models.demos.blackhole.nc95.tools import n52_warm_proof as WP

    monkeypatch.setitem(sys.modules, "ttnn", SimpleNamespace(synchronize_device=lambda m: None))
    ran = []

    def wd(m, st, seg, combos, mtp, full=False):
        ran.append(sorted(combos))
        if (128, 4096) in combos:
            raise RuntimeError("TT_FATAL bank_manager.cpp:396 Out of Memory: Not enough space to allocate")

    mesh = SimpleNamespace(set_program_cache_misses_allowed=lambda v: None)
    m = SimpleNamespace(masks=SimpleNamespace(clear=lambda: None), reset_state=lambda st: None)
    combos = {(32, 2048): 0, (128, 4096): 2048, (256, 8192): 6144}
    g = WP.gaps(m, mesh, wd, {}, 8192, combos, False, lambda: 0)
    s = g["summary"]
    assert s["combos_missing"] == 0 and "Out of Memory" in s["other_error"] and s["first_miss_ops"] == {}
    assert ran[:2] == [[(32, 2048)], [(128, 4096)]] and [(256, 8192)] not in ran[:3]  # stopped after the failure
