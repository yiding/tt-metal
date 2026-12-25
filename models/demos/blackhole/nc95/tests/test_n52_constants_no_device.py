# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N52: the lazily made device constants are made at serving open (NC95Device.make_constants), before the prefill
warm and its fit check, so the first served prompt allocates nothing that outlives it (except st["h_last"]).

The device-side catch-all (a served cycle leaves no new DRAM block but h_last, B=1 and B=2) is
tools/n52_lazy_constants_check.py; these tests pin the host side: what make_constants covers, its place in
open_serving, and a scan of tt/ for lazy caches, each of which must be made at open or hold no device buffer."""

import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

ttnn = pytest.importorskip("ttnn")

from models.demos.blackhole.nc95.tt import model as M  # noqa: E402
from models.demos.blackhole.nc95.tt import moe as MOE  # noqa: E402
from models.demos.blackhole.nc95.tt import serving as S  # noqa: E402
from models.demos.blackhole.nc95.tt.fused import resid  # noqa: E402

TT = Path(M.__file__).parent


class _Owner:
    def __init__(self):
        self.made = 0

    def owner(self):
        self.made += 1
        return "owner"


def _model(mtp=True):
    """a stub NC95Device: blocks of every (kind, ffn) pair, a final readout, the drafter"""
    m = object.__new__(M.NC95Device)
    m.mesh = None
    m.readout_h, m.final_norm_r = "readout", "final_norm_r"
    kinds = [("gdp", "moe"), ("dsa", "moe"), ("gdp", "dense"), ("dsa", "none"), ("gdp", "none"), ("dsa", "dense")]
    m.layers = {}
    for bi, (kind, ffn) in enumerate(kinds):
        L = {"kind": kind, "ffn": ffn, "conn_a_h": {"read": f"a{bi}"}, "attn_norm_r": f"attn{bi}",
             "conn_f_h": {"read": f"f{bi}"}}
        if ffn != "none":
            L["ffn_norm_r"] = f"ffn{bi}"
            L["ffn_mod"] = _Owner() if ffn == "moe" else object()
        if ffn == "moe":
            L["short_read_h"], L["short_norm_r"] = f"s{bi}", f"short{bi}"
        m.layers[bi] = L
    m.mtp = None
    if mtp:
        m.mtp = {k + "_r": "mtp_" + k for k in ("norm_e", "norm_h", "norm", "attn_norm", "short_norm", "ffn_norm")}
        m.mtp["moe"] = _Owner()
    return m


def test_rows_norms_cover_every_read():
    m = _model()
    got = m.rows_norms()
    want = {"final_norm_r"}
    for bi, L in m.layers.items():
        want.add(L["attn_norm_r"])
        if L["ffn"] != "none":
            want.add(L["ffn_norm_r"])
        if L["ffn"] == "moe":
            want.add(L["short_norm_r"])
    want |= {"mtp_attn_norm", "mtp_short_norm", "mtp_ffn_norm", "mtp_norm"}
    assert set(got) == want and len(got) == len(want)


def test_rows_norms_match_the_forward_reads():
    """every norm the rows-form writes / reads take (model.py resid.run calls) is a rows_norms key: the block reads
    (_reads_of), the ffn read (conn_f_h / ffn_norm_r) and the drafter's reads (mtp keys)"""
    src = inspect.getsource(M.NC95Device)
    fused = inspect.getsource(M.NC95Device._fused_block)
    assert 'reads=[(L["conn_f_h"]["read"], L["ffn_norm_r"])]' in fused
    assert "reads=self._reads_of(nxt)" in fused
    rr = inspect.getsource(M.NC95Device._reads_of)
    assert set(re.findall(r'L\["(\w+_norm_r)"\]', rr)) == {"attn_norm_r", "short_norm_r"}
    mtp_keys = set(re.findall(r'm\["(\w+_r)"\]\)\]', src))  # the drafter's resid.run(..., reads=[(.., m["x_r"])])
    covered = set(re.findall(r'"(\w+_r)"', inspect.getsource(M.NC95Device.rows_norms)))
    assert mtp_keys and mtp_keys <= covered, (mtp_keys, covered)


def test_make_constants_makes_every_copy_and_owner(monkeypatch):
    m = _model()
    made = []
    monkeypatch.setattr(resid, "_nw_bf16", lambda nw: made.append(nw))
    monkeypatch.setattr(M.R, "dram_view", lambda mesh: {"allocated_gb": 0.0})
    monkeypatch.setattr(M, "RESID_FUSED", True)
    monkeypatch.setattr(M, "RESID_PREFILL", True)
    rec = m.make_constants()
    assert made == m.rows_norms()
    owners = [L["ffn_mod"] for L in m.layers.values() if L["ffn"] == "moe"] + [m.mtp["moe"]]
    assert all(o.made == 1 for o in owners)
    assert rec["norm_reads"] == len(made) and rec["moe_owners"] == len(owners) == 3
    made.clear()
    monkeypatch.setattr(M, "RESID_PREFILL", False)  # no rows form in prefill: no bf16 copies, owners still
    assert m.make_constants()["norm_reads"] == 0 and not made


def test_nw_bf16_cache_hits_after_make(monkeypatch):
    """resid._nw_bf16: one typecast per norm tensor; a second call (the forward's) is a hit"""
    casts = []
    monkeypatch.setattr(resid, "_BF16_NW", {})
    monkeypatch.setattr(resid.ttnn, "to_torch", lambda t: __import__("torch").ones(4))
    monkeypatch.setattr(resid.ttnn, "get_device_tensors", lambda t: [t])
    monkeypatch.setattr(resid.ttnn, "typecast", lambda t, dt: casts.append(t) or ("bf16", t))
    a, b = object(), object()
    for nw in (a, b, a, b, a):
        resid._nw_bf16(nw)
    assert casts == [a, b]


def test_moe_owner_made_once(monkeypatch):
    made = []
    monkeypatch.setattr(MOE.ttnn, "from_torch", lambda t, **kw: made.append(t.clone()) or "owner")
    mod = object.__new__(MOE.MoELayer)
    mod.ops = SimpleNamespace(tp=2, mesh=None)
    mod.d = SimpleNamespace(n_experts=8)
    mod.E = 4
    monkeypatch.setattr(MOE.ttnn, "ShardTensorToMesh", lambda mesh, dim: None)
    assert mod.owner() == "owner" and mod.owner() == "owner" and len(made) == 1
    assert made[0].tolist() == [[1, 1, 1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1, 1, 1]]
    assert "self.owner()" in inspect.getsource(MOE.MoELayer.experts_fused)


def test_open_serving_makes_constants_first():
    """before the embedding table is released (so they do not take its place), the prefill warm and the fit check"""
    src = inspect.getsource(S.open_serving)
    i = src.index("m.make_constants()")
    assert i < src.index("emb.release()") < src.index("warm_prefill(") < src.index("prefill_margin(")
    assert '"constants": consts' in src


# ------------------------------------------------------------------------------------------- lazy cache scan
# Every lazy cache in tt/ (a module-level dict / list, or an attribute made on first use): where its device buffers
# are made before serving, or why it holds none. A new one fails here until it is listed (and made at open if it
# holds device buffers that outlive a call).
LAZY = {
    # module-level
    ("tt/dsa.py", "_SHARDS"): "host memory configs only",
    ("tt/gdp.py", "_FOLDING"): "host bookkeeping (state id -> buffers owned by the state)",
    ("tt/fused/dsa_select/__init__.py", "_DEBUG"): "tests only",
    ("tt/fused/sparse_attend/__init__.py", "_CK"): "host compute-kernel config",
    ("tt/fused/resid/__init__.py", "_NOC"): "host NoC map (the probe tensor is deallocated)",
    ("tt/fused/resid/__init__.py", "_BF16_NW"): "NC95Device.make_constants (serving open)",
    ("tt/fused/gdp_step/__init__.py", "_OFFSET"): "leak check builds only: host number (no tensor kept)",
    # attributes
    ("tt/moe.py", "_mg_owner"): "NC95Device.make_constants (serving open)",
    ("tt/moe.py", "_xsh"): "read only (set by the DS setup at load)",
    ("tt/model.py", "_budget_mb"): "host numbers",
    ("tt/residency.py", "_OFFSET"): "host number per mesh (the probe tensor is deallocated); serving.open_serving",
    ("tt/model.py", "_prefill_seg"): "host number",
    ("tt/model.py", "_samp_host"): "serving.open_serving (m.samp_host())",
}


def _scan():
    found = set()
    for p in sorted(TT.rglob("*.py")):
        rel = "tt/" + str(p.relative_to(TT))
        src = p.read_text()
        for name in re.findall(r"^(_\w+) = (?:\{\}|\[\])", src, flags=re.M):
            found.add((rel, name))
        for name in re.findall(r'getattr\(self, "(_\w+)", None\)', src):
            found.add((rel, name))
    return found


def test_lazy_caches_listed():
    found = _scan()
    assert found, "scan found nothing: pattern broken"
    new = sorted(found - set(LAZY))
    assert not new, f"new lazy cache(s) in tt/: make them at serving open (make_constants) and list them: {new}"
    gone = sorted(set(LAZY) - found)
    assert not gone, f"listed caches no longer found (update LAZY): {gone}"


def test_samp_host_made_at_open():
    assert "m.samp_host()" in inspect.getsource(S.open_serving)
