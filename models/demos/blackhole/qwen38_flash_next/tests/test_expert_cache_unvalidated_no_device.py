# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""FIT2 no-device checks: the expert cache's trial opt-in past the validated launches
(``QWEN38_EXPERT_CACHE_UNVALIDATED=1``: launcher gate and the chain's launch_support) and the placement planner counting
the cached layers' slots with the resident layers (hybrid.plan_residency ``cache_bytes_per_layer``)."""

import os
import subprocess
from pathlib import Path

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import expert_cache as ec
from models.demos.blackhole.qwen38_flash_next.ttnn import hybrid

SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "qwen38_pinned_cache.sh"
NAMES = (
    "QWEN38_EXPERT_CACHE",
    "QWEN38_EXPERT_CACHE_FALLBACK",
    "QWEN38_RESIDENT_EXPERT_LAYERS",
    "QWEN38_EXPERT_CACHE_SETS",
)
FIT2_RESIDENT = "0,1,2,6,7,10,13"


def _gate(tp, context, seqs, env):
    base = {k: v for k, v in os.environ.items() if k not in (*NAMES, ec.UNVALIDATED_ENV)}
    command = (
        f'set -euo pipefail; source "{SCRIPT}"; qwen38_expert_cache_gate {tp} {context} {seqs}; bash -c \''
        + "; ".join(f'printf "%s\\n" "${{{n}:-}}"' for n in NAMES)
        + "'"
    )
    done = subprocess.run(["bash", "-c", command], capture_output=True, text=True, check=True, env={**base, **env})
    return (*done.stdout.split("\n")[:4], done.stderr)


def test_launch_support_unvalidated():
    assert ec.launch_support(2, 262080, 4, unvalidated=False) is not None
    assert ec.launch_support(2, 262080, 4, unvalidated=True) is None
    assert ec.launch_support(2, 32704, 4, unvalidated=True) is None
    # never the TP
    assert "TP1" in ec.launch_support(1, 32704, 1, unvalidated=True)
    assert ec.unvalidated_from_env({ec.UNVALIDATED_ENV: "1"}) and not ec.unvalidated_from_env({})
    assert not ec.unvalidated_from_env({ec.UNVALIDATED_ENV: "0"})


def test_launcher_gate_unvalidated():
    trial = {"QWEN38_EXPERT_CACHE": "85", "QWEN38_RESIDENT_EXPERT_LAYERS": FIT2_RESIDENT, ec.UNVALIDATED_ENV: "1"}
    cache, why, resident, warm, err = _gate("2", "262080", "4", trial)  # FIT3: seqs 2 is validated now
    assert (cache, why, resident) == ("85", "", FIT2_RESIDENT)
    assert Path(warm).resolve() == Path(ec.WARM_FILE).resolve()
    assert err.count("WARNING") == 1 and "outside the validated launches" in err
    # without the opt-in: the fallback as before (resident list dropped)
    plain = {k: v for k, v in trial.items() if k != ec.UNVALIDATED_ENV}
    cache, why, resident, _, err = _gate("2", "262080", "4", plain)
    assert cache == "off" and "--max-num-seqs 4" in why and resident == ""
    # the opt-in needs an explicit request and a resident list
    cache, why, resident, _, _ = _gate("2", "262080", "4", {ec.UNVALIDATED_ENV: "1"})
    assert (cache, why) == ("", "")  # the default: off with an info line, nothing exported
    cache, why, *_ = _gate("2", "262080", "4", {"QWEN38_EXPERT_CACHE": "85", ec.UNVALIDATED_ENV: "1"})
    assert cache == "off" and "needs QWEN38_RESIDENT_EXPERT_LAYERS" in why
    # never past the TP
    cache, why, *_ = _gate("1", "32704", "1", trial)
    assert cache == "off" and "TP1" in why
    # the validated launch is unchanged by the opt-in
    assert _gate("2", "32704", "2", {ec.UNVALIDATED_ENV: "1"})[:3] == _gate("2", "32704", "2", {})[:3]


def _fit2_numbers():
    layer = hybrid.expert_layer_bytes_per_device(2)
    expert = layer // ec.experts_per_card(2)
    # the CX1 s2 placement: free 22,037,860,352, workspace 4 GiB, traces 745,747,250 -> budget 15,581,568,206
    return layer, expert, dict(
        free_bytes_per_device=22_037_860_352,
        workspace_bytes_per_device=4 << 30,
        trace_bytes_per_device=745_747_250,
        tp_size=2,
        mtp=True,
    )


def test_plan_counts_cache_slots_override():
    layer, expert, kw = _fit2_numbers()
    assert expert == 2_764_800
    override = hybrid.parse_resident_override(FIT2_RESIDENT)
    plan = hybrid.plan_residency(override=override, override_source=FIT2_RESIDENT, cache_bytes_per_layer=85 * expert, **kw)
    assert plan.expert_budget_bytes_per_device == 15_581_568_206
    assert plan.resident == (*override, 48) and len(plan.expert_cache_layers) == 41
    assert plan.expert_cache_bytes_per_device == 41 * 85 * expert
    summary = plan.summary()
    assert summary["expert_cache_layer_count"] == 41
    assert summary["expert_budget_spare_bytes_per_device"] == 15_581_568_206 - 8 * layer - 41 * 85 * expert
    assert summary["expert_budget_spare_bytes_per_device"] > 0
    # the C4 262k seqs-2 failure: the 32k list at 128 slots is refused at planning now, not an OOM later
    with pytest.raises(RuntimeError, match="expert cache's slots"):
        hybrid.plan_residency(
            override=(0, 1, 2, 7, 10, 13), override_source="0,1,2,7,10,13", cache_bytes_per_layer=128 * expert, **kw
        )
    # cache off: the plan and its summary exactly as before
    off = hybrid.plan_residency(override=override, override_source=FIT2_RESIDENT, **kw)
    assert off.expert_cache_bytes_per_device == 0 and "expert_cache_layers" not in off.summary()
    assert "expert_budget_spare_bytes_per_device" not in off.summary()


def test_plan_budget_form_reserves_cache_slots():
    layer, expert, kw = _fit2_numbers()
    plain = hybrid.plan_residency(**kw)
    assert len(plain.resident) == 22  # CX1 s2: 0-20 + MTP
    plan = hybrid.plan_residency(cache_bytes_per_layer=85 * expert, **kw)
    used = len(plan.resident) * layer + plan.expert_cache_bytes_per_device
    assert used <= plan.expert_budget_bytes_per_device
    assert plan.resident[-1] == 48 and len(plan.expert_cache_layers) == 48 - (len(plan.resident) - 1)
    # one more resident layer would not fit
    n = len(plan.resident) - 1
    assert (n + 2) * layer + (47 - n) * 85 * expert > plan.expert_budget_bytes_per_device
    # a cache_layers subset: only those count
    sub = hybrid.plan_residency(cache_bytes_per_layer=85 * expert, cache_layers=(40, 41), **kw)
    assert sub.expert_cache_layers == (40, 41) and len(sub.resident) == 21  # 20 backbone + MTP


# -- FIT3: the long seqs-2 layout by default ----------------------------------------------------------------------


def test_launcher_long_seqs2_default():
    for context in ("65536", "131072", "262080"):
        cache, why, resident, warm, err = _gate("2", context, "2", {})
        assert (cache, why, resident) == (str(ec.LONG_SLOTS), "", ec.LONG_RESIDENT)
        assert Path(warm).resolve() == Path(ec.WARM_FILE).resolve()
        assert err.count("\n") == 1 and err.startswith("INFO qwen38: expert cache on (the default with TP2")
        assert "the long seqs-2 layout: 85 slots" in err and "WARNING" not in err
        # on / 1 take the long layout's K; an explicit K and list are kept
        for on in ("1", "on"):
            assert _gate("2", context, "2", {"QWEN38_EXPERT_CACHE": on})[:3] == ("85", "", ec.LONG_RESIDENT)
        assert _gate("2", context, "2", {"QWEN38_EXPERT_CACHE": "64"})[:3] == ("64", "", ec.LONG_RESIDENT)
        assert _gate("2", context, "2", {"QWEN38_RESIDENT_EXPERT_LAYERS": "0-9"})[:3] == ("85", "", "0-9")
        # off restores the cache-off launch exactly
        assert _gate("2", context, "2", {"QWEN38_EXPERT_CACHE": "0"}) == ("0", "", "", "", "")
        assert ec.launch_support(2, int(context), 2, unvalidated=False) is None
    # seqs 1 and 4 above 32768: off by default with an info line, no warning
    for seqs in ("1", "4"):
        cache, why, resident, warm, err = _gate("2", "262080", seqs, {})
        assert (cache, why, resident, warm) == ("", "", "", "") and "WARNING" not in err
        assert err.startswith("INFO qwen38: expert cache off for this launch")


def _auto(tp, context, seqs, env):
    base = {k: v for k, v in os.environ.items() if k not in (*NAMES, ec.UNVALIDATED_ENV, ec.AUTO_ENV)}
    done = subprocess.run(
        ["bash", "-c", f'source "{SCRIPT}"; qwen38_expert_cache_gate {tp} {context} {seqs} 2>/dev/null; '
                       f'printf "%s" "${{{ec.AUTO_ENV}:-}}"'],
        capture_output=True, text=True, check=True, env={**base, **env},
    )
    return done.stdout


def test_launcher_auto_marks_the_launchers_own_layout():
    assert _auto("2", "262080", "2", {}) == "budget"
    assert _auto("2", "32704", "2", {}) == "free" and _auto("2", "32704", "1", {}) == "free"
    assert _auto("2", "262080", "2", {"QWEN38_RESIDENT_EXPERT_LAYERS": "0-9"}) == ""  # the user's own list
    assert _auto("2", "262080", "2", {"QWEN38_EXPERT_CACHE": "0", ec.AUTO_ENV: "budget"}) == ""  # stale: dropped
    assert _auto("2", "262080", "1", {ec.AUTO_ENV: "budget"}) == ""


class _Mesh:
    shape = (1, 2)


def _owner(monkeypatch, free):
    monkeypatch.setattr(hybrid, "TP_SIZE", 2)  # the TP2 numbers whatever the suite's TP
    owner = object.__new__(hybrid.Qwen38HybridExperts)
    owner.mesh_device = _Mesh()
    owner.serve_mtp = True
    placed = []
    monkeypatch.setattr(hybrid, "dram_free_bytes_per_device", lambda mesh: (free, 8, free // 8))
    monkeypatch.setattr(owner, "place", lambda plan: placed.append(plan) or plan, raising=False)
    return owner, placed


@pytest.mark.parametrize("auto", ["budget", "free", ""])
def test_misfit_launcher_layout_falls_back(monkeypatch, auto, caplog):
    for name in (*NAMES, ec.UNVALIDATED_ENV, ec.AUTO_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("QWEN38_EXPERT_CACHE", "85")
    monkeypatch.setenv("QWEN38_RESIDENT_EXPERT_LAYERS", FIT2_RESIDENT)
    if auto:
        monkeypatch.setenv(ec.AUTO_ENV, auto)
    kw = dict(workspace_bytes_per_device=4 << 30, trace_bytes_per_device=745_747_250)
    # the CX1 numbers: fits
    owner, placed = _owner(monkeypatch, 22_037_860_352)
    plan = owner.place_from_budget(**kw)
    assert owner._layout_misfit is None and plan.expert_cache_bytes_per_device == 41 * 85 * 2_764_800
    # 0.5 GB less: over the expert budget, within the free DRAM less workspace and traces
    owner, placed = _owner(monkeypatch, 22_037_860_352 - 500_000_000)
    plan = owner.place_from_budget(**kw)
    if auto == "budget":
        assert owner._layout_misfit is not None and "exceed the expert budget" in owner._layout_misfit
        assert plan.source == "budget" and plan.expert_cache_bytes_per_device == 0 and len(plan.resident) == 21
    else:
        assert owner._layout_misfit is None and plan.expert_cache_bytes_per_device > 0
    # 2 GB less: over the free DRAM too
    owner, placed = _owner(monkeypatch, 22_037_860_352 - 2_000_000_000)
    if auto:
        plan = owner.place_from_budget(**kw)
        assert owner._layout_misfit is not None and plan.source == "budget" and plan.expert_cache_bytes_per_device == 0
    else:
        with pytest.raises(RuntimeError, match="expert cache's slots"):
            owner.place_from_budget(**kw)
