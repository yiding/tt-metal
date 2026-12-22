"""Check tools exit non-zero on FAIL (N35 exit-code audit, 2026-12-22).

A check that prints FAIL but exits 0 lets a queue go on past a failure (post_queue 12-22: n34_card_gate printed
FAIL with rc 0 and the queue went on into O1). Tools that print a PASS / FAIL verdict must end in
`sys.exit(main())` (main returning 0 / 1) or call sys.exit / raise SystemExit themselves.

Every verdict-printing tool found without an exit call was fixed (24); a new one without an exit call fails this test.
"""

import ast
import re
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"

# Fixed in the audit (N35 2026-12-22): the 16 with no exit call at all, then 8 that print ALL OK / MISMATCH.
FIXED = [
    "n11_ln_check", "n11_write_check", "n16_ds_layout_check", "n16_xlayout_check", "n29_fold_check",
    "n29_shard_check", "n32_gdp_form_check", "n32_moe_form_check", "n32_row_pick_check", "n33_emb_evict_check",
    "n34_cache_sim", "n34_card_gate", "n34_continue_sim", "n34_gdp_front_check", "n35_sim_smoke", "n8_ds_check",
    "n18_fold_check", "n22_ctl_check", "n27_ccl_leak", "n30_pv_config_check", "n39_rows_check", "n39_sim_fwd",
    "n39_sim_model", "n40_route_check",
]

VERDICT = re.compile(r'print\(.*"(ALL OK|ALL PASS|ALL BITWISE|PASS|FAIL|MISMATCH)')


def has_exit(src: str) -> bool:
    return "sys.exit(" in src or "SystemExit" in src


def main_returns_verdict(src: str) -> bool:
    """The __main__ guard is sys.exit(main()) and main's last statement returns a value."""
    tree = ast.parse(src)
    mains = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"]
    return bool(mains) and isinstance(mains[0].body[-1], ast.Return) and mains[0].body[-1].value is not None


def test_fixed_tools_exit_on_verdict():
    for t in FIXED:
        src = (TOOLS / f"{t}.py").read_text()
        assert "sys.exit(main())" in src, t
        assert main_returns_verdict(src), t


def test_no_new_verdict_tool_without_exit():
    missing = set()
    for f in sorted(TOOLS.glob("*.py")):
        src = f.read_text()
        if "__main__" in src and VERDICT.search(src) and not has_exit(src):
            missing.add(f.stem)
    assert not missing, sorted(missing)


def test_fronts_replay_verdict_limits():
    """post3b printed ok with KL 9.4 (32777 -> 32809, cold top-1 down 16): the replay now FAILs on it"""
    from models.demos.blackhole.nc95.tools.n35_fronts_replay import verdict

    base = {"kind": "case", "start": 32777, "P": 32809, "t0_equal": False, "max_abs_dlogit": 16.0,
            "kl_cold_cont": 9.4, "dlogit_cold_top1": -16.0}
    assert len(verdict(base, 8192)) == 2
    ok = dict(base, kl_cold_cont=0.04, dlogit_cold_top1=-0.9, max_abs_dlogit=1.7)
    assert verdict(ok, 8192) == []
    assert verdict(dict(ok, dlogit_cold_top1=-2.5), 8192)  # top-1 drop alone
    grid = dict(ok, start=16384, max_abs_dlogit=0.0, t0_equal=True)
    assert verdict(grid, 8192) == []
    assert verdict(dict(grid, max_abs_dlogit=0.1), 8192)  # a grid start must be bitwise
    fl = {"kind": "floor", "P": 1145, "max_abs_dlogit": 0.0, "control_vs_host_head_max_abs": 0.0}
    assert verdict(fl, 8192) == [] and verdict(dict(fl, max_abs_dlogit=0.5), 8192)


def test_fronts_replay_defaults_score_assistant_rows():
    """LG1: user-text rows cannot rank routes; the replay's default cases put row P-1 in a reply, one start per P on
    the grid (bitwise), the others off it"""
    import argparse
    import os

    import pytest

    from models.demos.blackhole.nc95.tools import lg1_asst_check as L
    from models.demos.blackhole.nc95.tools import n35_fronts_replay as F

    if not (os.path.exists(L.PROMPTS) and os.path.exists(L.TURNS)):
        pytest.skip("LG1 sequence data not on this machine")
    seq, rows = F.load_seq(argparse.Namespace(seq="asst", prompts=None, src=None))
    cases = [tuple(int(x) for x in c.split(":")) for c in F.default_cases()]
    assert cases and all(P - 1 in rows and s < P <= len(seq) for s, P in cases)
    for P in F.ASST_P:
        starts = [s for s, p in cases if p == P]
        assert sum(s % 8192 == 0 for s in starts) == 1 and len(starts) > 1
