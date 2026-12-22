"""Check tools exit non-zero on FAIL (N35 exit-code audit, 2026-12-22).

A check that prints FAIL but exits 0 lets a queue go on past a failure (post_queue 12-22: n34_card_gate printed
FAIL with rc 0 and the queue went on into O1). Tools that print a PASS / FAIL verdict must end in
`sys.exit(main())` (main returning 0 / 1) or call sys.exit / raise SystemExit themselves.

KNOWN_OPEN lists the verdict-printing tools found without an exit call that the audit did not change yet. They
belong to other tasks; shrink the list when they are fixed. A new tool without an exit call fails this test.
"""

import ast
import re
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "tools"

# Fixed in the audit (the 16 with no exit call at all, N35 2026-12-22).
FIXED = [
    "n11_ln_check", "n11_write_check", "n16_ds_layout_check", "n16_xlayout_check", "n29_fold_check",
    "n29_shard_check", "n32_gdp_form_check", "n32_moe_form_check", "n32_row_pick_check", "n33_emb_evict_check",
    "n34_cache_sim", "n34_card_gate", "n34_continue_sim", "n34_gdp_front_check", "n35_sim_smoke", "n8_ds_check",
]
# Print a verdict (ALL OK / MISMATCH / OK) but have no exit call; not changed yet.
KNOWN_OPEN = {"n18_fold_check", "n22_ctl_check", "n27_ccl_leak", "n30_pv_config_check", "n39_rows_check", "n39_sim_fwd",
              "n39_sim_model", "n40_route_check"}

VERDICT = re.compile(r'print\(.*"(ALL OK|ALL PASS|PASS|FAIL|MISMATCH)')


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
    assert missing <= KNOWN_OPEN, sorted(missing - KNOWN_OPEN)
