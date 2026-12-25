# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N54 S3b lanes4 check (the S3 merge gate's device swap job, coordinator 12-25 job 3): reads n13_lanes_gate's output
at --lanes 3 / 4 (--parts tf smoke swap, the shared pool arm) and passes when
  tf     every bK arm's rows (K >= 3) are bitwise equal to each lane's B=1 run (rows_bitwise == rows_total)
  smoke  every prompt's tokens through the packed driver == alone (MTP on), with at least --min-swaps lane swaps
         during the run (staggered ends: a stream moved mid-reply), and its acceptance per step the same
  swap   the device swap on known contents: full, back, one-way all ok (tensors, table rows, positions)
Prints the swap seconds (synchronized; each is a pause every live stream sees) and the steps per live count.
    python3 n54_lanes4_check.py g_lanes4.json [--min-swaps 2]
"""

import argparse
import json
import statistics
import sys


def check(out: dict, min_swaps: int = 2) -> bool:
    bad = []

    def want(ok, what):
        print(("ok   " if ok else "FAIL ") + what)
        if not ok:
            bad.append(what)

    lanes = (out.get("args") or {}).get("lanes", 2)
    want(lanes >= 3, f"the run had 3-4 lanes ({lanes})")
    tf = [r for r in out.get("tf") or [] if str(r.get("arm", "")).startswith("b") and r["arm"][1:].isdigit()
          and int(r["arm"][1:]) >= 3]
    parts = (out.get("args") or {}).get("parts") or []
    if "tf" in parts:
        want(bool(tf), f"tf: {len(tf)} rows of bK arms (K >= 3)")
    for r in tf:
        want(r["rows_bitwise"] == r["rows_total"],
             f"tf {r['arm']} lane {r['lane']} ({r['id']}): {r['rows_bitwise']}/{r['rows_total']} rows bitwise vs B=1"
             + ("" if r["rows_bitwise"] == r["rows_total"] else f", first diff row {r.get('first_diff_row')}, "
                f"max abs {r.get('max_abs')}, kl {r.get('kl_mean')}"))
    on = (out.get("smoke") or {}).get("on")
    want(on is not None or "smoke" not in parts, "smoke: the MTP-on run")
    if on is not None:
        ids = [k for k, v in on.items() if isinstance(v, dict) and "same" in v]
        for k in ids:
            v = on[k]
            want(v["same"] and v.get("emitted_same", True),
                 f"smoke {k}: {v['n_lanes']} tokens == alone ({v['n_b1']}), emitted per step the same "
                 f"{v.get('emitted_same')}; moves {v.get('moves')}, final lane {v.get('final_lane')}"
                 + ("" if v["same"] else f", first divergence {v.get('first_div')}"))
        sw = on.get("swaps") or []
        want(len(sw) >= min_swaps, f"smoke: {len(sw)} lane swaps mid-run (>= {min_swaps}): {sw}")
        t = [x["s"] for x in on.get("swap_times") or []]
        if t:
            print(f"     smoke swap seconds: {t} (median {statistics.median(t):.4f}); copies "
                  f"{[x['copies'] for x in on['swap_times']]}")
        print(f"     smoke steps per live count {on.get('live_count_steps')}, wall {on.get('wall_s_lanes')} s")
    sp = out.get("swap")
    want("swap" not in parts or (bool(sp) and sp.get("ok")), f"swap: device swap on known contents ok ({None if not sp else sp.get('ok')}), "
         f"distinct lanes {None if not sp else sp.get('distinct')}, {None if not sp else sp.get('tensors')} tensors "
         f"({None if not sp else sp.get('mb_per_card')} MB per card)")
    for s in (sp or {}).get("steps", []):
        want(s["ok"], f"swap {s['step']}: tensors/tables/positions {s['ok']} (tables {s.get('tables')}, pos "
             f"{s.get('pos')}{', emptied ' + str(s.get('emptied')) if 'emptied' in s else ''}); "
             f"{(s.get('swap') or {}).get('copies')} copies in {(s.get('swap') or {}).get('s')} s")
    print("post", "FAIL" if bad else "OK")
    return not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_json")
    ap.add_argument("--min-swaps", type=int, default=2)
    a = ap.parse_args()
    return check(json.load(open(a.out_json)), a.min_swaps)


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
