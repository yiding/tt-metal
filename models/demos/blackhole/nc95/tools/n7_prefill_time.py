# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N7 prefill timing (card): one model load, then per arm (NC95_DSA_PREFILL_SELECT value) and prompt `--reps` full
prefills from position 0 (the first includes the arm's compiles), greedy next token recorded. Host load logged.

    run_py.sh n7_prefill_time --ids ctx1k ctx8k ctx32k --arms 0 1 3 --out pt1.json
"""

import argparse
import json
import time

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

PROMPTS = "/data/q38fn-ws/validation/nc95-n4/bench_prompts.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", default=PROMPTS)
    ap.add_argument("--ids", nargs="+", default=["ctx1k", "ctx8k", "ctx32k"])
    ap.add_argument("--arms", nargs="+", default=["0", "1"],
                    help="NC95_DSA_PREFILL_SELECT value, suffix m = fused moe_grouped (NC95_MOE_FUSED), g = fused GDP prefill glue, r = fused resid prefill rows, 2 = GDP pre v2, s = moe_grouped split jobs, h = moe_grouped HiFi3, n = moe_grouped weight reads split over NoC0 / NoC1 (NC95_MG_WNOC 2; else 0) "
                         "(NC95_GDP_PREFILL_FUSED), e.g. 0 0m 3m 3mg")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--seg", type=int, default=None, help="prefill segment rows (default: the model choice, NC95Device.prefill_seg)")
    ap.add_argument("--mtp", action="store_true", help="also write the drafter rows (bench 'on' mode)")
    ap.add_argument("--max-ctx", type=int, default=33792)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    prompts = {p["id"]: p for p in json.load(open(a.prompts))}
    out = {"args": vars(a), "load_start": load_avg(), "runs": []}
    mesh = R.open_mesh(2)
    from models.demos.blackhole.nc95.tt import dsa as DSA
    from models.demos.blackhole.nc95.tt import gdp as GDP
    from models.demos.blackhole.nc95.tt import model as MODEL
    from models.demos.blackhole.nc95.tt.fused import gdp_prefill as GDPF
    from models.demos.blackhole.nc95.tt.fused import moe_grouped as MGF
    import ttnn
    from models.demos.blackhole.nc95.tt import moe as MOE
    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        tl = time.time()
        m = NC95Device(mesh, max_ctx=a.max_ctx, load_mtp=a.mtp)
        st = m.new_state(mtp=a.mtp)
        out["model_load_s"] = time.time() - tl
        out["prefill_seg"] = a.seg or m.prefill_seg()
        out["prefill_seg_info"] = getattr(m, "prefill_seg_info", None)
        for arm in a.arms:
            flags = arm.lstrip("0123456789")
            DSA.PREFILL_SELECT = int(arm[: len(arm) - len(flags)])
            MOE.FUSED_GROUPED = "m" in flags
            GDP.PREFILL_FUSED = "g" in flags
            MODEL.RESID_PREFILL = "r" in flags
            GDPF.PRE_V2 = "2" in flags
            MGF.SPLIT = "s" in flags
            MGF.FIDELITY = ttnn.MathFidelity.HiFi3 if "h" in flags else ttnn.MathFidelity.HiFi4
            MGF.WNOC = 2 if "n" in flags else 0
            for pid in a.ids:
                toks = prompts[pid]["tokens"]
                for rep in range(a.reps):
                    m.reset_state(st)
                    tb = time.time()
                    t0, _ = m.prefill(toks, st, seg=a.seg, mtp=a.mtp)
                    s = time.time() - tb
                    r = {"arm": arm, "id": pid, "P": len(toks), "rep": rep, "s": s, "tok_s": len(toks) / s, "t0": t0,
                         "load": load_avg()}
                    out["runs"].append(r)
                    print(json.dumps(r), flush=True)
                    json.dump(out, open(a.out, "w"), indent=1)
    finally:
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
