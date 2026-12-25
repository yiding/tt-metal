# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N23 (CPU): the handoff sweep's saved rows (n23_handoff_sweep.py --save-rows) against the CPU reference (one forward
of toks = src[:P+1]; its last row): KL(ref || path), filtered TV, argmax agreement for the decode row (prefill(P) +
one decode step) and the prefill row (prefill(P+1)).

    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/n23_sweep_ref.py --rows rows.pt --out o.json
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

import torch  # noqa: E402

from models.demos.blackhole.nc95.reference.model import NC95  # noqa: E402
from models.demos.blackhole.nc95.tools.common import load_avg  # noqa: E402
from models.demos.blackhole.nc95.tools.n1_arms import ARMS  # noqa: E402
from models.demos.blackhole.nc95.tools.n23_ref_rows import cmp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", nargs="*", default=["dev_bf4", "oracle"])
    ap.add_argument("--threads", type=int, default=32)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    sv = {}
    for f in a.rows:
        sv.update(torch.load(f))
    out = {"load_start": load_avg(), "rows": []}
    for arm in a.arms:
        m = NC95(prec=ARMS[arm])
        for (src, P), r in sorted(sv.items(), key=lambda kv: len(kv[1]["toks"])):
            t0 = time.time()
            ref = m.forward(list(r["toks"]), m.new_state())[-1]
            e = {"arm": arm, "src": src, "P": P, "dec": cmp(ref, r["dec"]), "pre": cmp(ref, r["pre"]),
                 "dec_vs_pre": cmp(r["pre"], r["dec"]), "t_cpu": time.time() - t0}
            out["rows"].append(e)
            print(arm, src, P, "dec KL %.4f TV %.3f %s | pre KL %.4f TV %.3f %s | dec-pre KL %.4f" % (
                e["dec"]["kl_ref_path"], e["dec"]["tv_filtered"], e["dec"]["argmax_same"], e["pre"]["kl_ref_path"],
                e["pre"]["tv_filtered"], e["pre"]["argmax_same"], e["dec_vs_pre"]["kl_ref_path"]), flush=True)
        del m
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
