# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 oracle self-consistency (CPU): full forward vs chunked prefill vs prefill + incremental decode, and the
forced indexer/top-k path vs dense attention at ctx <= 2048.

Run from the workspace root:
    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/check_oracle.py --out <json>
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

import torch  # noqa: E402

from models.demos.blackhole.nc95.reference.model import NC95, Precision  # noqa: E402
from models.demos.blackhole.nc95.tools.common import chat_tokens, load_avg  # noqa: E402


def cmp(a, b):
    d = (a - b).abs()
    lpa, lpb = a.log_softmax(-1), b.log_softmax(-1)
    kl = (lpa.exp() * (lpa - lpb)).sum(-1)
    return {
        "max_abs_logit": float(d.max()),
        "rel_l2": float(d.norm() / a.norm()),
        "argmax_agree": float((a.argmax(-1) == b.argmax(-1)).float().mean()),
        "kl_max": float(kl.max()),
        "bitwise": bool(torch.equal(a, b)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--split", type=int, default=40)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    res = {"load_start": load_avg()}
    m = NC95()
    toks = chat_tokens(
        "Explain in two short paragraphs why the sky is blue, and mention Rayleigh scattering and the "
        "wavelength dependence of the scattering cross-section. Keep it simple for a ten-year-old."
    )
    T = len(toks)
    res["T"] = T
    t0 = time.time()
    full = m.forward(toks, m.new_state())
    res["t_full"] = time.time() - t0

    # chunked prefill (two chunks) vs one-shot
    st = m.new_state()
    a = m.forward(toks[: T // 2], st)
    b = m.forward(toks[T // 2 :], st)
    res["chunked_vs_full"] = cmp(full, torch.cat([a, b]))

    # prefill + single-token decode steps vs full forward
    st = m.new_state()
    pre = m.forward(toks[: args.split], st)
    steps = [m.forward([t], st) for t in toks[args.split :]]
    res["decode_vs_full"] = cmp(full, torch.cat([pre] + steps))

    # forced indexer + top-k at ctx <= 2048 vs dense causal attention
    m.p = Precision(name="force_index", extra={"force_index": True})
    m.sel_log = []
    forced = m.forward(toks, m.new_state())
    res["forced_topk_vs_dense"] = cmp(full, forced)
    res["forced_topk_selected_eq_causal"] = all(sel == causal for _, sel, causal in m.sel_log)
    res["load_end"] = load_avg()
    print(json.dumps(res, indent=1))
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
