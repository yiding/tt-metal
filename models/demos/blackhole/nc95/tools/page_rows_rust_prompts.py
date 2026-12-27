# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Whole prompts with page_rows.translate in C++ and in Rust (NC95_PAGE_ROWS_RUST is changed between the prompts), in one opening of
the model on two cards, with the paged KV pool (NC95_KV_PAGED=1).

  bits   each prompt once with Rust, where each call of translate first gives C++'s ids into another tensor: both cards' ids equal;
         then once with C++: the same next token and the same last hidden row, bit for bit
  times  each prompt in the order Rust, C++, C++, Rust, --reps times each, of which the first doesn't count. Not done with --no-times

Rules: 0 different numbers; no prompt longer with Rust than with C++ by more than the noise (the larger difference between the
medians of the two turns of an arm). The lane's blocks lie in the pool in a random order, so an id that nobody translated is noticed.
Of other processes the cores that they used are written down, in the mean over a prompt's repetitions.

    NC95_KV_PAGED=1 python models/demos/blackhole/nc95/tools/rs_run.py models/demos/blackhole/nc95/tools/page_rows_rust_prompts.py \\
        --prompts bench_prompts.json --out p.json
"""

import argparse
import json
import os
import statistics
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

TURNS = ("rust", "cpp", "cpp2", "rust2")


def busy():
    """core seconds of the machine, and of this process, so far"""
    x, hz = [int(v) for v in open("/proc/stat").readline().split()[1:]], os.sysconf("SC_CLK_TCK")
    return (x[0] + x[1] + x[2] + x[5] + x[6]) / hz, sum(os.times()[:4])


def judge(times):
    """times: {prompt: {turn: [ms]}}, the first of each turn already left out"""
    out = {}
    for p, of in times.items():
        m = {t: statistics.median(x) for t, x in of.items()}
        cpp, rust = (m["cpp"] + m["cpp2"]) / 2, (m["rust"] + m["rust2"]) / 2
        noise = max(abs(m["cpp"] - m["cpp2"]), abs(m["rust"] - m["rust2"]))
        out[p] = {"cpp": round(cpp, 2), "rust": round(rust, 2), "change": round(rust - cpp, 2), "noise": round(noise, 2), "ok": rust <= cpp + noise}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--ids", nargs="+", default=["ctx1k", "ctx8k", "ctx32k"])
    ap.add_argument("--reps", type=int, default=4)
    ap.add_argument("--max-ctx", type=int, default=33792)
    ap.add_argument("--no-times", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from models.demos.blackhole.nc95.tt import paged

    if not paged.PAGED:
        raise SystemExit("translate is only called with the paged pool: NC95_KV_PAGED=1")
    prompts = {p["id"]: p["tokens"] for p in json.load(open(a.prompts))}
    res = {"args": vars(a), "load": load_avg(), "bits": {}, "runs": [], "ok": False}
    mesh = R.open_mesh(2)
    try:
        import ttnn

        from models.demos.blackhole.nc95.tt import fused as F
        from models.demos.blackhole.nc95.tt.fused import page_rows
        from models.demos.blackhole.nc95.tt.fused.page_rows import rust
        from models.demos.blackhole.nc95.tt.model import NC95Device

        m = NC95Device(mesh, max_ctx=a.max_ctx, load_mtp=False)
        m.paged_order = 5  # the seed of the blocks' order
        st = m.new_state(mtp=False)
        cards = lambda t: [ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)]  # noqa: E731

        def prefill(arm, p):
            os.environ[rust.SWITCH] = "1" if arm.startswith("rust") else "0"
            m.reset_state(st)
            t0 = time.perf_counter()
            token, _ = m.prefill(prompts[p], st, mtp=False)
            return token, (time.perf_counter() - t0) * 1e3

        real, seen = page_rows.translate, []

        def both(idx, pv, **kw):
            assert not kw, kw
            other = F.allocate(tuple(idx.shape), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, mesh)
            os.environ[rust.SWITCH] = "0"
            real(idx, pv, out=other)
            before = [x.to(torch.int64) & 0xFFFFFFFF for x in cards(idx)]
            os.environ[rust.SWITCH] = "1"
            real(idx, pv)
            want, got = cards(other), cards(idx)
            ttnn.deallocate(other)
            none = [x == 0xFFFFFFFF for x in before]
            seen.append({"rows": int(idx.shape[-2]), "none": round(sum(float(x.float().mean()) for x in none) / len(none), 4),
                         "changed": [int(((y.to(torch.int64) & 0xFFFFFFFF) != x).sum()) for x, y in zip(before, got)],
                         "different": sum(int((x != y).sum()) for x, y in zip(want, got))})
            return idx

        for p in a.ids:
            page_rows.translate = both
            try:
                token, _ = prefill("rust", p)
            finally:
                page_rows.translate = real
            last = cards(st["h_last"])
            token2, _ = prefill("cpp", p)
            same = token == token2 and all(torch.equal(x, y) for x, y in zip(last, cards(st["h_last"])))
            calls, seen = seen, []
            r = {"tokens": len(prompts[p]), "calls": len(calls), "rows": sorted({c["rows"] for c in calls}), "different": sum(c["different"] for c in calls),
                 "none": [min((c["none"] for c in calls), default=None), max((c["none"] for c in calls), default=None)],
                 "same token and hidden row": same}
            r["ok"] = same and r["different"] == 0 and all(min(c["changed"]) > 0 for c in calls) and len(calls) > 0
            res["bits"][p] = r
            print("BITS", p, json.dumps(r), flush=True)
        times, tokens = {p: {t: [] for t in TURNS} for p in a.ids}, {}
        n = dict(rust.RAN)
        for turn in [] if a.no_times else TURNS:
            for p in a.ids:
                t0, all0, own0 = time.perf_counter(), *busy()
                for rep in range(a.reps):
                    token, ms = prefill(turn, p)
                    tokens.setdefault(p, set()).add(token)
                    res["runs"].append({"prompt": p, "turn": turn, "rep": rep, "ms": round(ms, 2), "load": load_avg()})
                    if rep:
                        times[p][turn].append(ms)
                all1, own1 = busy()
                others = round((all1 - all0 - own1 + own0) / (time.perf_counter() - t0), 1)
                res.setdefault("others' cores", []).append(others)
                print("RUN", p, turn, [round(x, 1) for x in times[p][turn]], "others' cores", others, flush=True)
        res["ran"], res["kept"] = rust.RAN, rust.STATS
        res["ok"] = all(r["ok"] for r in res["bits"].values()) and not rust.RAN["cpp_because"]
        if not a.no_times:
            res["times"] = judge(times)
            launched = [rust.RAN[k] - n[k] for k in ("rust", "cpp")]
            res["ok"] = res["ok"] and launched[0] == launched[1] > 0 and all(len(x) == 1 for x in tokens.values()) and all(x["ok"] for x in res["times"].values())
            print("TIMES", json.dumps(res["times"]), flush=True)
    finally:
        json.dump(res, open(a.out, "w"), indent=1, default=str)
        R.close_mesh(mesh)
    print("OK" if res["ok"] else "FAIL", flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
