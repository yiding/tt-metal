# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N26 prefill profile: every device program of one labelled eager prefill, both chips, with its nc95 call stack.

n4_profile --prefill keeps only chip 0 aggregates, and its layer label looks for `bi` in a function named `block`,
which the fused residual path (_forward_fused_resid) no longer has. This tool writes one record per program
(chip, kernel ns, start / end, cores, label id) plus the label table (op name, nc95 frames innermost first as
module:qualname, block index, prefill segment start), gzip JSON lines, for offline analysis with n26_prof_analyze.

Run on the cards with the device profiler on:
    TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1 TT_METAL_PROFILER_MID_RUN_DUMP=1
    TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=100000 python .../n26_prefill_profile.py --prefill-id ctx8k --out p8k
"""

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.n4_profile import read_programs
from models.demos.blackhole.nc95.tt import runtime as R


class Labeler:
    """ttnn op launch -> label id (labels deduplicated); records (device op id, label id) in launch order."""

    def __init__(self):
        self.records, self.labels, self.index, self.active, self._orig = [], [], {}, False, None

    def __enter__(self):
        import ttnn
        from ttnn import decorators

        orig, lab, get_id = decorators.FastOperation.__call__, self, ttnn._ttnn.get_device_operation_id
        self._orig = orig

        def call(op_self, *args, **kwargs):
            if lab.active:
                key = (op_self.python_fully_qualified_name, *_frames())
                li = lab.index.get(key)
                if li is None:
                    li = lab.index[key] = len(lab.labels)
                    lab.labels.append(key)
                lab.records.append((int(get_id()), li))
            return orig(op_self, *args, **kwargs)

        decorators.FastOperation.__call__ = call
        return self

    def __exit__(self, *exc):
        from ttnn import decorators

        decorators.FastOperation.__call__ = self._orig


def _frames():
    """(nc95 frames innermost first as 'module:qualname', block index, prefill segment start)"""
    f = sys._getframe(2)
    frames, bi, seg = [], -1, -1
    while f is not None:
        fn = f.f_code.co_filename
        if "/nc95/" in fn and "/tools/" not in fn:
            p = Path(fn)
            frames.append(f"{p.parent.name if p.stem == '__init__' else p.stem}:{f.f_code.co_qualname}")
            name = f.f_code.co_name
            if bi < 0 and name in ("block", "_forward_fused_resid") and isinstance(f.f_locals.get("bi"), int):
                bi = f.f_locals["bi"]
            if name == "prefill" and p.stem == "model" and isinstance(f.f_locals.get("a"), int):
                seg = f.f_locals["a"]
        f = f.f_back
    return ">".join(frames), bi, seg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="output prefix: <out>.json (summary) + <out>.records.jsonl.gz")
    ap.add_argument("--prompts", default="/data/q38fn-ws/validation/nc95-n4/bench_prompts.json")
    ap.add_argument("--prefill-id", default="ctx8k")
    ap.add_argument("--prefill", type=int, default=0, help="first N tokens (0 = all)")
    ap.add_argument("--max-ctx", type=int, default=0, help="0 = prompt length rounded up to 1024 + 1024")
    ap.add_argument("--seg", type=int, default=2048)
    a = ap.parse_args()
    import ttnn

    toks = next(p for p in json.load(open(a.prompts)) if p["id"] == a.prefill_id)["tokens"]
    if a.prefill:
        toks = toks[: a.prefill]
    max_ctx = a.max_ctx or (-(-len(toks) // 1024) * 1024 + 1024)
    out = {"args": vars(a), "P": len(toks), "max_ctx": max_ctx, "load_start": load_avg()}
    mesh = R.open_mesh(2, trace_region_size=256 << 20)
    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        m = NC95Device(mesh, max_ctx=max_ctx, load_mtp=False)
        st = m.new_state(mtp=False)
        out["layers"] = {bi: f"{L['kind']}+{L['ffn']}" for bi, L in sorted(m.layers.items())}
        t0, _ = m.prefill(toks, st, seg=a.seg)  # compile
        m.reset_state(st)
        read_programs(mesh)  # drop
        tb = time.time()
        m.prefill(toks, st, seg=a.seg)
        ttnn.synchronize_device(mesh)
        out["wall_s_profiled_unlabelled"] = time.time() - tb
        read_programs(mesh)  # drop
        m.reset_state(st)
        with Labeler() as lab:
            lab.active = True
            tb = time.time()
            t1, _ = m.prefill(toks, st, seg=a.seg)
            ttnn.synchronize_device(mesh)
            out["wall_s_labelled"] = time.time() - tb
            lab.active = False
        rows = read_programs(mesh)
        out["t0"], out["t0_labelled"] = t0, t1
        out["launches"], out["programs"] = len(lab.records), len(rows)
        out["labels"] = [list(k) for k in lab.labels]
        out["launch_label"] = lab.records
        out["load_end"] = load_avg()
        with gzip.open(a.out + ".records.jsonl.gz", "wt") as f:
            for r in rows:
                f.write(json.dumps([r["chip"], r["base_id"], r["kernel_ns"], r["start"], r["end"], r["cores"]]) + "\n")
        json.dump(out, open(a.out + ".json", "w"))
        print(json.dumps({k: out[k] for k in ("P", "wall_s_profiled_unlabelled", "wall_s_labelled", "launches",
                                              "programs", "t0", "t0_labelled", "load_start", "load_end")}), flush=True)
    finally:
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
