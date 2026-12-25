# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Integration-candidate end-to-end check (simulator-sized), one arm per process: the knobs are read at import, so an
arm is the environment it runs in (e.g. OFF = NC95_HEAD_DS=0 NC95_RESID_LIVE_ROWS=0 NC95_KERNEL_CONFIG_EXTRA_KIB=0
NC95_DEVPOS_MASK=always vs ON = defaults). On a block subset (gdp + dense, dsa + moe, gdp + moe) plus the MTP layer and
the LM head: prefill the prompt, then eager decode units of rows 1 / 3 / 6 (StepInputs + devpos, _forward_fused_resid,
mtp_x, head_pair on the trunk output). Records the live-row bytes (sha1) of every resid.run / ln.run output, of the
hidden rows, of the head logits and of the gathered greedy pairs. `--cmp a.json b.json` compares two dumps.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so python .../cand_e2e_sim.py --out on.json
    NC95_HEAD_DS=0 ... python .../cand_e2e_sim.py --out off.json
    python .../cand_e2e_sim.py --cmp off.json on.json
"""

import argparse
import hashlib
import json
import os
import sys
import time

import torch

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"
KNOBS = ("NC95_HEAD_DS", "NC95_RESID_LIVE_ROWS", "NC95_KERNEL_CONFIG_EXTRA_KIB", "NC95_DEVPOS_MASK")


def cmp(fa, fb):
    a, b = json.load(open(fa)), json.load(open(fb))
    out = {"a": fa, "b": fb, "env_a": a["env"], "env_b": b["env"]}
    for k in ("prefill_calls", "calls", "units"):
        out[f"{k}_equal"] = a[k] == b[k]
        out[f"{k}_n"] = len(a[k]) if isinstance(a[k], list) else a[k]
    out["first_call_diff"] = next((i for i, (x, y) in enumerate(zip(a["calls"], b["calls"])) if x != y), None)
    out["ok"] = all(out[f"{k}_equal"] for k in ("prefill_calls", "calls", "units")) and len(a["units"]) > 0
    print(json.dumps(out, indent=1))
    return 0 if out["ok"] else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--cmp", nargs=2)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--blocks", type=int, nargs="*", default=[0, 3, 4])
    ap.add_argument("--prompt-len", type=int, default=40)
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 6])
    ap.add_argument("--max-ctx", type=int, default=1024)
    a = ap.parse_args()
    if a.cmp:
        sys.exit(cmp(*a.cmp))
    from models.demos.blackhole.nc95.tools.common import load_avg
    from models.demos.blackhole.nc95.tt import runtime as R

    toks = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"]
    prompt = toks[: a.prompt_len]
    P = len(prompt)
    out = {"args": vars(a), "env": {k: os.environ.get(k) for k in KNOBS}, "load_start": load_avg()}
    mesh = R.open_mesh(a.tp)
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import StepInputs, bucket
    from models.demos.blackhole.nc95.tt.fused import ln, resid
    from models.demos.blackhole.nc95.tt.model import NC95Device

    rec = []

    def live_bytes(t):
        if isinstance(t, tuple):  # N29: (dram, activation shard) pairs
            return [live_bytes(x) for x in t]
        rows = int(tuple(t.shape)[-2])
        parts = []
        for d in ttnn.get_device_tensors(t):
            x = d.cpu().to_torch_with_padded_shape()[..., :rows, : int(tuple(t.shape)[-1])].contiguous()
            v = x.view(torch.int16 if x.dtype == torch.bfloat16 else torch.int32) if x.is_floating_point() else x
            parts.append(hashlib.sha1(v.numpy().tobytes()).hexdigest()[:16])
        return parts

    o_run, o_ln = resid.run, ln.run

    def run_hook(S, **kw):
        Sn, outs = o_run(S, **kw)
        rec.append(("resid", int(tuple(S.shape)[-2]), live_bytes(Sn) if Sn is not None else None, [live_bytes(o) for o in outs]))
        return Sn, outs

    def ln_hook(x, *args, **kw):
        y = o_ln(x, *args, **kw)
        rec.append(("ln", int(tuple(x.shape)[-2]), None, [live_bytes(y)]))
        return y

    resid.run, ln.run = run_hook, ln_hook
    t0 = time.time()
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, blocks=a.blocks, load_mtp=True, load_head=True)
        out["head_ds"] = bool(getattr(m, "head_ds", False))
        out["ring_kib"] = getattr(mesh, "nc95_kernel_config_extra_kib", None)
        st = m.new_state(mtp=True)
        from models.demos.blackhole.nc95.tt.dsa import DSALayer
        smax = DSALayer.smax(next(v for v in st["layers"].values() if "ik" in v))
        key_ar = m.key_arange(smax)
        m.reset_state(st)
        r = m.prefill(prompt, st, mtp=False)
        out["prefill_ret"] = repr(r[0]) if isinstance(r, tuple) and not isinstance(r[0], ttnn.Tensor) else None
        out["prefill_calls"] = [list(x) for x in rec]
        rec.clear()
        p = P
        units = []
        for R_ in a.rows:
            inp = StepInputs(m, R_)
            inp.set(m.emb[torch.tensor(toks[p:p + R_])].float(), p)
            dp = inp.devpos(key_ar, bucket(p + R_, smax))
            out.setdefault("mask_built", []).append(dp.mask is not None)
            S = ttnn.multiply(inp.x, m.ones3)
            h = m._forward_fused_resid(S, st, dp)
            g = m.mtp_x(inp.x, h, st, dp)
            lg, pair = m.head_pair(h)
            pr = ttnn.get_device_tensors(pair)[0].cpu().to_torch()
            units.append({"rows": R_, "h": live_bytes(h), "mtp": live_bytes(g), "lg": live_bytes(lg), "pair": live_bytes(pair),
                          "argmax": pr[..., 1].flatten().tolist()})
            p += R_
        out["calls"] = [list(x) for x in rec]
        out["units"] = units
        out["ok"] = len(units) == len(a.rows)
    finally:
        resid.run, ln.run = o_run, o_ln
        R.close_mesh(mesh)
    out["wall_s"] = round(time.time() - t0, 1)
    out["load_end"] = load_avg()
    print(json.dumps({k: v for k, v in out.items() if k not in ("args", "calls", "prefill_calls")}), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
