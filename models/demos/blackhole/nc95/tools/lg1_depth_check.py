# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""LG1 card check: are continuation logits at depth one of many equivalent roundings, or is one route off?
On the served open (tools/common.serve_open, as tools/n35_fronts_replay.py), source src (dp11 prompts):

  sweep   row P-1 logits (host-fallback head, fp32) of cold src[:P] and of continuations src[:s] -> src[:P] for each
          start s (n35_fronts_replay's run: prefill to s, drafter row s-1, prefill to P), plus plain decode: cold
          src[:D], then the plain Decoder teacher-forced row by row over src[D:P] (row P-1's logits from the last step).
          Pairwise KL / |dlogit| / top-1 of every route against cold and against each other.
  dist    all rows' logits from --dist-from on, of src[:Q] teacher-forced in the serving passes (forward_x +
          pass_pos, as tools/n3_tf.py): cold, and continuations from each --dist-starts start (passes [0, s) then
          [s, Q)). Per row KL(cold || s_i), KL(s_i || s_j): mean / median / p99 / max, top-1 agreement.

    python models/demos/blackhole/nc95/tools/lg1_depth_check.py --prompts .../prompts.json --src ctx262k \\
        --max-ctx 262144 --sweep 32809 32768 32776 32777 32778 32800 32808 --decode-from 32768 \\
        --dist 34800 --dist-from 32832 --dist-starts 32777 32800 --out r.json
Exit 0 when everything ran (a diagnostic; the numbers carry no verdict), 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg, serve_open
from models.demos.blackhole.nc95.tools.n35_fronts_replay import stats
from models.demos.blackhole.nc95.tt import runtime as R


def kl_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """per-row KL(a || b) of logits [n, V]"""
    pa, pb = a.double().log_softmax(-1), b.double().log_softmax(-1)
    return (pa.exp() * (pa - pb)).sum(-1)


def summ(x: torch.Tensor) -> dict:
    x = x.double()
    return {"mean": float(x.mean()), "median": float(x.median()), "p99": float(x.quantile(0.99)), "max": float(x.max()),
            "argmax_row": int(x.argmax())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--src", default="ctx262k")
    ap.add_argument("--max-ctx", type=int, default=262144)
    ap.add_argument("--seg", type=int, default=None)
    ap.add_argument("--skip-sweep", action="store_true")
    ap.add_argument("--sweep", nargs="*", type=int, default=[], help="P then starts")
    ap.add_argument("--decode-from", type=int, default=None)
    ap.add_argument("--dist", type=int, default=None, help="Q: teacher-forced rows up to Q")
    ap.add_argument("--dist-from", type=int, default=None)
    ap.add_argument("--dist-starts", nargs="*", type=int, default=[])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = {p["id"]: p["tokens"] for p in json.load(open(a.prompts))}[a.src]
    out = {"args": vars(a), "load_start": load_avg(), "sweep": {}, "dist": {}, "ok": True}
    t_all = time.time()
    mesh = R.open_mesh(2)  # before the model modules (TP assert)
    import ttnn

    from models.demos.blackhole.nc95.tools.nc95_vllm import host_logits
    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.model import NC95Device
    from models.demos.blackhole.nc95.tt.sampling import SamplingParams

    LP = SamplingParams(temperature=1.0, top_p=0.5, seed=0)  # the host fallback kind (NC95DeviceBackend.logits_params)
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx)
        st = m.new_state()
        spec, dec = SpecDecoder(m, st), Decoder(m, st)
        serve_open(m, [st], [spec, dec], seg=a.seg, out=out, rollback=True)
        mesh.set_program_cache_misses_allowed(True)  # diagnostic
        seg = a.seg or (m.serving["seg"] if getattr(m, "serving", None) else m.prefill_seg())
        out["seg"] = seg

        def cont(s, P):
            m.reset_state(st)
            if s > 0:
                m.prefill(src[:s], st, seg=seg, mtp=True)
                m.mtp_row(st, s - 1, src[s], st["h_last"], seg=seg)
            with host_logits() as got:
                m.prefill(src[:P], st, seg=seg, mtp=True, params=LP)
            ttnn.synchronize_device(mesh)
            return got[-1]

        if a.sweep and not a.skip_sweep:
            P, starts = a.sweep[0], a.sweep[1:]
            routes = {}
            tb = time.time()
            routes["cold"] = cont(0, P)
            out["sweep"]["cold_s"] = round(time.time() - tb, 1)
            for s in starts:
                tb = time.time()
                routes[f"s{s}"] = cont(s, P)
                print("sweep", s, f"{time.time() - tb:.1f} s", flush=True)
            if a.decode_from is not None:
                D = a.decode_from
                tb = time.time()
                m.reset_state(st)
                m.prefill(src[:D], st, seg=seg, mtp=False)
                with host_logits() as got:
                    for p in range(D, P):
                        dec.step([src[p]], p, params=LP)
                ttnn.synchronize_device(mesh)
                routes[f"decode{D}"] = got[-1]
                out["sweep"]["decode_steps"] = P - D
                out["sweep"]["decode_s"] = round(time.time() - tb, 1)
            names = list(routes)
            out["sweep"]["P"] = P
            out["sweep"]["vs_cold"] = {k: stats(routes["cold"], routes[k]) for k in names[1:]}
            out["sweep"]["pairs_kl"] = {f"{x}|{y}": float(kl_rows(routes[x][None], routes[y][None])[0])
                                       for i, x in enumerate(names) for y in names[i + 1:]}
            out["sweep"]["top1"] = {k: int(v.argmax()) for k, v in routes.items()}
            torch.save(routes, a.out.replace(".json", "_sweep_logits.pt"))
            for k, v in out["sweep"]["vs_cold"].items():
                print("vs cold", k, json.dumps({x: v[x] for x in ("kl_cold_cont", "dlogit_cold_top1", "max_abs_dlogit")}), flush=True)

        if a.dist:
            # through prefill itself (its memory steps: N33 frees / embedding release); forward_x is wrapped to copy
            # the readout rows >= R0 to the host; logits are a host step (tools/lg1_dist_logits.py, CPU head)
            Q, R0 = a.dist, a.dist_from
            fx = M.NC95Device.forward_x
            cap = {"on": False, "rows": {}}

            def fwd(self, x, st_, pos, *args, **kw):
                h = fx(self, x, st_, pos, *args, **kw)
                if not cap["on"] or not hasattr(pos, "nreal"):  # prefill passes only (PrefillPos)
                    return h
                a0, f, n = int(pos), int(pos.front), int(pos.nreal)  # real rows f..n-1 = positions a0+f..a0+n-1
                lo, hi = max(a0 + f, R0), a0 + n
                if hi > lo:
                    hh = R.to_host(h, mesh).reshape(int(tuple(h.shape)[-2]), -1)  # as tools/n3_tf.py
                    for p in range(lo, hi):
                        cap["rows"][p] = hh[p - a0].clone()
                return h

            M.NC95Device.forward_x = fwd
            hid = {}
            try:
                for s in [0, *a.dist_starts]:
                    tb = time.time()
                    m.reset_state(st)
                    if s > 0:
                        m.prefill(src[:s], st, seg=seg, mtp=True)
                        m.mtp_row(st, s - 1, src[s], st["h_last"], seg=seg)
                    cap["on"], cap["rows"] = True, {}
                    t0 = m.prefill(src[:Q], st, seg=seg, mtp=True)[0]
                    cap["on"] = False
                    ttnn.synchronize_device(mesh)
                    rows = sorted(cap["rows"])
                    assert rows == list(range(R0, Q)), (rows[:3], rows[-3:], len(rows))
                    name = "cold" if s == 0 else f"s{s}"
                    hid[name] = torch.stack([cap["rows"][p] for p in rows])
                    out["dist"][name] = {"t0": int(t0), "rows": len(rows), "s": round(time.time() - tb, 1)}
                    print("dist arm", name, tuple(hid[name].shape), f"{time.time() - tb:.1f} s", flush=True)
            finally:
                M.NC95Device.forward_x = fx
            out["dist"]["first_pos"], out["dist"]["Q"] = R0, Q
            torch.save(hid, a.out.replace(".json", "_dist_hidden.pt"))
    except Exception as e:  # noqa: BLE001
        import traceback

        out["ok"] = False
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()
        print("FAIL", out["error"], flush=True)
    finally:
        out["wall_s"] = round(time.time() - t_all, 1)
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
