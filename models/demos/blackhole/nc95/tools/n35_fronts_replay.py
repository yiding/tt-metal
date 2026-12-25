# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35 diagnostic: continuation prefill (continue src[:s] -> src[:P]) against the cold prefill of src[:P], scored on
the last row's fp32 logits (the host-fallback head, tools/nc95_vllm.host_logits) instead of the first token only.

Rows scored by default are ASSISTANT rows (--seq asst): the sequence is LG1's (tools/lg1_asst_check.sequence(turn1)):
the ctx32k prompt + turn 0's greedy reply + turn 1's 300 user tokens + its reply (33372 tokens), and every default
case puts row P-1 inside a reply. Why: LG1 (nc95 milestone 1 plan, 2026-12-22 06:31 / 06:49 UTC; validation/nc95-lg1
depth.json, asst.json) found that the large cold-vs-continuation differences (post3b: 32777 -> 32809 KL 9.4) sit on
user-text rows (ctx262k = ctx32k's prompt repeated), which every route predicts poorly, plain decode and the CPU oracle
included (oracle NLL 4-6 per token on 'long''s user part vs 0.19 on its assistant part): they magnify rounding and
cannot rank routes. On the 320 reply rows all four continuations and decode agree with cold to KL mean 0.0019-0.0037
(max 0.098 cold vs continuation), top-1 97.5-99.1%. The default P (32855, 33264) are low-confidence reply rows (cold
top-1 p 0.31 / 0.30) where LG1 measured KL <= 0.033 for every start, so the limits below have room.
--seq prompt --src ID scores the last prompt row of a bench prompt instead (the old cases: user-text rows, expected to
exceed the limits at depth; a diagnostic, not a gate).

Per case: greedy t0 of both (device head, params None, as the gate), the cold run's top-1 / top-2 logit gap, the
continuation's, KL(cold || cont) and max |logit diff| at row P-1, and whether the host argmax matches the device t0.
Cases: --cases s:P ... and --sweep P s1 s2 ... (one P, many starts: front / start-row dependence); with none of
--cases / --sweep / --floor and --seq asst: LG1's starts 32700 32745 32751 32813 plus the grid start 32768 (bitwise)
at each default P.
--floor P ...: the row-form floor with no cached start: row P-1 of cold src[:P] vs of cold src[:P + delta] (both
through m.prefill with row P-1 picked from its pass), with a control: the P side vs the plain cold prefill's last row
(the same computation: expected bitwise).
A run does a cold prefill of src[:P] twice and the prefix + continuation twice (params None, then the logits params).

  python models/demos/blackhole/nc95/tools/n35_fronts_replay.py --out r.json        # assistant rows, defaults
  python models/demos/blackhole/nc95/tools/n35_fronts_replay.py --seq prompt --prompts .../prompts.json \
      --src ctx262k --max-ctx 262144 --cases 1144:1145 1006:9238 --sweep 1145 1 32 1120 1121 1144 --out r.json
Verdict (verdict()): a floor pair or a grid start (s % seg == 0) must be bitwise (and the floor's control); any other
case FAILs on KL(cold || cont) > --kl-max (0.1) or the cold top-1 logit down by more than --drop-max (2.0) in the
continuation. Exit 0 iff every case ran and none failed (out["bad"] lists the failures). Each case records its
row_role (assistant / prompt).
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg, serve_open
from models.demos.blackhole.nc95.tt import runtime as R


def stats(lc: torch.Tensor, lk: torch.Tensor) -> dict:
    """lc: cold logits, lk: continuation logits (fp32, full vocab)"""
    tc, ic = lc.topk(2)
    tk, ik = lk.topk(2)
    pc, pk = torch.log_softmax(lc.double(), -1), torch.log_softmax(lk.double(), -1)
    kl = float((pc.exp() * (pc - pk)).sum())
    return {"cold_top2": [int(ic[0]), int(ic[1])], "cold_gap": float(tc[0] - tc[1]),
            "cont_top2": [int(ik[0]), int(ik[1])], "cont_gap": float(tk[0] - tk[1]),
            "kl_cold_cont": kl, "max_abs_dlogit": float((lc - lk).abs().max()),
            "dlogit_cold_top1": float(lk[ic[0]] - lc[ic[0]]), "p_cold_top1": float(pc[ic[0]].exp())}


def verdict(r: dict, seg: int, kl_max: float = 0.1, drop_max: float = 2.0) -> list[str]:
    """the failures of one replay record (empty: within the limits)"""
    if r["kind"] == "floor":
        bad = [] if r["max_abs_dlogit"] == 0 else [f"floor P {r['P']}: rows differ (max |dlogit| {r['max_abs_dlogit']:.3g})"]
        if r.get("control_vs_host_head_max_abs", 0) != 0:
            bad.append(f"floor P {r['P']}: control differs ({r['control_vs_host_head_max_abs']:.3g})")
        return bad
    what = f"{r['kind']} {r['start']}->{r['P']}"
    if r["start"] % seg == 0:
        return [] if r["max_abs_dlogit"] == 0 and r["t0_equal"] else [f"{what}: grid start not bitwise"]
    bad = []
    if r["kl_cold_cont"] > kl_max:
        bad.append(f"{what}: KL {r['kl_cold_cont']:.3g} > {kl_max}")
    if r["dlogit_cold_top1"] < -drop_max:
        bad.append(f"{what}: cold top-1 logit down {-r['dlogit_cold_top1']:.3g} > {drop_max}")
    return bad


ASST_P = (32855, 33264)  # row P-1: low-confidence reply rows (turn 0, turn 1) in LG1's sequence
ASST_STARTS = (32700, 32745, 32751, 32768, 32813)  # LG1's starts + the grid start (bitwise)


def default_cases() -> list[str]:
    return [f"{s}:{P}" for P in ASST_P for s in ASST_STARTS]


def load_seq(a) -> tuple[list[int], set[int]]:
    """the token sequence and its assistant rows (row r predicts token r + 1)"""
    if a.seq == "asst":
        from models.demos.blackhole.nc95.tools.lg1_asst_check import sequence

        seq, rows = sequence(True)
        return seq, set(rows)
    if not a.prompts:
        raise SystemExit("--seq prompt needs --prompts")
    return {p["id"]: p["tokens"] for p in json.load(open(a.prompts))}[a.src], set()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", choices=["asst", "prompt"], default="asst",
                    help="asst: LG1's ctx32k two-turn sequence, assistant rows; prompt: --prompts / --src")
    ap.add_argument("--prompts", default=None)
    ap.add_argument("--src", default="ctx262k")
    ap.add_argument("--max-ctx", type=int, default=None, help="default 40960 (asst) / 262144 (prompt)")
    ap.add_argument("--seg", type=int, default=None)
    ap.add_argument("--cases", nargs="*", default=[])
    ap.add_argument("--sweep", nargs="*", type=int, default=[], help="P then starts")
    ap.add_argument("--floor", nargs="*", type=int, default=[],
                    help="floor pairs: row P-1 of cold src[:P] vs of cold src[:P + --floor-delta] (no cached start)")
    ap.add_argument("--floor-delta", type=int, default=300)
    ap.add_argument("--kl-max", type=float, default=0.1)
    ap.add_argument("--drop-max", type=float, default=2.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.max_ctx is None:
        a.max_ctx = 40960 if a.seq == "asst" else 262144
    if a.seq == "asst" and not (a.cases or a.sweep or a.floor):
        a.cases = default_cases()
    src, asst_rows = load_seq(a)
    cases = [tuple(int(x) for x in c.split(":")) + ("case",) for c in a.cases]
    if a.sweep:
        cases += [(s, a.sweep[0], "sweep") for s in a.sweep[1:]]
    out = {"args": vars(a), "load_start": load_avg(), "cases": [], "ok": True, "bad": []}
    t_all = time.time()
    mesh = R.open_mesh(2)  # before the model modules (TP assert)
    import ttnn

    from models.demos.blackhole.nc95.tools.nc95_vllm import host_logits
    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.model import NC95Device
    from models.demos.blackhole.nc95.tt.sampling import SamplingParams

    LP = SamplingParams(temperature=1.0, top_p=0.5, seed=0)  # the host fallback kind (NC95DeviceBackend.logits_params)
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx)
        st = m.new_state()
        spec, dec = SpecDecoder(m, st), Decoder(m, st)
        serve_open(m, [st], [spec, dec], seg=a.seg, out=out, rollback=True)
        mesh.set_program_cache_misses_allowed(True)  # diagnostic: misses recorded per case, not thrown
        seg = a.seg or (m.serving["seg"] if getattr(m, "serving", None) else m.prefill_seg())
        out["seg"] = seg

        def run(s, P, params):
            m.reset_state(st)
            if s > 0:
                m.prefill(src[:s], st, seg=seg, mtp=True)
                m.mtp_row(st, s - 1, src[s], st["h_last"], seg=seg)
            if params is None:
                t0, _ = m.prefill(src[:P], st, seg=seg, mtp=True)
                ttnn.synchronize_device(mesh)
                return int(t0)
            with host_logits() as got:
                m.prefill(src[:P], st, seg=seg, mtp=True, params=params)
            ttnn.synchronize_device(mesh)
            return got[-1]

        def cold_row(P2, row):
            """fp32 logits of `row` in a cold prefill of src[:P2] (m.prefill as served, embedding eviction included):
            forward_x is wrapped to pick that row's hidden from the pass holding it (row_pick, as the last row's) and
            run the same host-fallback head as the cold prefill's last row (sample_first under the logits params)"""
            from models.demos.blackhole.nc95.tt.fused import row_pick

            real, got = m.forward_x, []

            def fx(x, st_, pos, *args, **kw):
                h = real(x, st_, pos, *args, **kw)
                a0, n = int(pos), int(getattr(pos, "nreal", 0))
                if a0 + getattr(pos, "front", 0) <= row < a0 + n:
                    hl = row_pick.run(h, row - a0)
                    with host_logits() as lg:
                        m.sample_first(hl, LP, row + 1)
                    ttnn.deallocate(hl)
                    got.append(lg[-1])
                return h

            m.reset_state(st)
            m.forward_x = fx
            try:
                m.prefill(src[:P2], st, seg=seg, mtp=True)
            finally:
                m.forward_x = real
            ttnn.synchronize_device(mesh)
            if len(got) != 1:
                raise ValueError(("row not picked once", P2, row, len(got)))
            return got[0]

        cold_cache = {}
        for P in a.floor:  # cold at P vs cold at P + delta, row P-1 (two pass forms, no cached start)
            tb = time.time()
            try:
                ls, ll = cold_row(P, P - 1), cold_row(min(len(src), P + a.floor_delta), P - 1)
            except Exception as e:  # noqa: BLE001 (the replay cases below still run)
                out["ok"] = False
                out.setdefault("floor_errors", []).append(f"{P}: {type(e).__name__}: {e}")
                print("floor FAIL", P, type(e).__name__, e, flush=True)
                continue
            r = {"kind": "floor", "P": P, "P2": min(len(src), P + a.floor_delta), "row": P - 1,
                 "row_role": "assistant" if P - 1 in asst_rows else "prompt"}
            r.update(stats(ls, ll))
            if P not in cold_cache:  # control: this head form vs the host-fallback head of a cold prefill at P
                cold_cache[P] = (run(0, P, None), run(0, P, LP))
            r["control_vs_host_head_max_abs"] = float((ls - cold_cache[P][1]).abs().max())
            r["control_argmax_eq_device_t0"] = int(ls.argmax()) == cold_cache[P][0]
            r["s"] = round(time.time() - tb, 2)
            out["cases"].append(r)
            print("case", json.dumps(r), flush=True)
        for s, P, kind in cases:
            e0 = int(mesh.num_program_cache_entries())
            tb = time.time()
            if P not in cold_cache:
                cold_cache[P] = (run(0, P, None), run(0, P, LP))
            t0c, lc = cold_cache[P]
            t0k, lk = run(s, P, None), run(s, P, LP)
            r = {"kind": kind, "start": s, "front": s % 32, "P": P, "suffix": P - s, "t0_cold": t0c, "t0_cont": t0k,
                 "t0_equal": t0c == t0k, "host_argmax_eq_device": [int(lc.argmax()) == t0c, int(lk.argmax()) == t0k],
                 "row_role": "assistant" if P - 1 in asst_rows else "prompt"}
            r.update(stats(lc, lk))
            r["new_programs"] = int(mesh.num_program_cache_entries()) - e0
            r["s"] = round(time.time() - tb, 2)
            out["cases"].append(r)
            print("case", json.dumps(r), flush=True)
    except Exception as e:  # noqa: BLE001
        import traceback

        out["ok"] = False
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()
        print("FAIL", out["error"], flush=True)
    finally:
        seg_ = out.get("seg") or 8192
        out["bad"] = [b for r in out["cases"] for b in verdict(r, seg_, a.kl_max, a.drop_max)]
        if out["bad"]:
            out["ok"] = False
        print("ALL OK" if out["ok"] else f"FAIL {out['bad'][:12]}", flush=True)
        out["wall_s"] = round(time.time() - t_all, 1)
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
