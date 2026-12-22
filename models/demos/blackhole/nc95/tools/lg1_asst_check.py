# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""LG1 card check on ASSISTANT rows: do continuation routes and cold agree where the model predicts its own reply?

User-text rows (a repeated document, raw user slices) are rows this model predicts poorly for every route and the
CPU oracle alike (oracle NLL 4-6 per token on 'long''s user part, 0.19 on its assistant part); they magnify any
rounding difference and cannot rank routes. This check scores only the rows that predict assistant reply tokens.

Sequence (n35_turns completions history): ctx32k prompt (32752 tokens, ends with the user turn's end) + turn 0's greedy
reply ids, then (--turn1) turn 1's 300 user tokens (the n35_turns rule: src[(P_len * 7 + j) % len(src)]) + its reply.
Routes, each giving device-head fp32 logits for every assistant row:
  cold      one prefill of the whole sequence
  s<start>  prefill to start (+ the drafter row start-1, as the prefix cache), then the continuation to the end
  decode    cold prefill of the prompt, then the plain Decoder teacher-forced row by row over the rest
Per route: NLL of the reply tokens, top-1 = reply token; per pair: KL (mean / median / p99 / max), top-1 agreement.

    python models/demos/blackhole/nc95/tools/lg1_asst_check.py --max-ctx 40960 --starts 32700 32745 32751 32813 \\
        --turn1 --out r.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg, serve_open
from models.demos.blackhole.nc95.tt import runtime as R

PROMPTS = "/data/q38fn-ws/validation/nc95-n22/bench_prompts.json"
TURNS = "/data/q38fn-ws/validation/nc95-n35/turns_post3_o1_g.json"


def sequence(turn1: bool):
    P = {p["id"]: p for p in json.load(open(PROMPTS))}
    t = json.load(open(TURNS))
    args, turns = t["args"], t["turns"]["ctx32k"]
    assert args["api"] == "completions" and args["user_from"] == "ctx32k"
    seq = list(P["ctx32k"]["tokens"])
    src = P[args["user_from"]]["tokens"][1:]
    rows = []  # rows that predict an assistant token (row r predicts token r + 1)
    for k in range(2 if turn1 else 1):
        tk = turns[k]
        assert tk["prompt_len"] == len(seq), (k, tk["prompt_len"], len(seq))
        rows += list(range(len(seq) - 1, len(seq) - 1 + len(tk["ids"])))
        seq += list(tk["ids"])
        if k + 1 < (2 if turn1 else 1):
            P_len = tk["prompt_len"]
            seq += [src[(P_len * 7 + j) % len(src)] for j in range(args["user_tokens"])]
    return seq, rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-ctx", type=int, default=40960)
    ap.add_argument("--seg", type=int, default=None)
    ap.add_argument("--starts", nargs="*", type=int, default=[32700, 32745, 32751, 32813])
    ap.add_argument("--turn1", action="store_true")
    ap.add_argument("--no-decode", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seq, rows = sequence(a.turn1)
    N, need = len(seq), set(rows)
    out = {"args": vars(a), "load_start": load_avg(), "n": N, "rows": [rows[0], rows[-1], len(rows)], "routes": {},
           "pairs": {}, "ok": True}
    t_all = time.time()
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tools.nc95_vllm import host_logits
    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.model import NC95Device
    from models.demos.blackhole.nc95.tt.sampling import SamplingParams

    LP = SamplingParams(temperature=1.0, top_p=0.5, seed=0)  # the host fallback kind: its fp32 logits are captured
    lg = {}
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx)
        st = m.new_state()
        spec, dec = SpecDecoder(m, st), Decoder(m, st)
        serve_open(m, [st], [spec, dec], seg=a.seg, out=out, rollback=True)
        mesh.set_program_cache_misses_allowed(True)  # diagnostic
        seg = a.seg or (m.serving["seg"] if getattr(m, "serving", None) else m.prefill_seg())
        out["seg"] = seg
        fx = M.NC95Device.forward_x
        cap = {"on": False, "rows": {}}

        def fwd(self, x, st_, pos, *args, **kw):
            h = fx(self, x, st_, pos, *args, **kw)
            if not cap["on"] or not hasattr(pos, "nreal"):  # prefill passes only (PrefillPos)
                return h
            a0, f, n = int(pos), int(pos.front), int(pos.nreal)
            want = [p for p in range(a0 + f, a0 + n) if p in need]
            if want:
                r0, r1 = (want[0] - a0) // 32 * 32, -(-(want[-1] + 1 - a0) // 32) * 32
                F = int(tuple(h.shape)[-2])
                whole = (r0, r1) == (0, F)  # (a whole-tensor slice may hand back h itself: never free it)
                hs = h if whole else ttnn.slice(h, [0, 0, r0, 0], [1, 1, r1, self.d.dim])
                L = self.logits(hs)
                if not whole and hs.buffer_address() != h.buffer_address():
                    ttnn.deallocate(hs)
                for p in want:
                    cap["rows"][p] = L[p - a0 - r0].clone()
            return h

        M.NC95Device.forward_x = fwd
        try:
            for s in [0, *a.starts]:
                tb = time.time()
                m.reset_state(st)
                cap["on"], cap["rows"] = True, {}
                if s > 0:
                    m.prefill(seq[:s], st, seg=seg, mtp=True)
                    m.mtp_row(st, s - 1, seq[s], st["h_last"], seg=seg)
                m.prefill(seq, st, seg=seg, mtp=True)
                cap["on"] = False
                ttnn.synchronize_device(mesh)
                assert sorted(cap["rows"]) == rows, (len(cap["rows"]), len(rows))
                name = "cold" if s == 0 else f"s{s}"
                lg[name] = torch.stack([cap["rows"][p] for p in rows])
                out["routes"][name] = {"s": round(time.time() - tb, 1)}
                print("route", name, f"{time.time() - tb:.1f} s", flush=True)
        finally:
            M.NC95Device.forward_x = fx
        if not a.no_decode:
            tb = time.time()
            m.reset_state(st)
            D = rows[0] + 1  # the prompt: rows < D prefilled cold, then one decode row per token
            got_rows = {}
            with host_logits() as got:
                m.prefill(seq[:D], st, seg=seg, mtp=False, params=LP)
                got_rows[D - 1] = got[-1]
                for p in range(D, rows[-1] + 1):
                    dec.step([seq[p]], p, params=LP)
                    if p in need:
                        got_rows[p] = got[-1]
            ttnn.synchronize_device(mesh)
            lg["decode"] = torch.stack([got_rows[p] for p in rows])
            out["routes"]["decode"] = {"s": round(time.time() - tb, 1), "steps": rows[-1] + 1 - D}
            print("route decode", f"{time.time() - tb:.1f} s", flush=True)
    except Exception as e:  # noqa: BLE001
        import traceback

        out["ok"] = False
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()
        print("FAIL", out["error"], flush=True)
    finally:
        R.close_mesh(mesh)
    # host: scores (after the cards are released)
    tgt = torch.tensor([seq[p + 1] for p in rows])
    lp = {k: v.double().log_softmax(-1) for k, v in lg.items()}
    for k, v in lp.items():
        nll = -v.gather(1, tgt[:, None])[:, 0]
        out["routes"][k].update({"nll_mean": float(nll.mean()), "nll_max": float(nll.max()),
                                 "top1_is_reply": float((v.argmax(-1) == tgt).double().mean())})
        print("route", k, json.dumps(out["routes"][k]), flush=True)
    names = list(lp)
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            A, B = lp[x], lp[y]
            kl = (A.exp() * (A - B)).sum(-1)
            out["pairs"][f"{x}||{y}"] = {"kl_mean": float(kl.mean()), "kl_median": float(kl.median()),
                                         "kl_p99": float(kl.quantile(0.99)), "kl_max": float(kl.max()),
                                         "kl_argmax_row": rows[int(kl.argmax())],
                                         "top1_agree": float((A.argmax(-1) == B.argmax(-1)).double().mean()),
                                         "bitwise_rows": int((lg[x] == lg[y]).all(-1).sum())}
            print("pair", x, y, json.dumps(out["pairs"][f"{x}||{y}"]), flush=True)
    out["wall_s"] = round(time.time() - t_all, 1)
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)
    torch.save({k: v.to(torch.bfloat16) for k, v in lg.items()}, a.out.replace(".json", "_logits_bf16.pt"))
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
