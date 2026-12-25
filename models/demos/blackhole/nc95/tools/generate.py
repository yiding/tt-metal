# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Greedy chat generation with the nc95 CPU oracle (batched over prompts), then optional checks:

- `--check-tf`: one teacher-forced pass over prompt + generation; compares the incremental (decode) logits with the
  teacher-forced ones at every generated position (top-1 agreement, max |delta| over the decode top-32 logits);
- `--mtp`: depth-3 greedy chain drafts from the MTP layer on the teacher-forced hiddens, acceptance on the
  generated region (serving KV layout, see NC95.mtp_chain).

Timing: wall and process CPU seconds per prefill token, per decode step (B sequences) and per teacher-forced token.

    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/generate.py --prompts p.json --out out.json
p.json: [{"id": "...", "user": "...", "effort": null|"low"|"high"|"max"}]
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from models.demos.blackhole.nc95.reference.model import NC95, Precision, chain_acceptance  # noqa: E402
from models.demos.blackhole.nc95.tools.common import (
    EOS,
    chat_tokens,
    cpu_seconds,
    decode,
    load_avg,
    rss_gb,
)  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--threads", type=int, default=32)
    ap.add_argument("--ecache", type=int, default=1200, help="expert LRU entries (25 MB each)")
    ap.add_argument("--check-tf", action="store_true")
    ap.add_argument("--mtp", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    prompts = json.load(open(args.prompts))
    log = {"args": vars(args), "load_start": load_avg(), "items": []}
    m = NC95(prec=Precision())
    m.ecache_cap = args.ecache
    m.sel_log = []
    items = []
    for p in prompts:
        ids = chat_tokens(p["user"], p.get("effort"), p.get("system"))
        items.append(
            {"id": p["id"], "prompt_len": len(ids), "prompt": ids, "gen": [], "dec_top": [], "st": m.new_state()}
        )

    # batched prefill of all prompts
    c0, w0 = cpu_seconds(), time.time()
    hs = m.forward_multi([(it["prompt"], it["st"]) for it in items])
    pre_wall, pre_cpu = time.time() - w0, cpu_seconds() - c0
    ntok = sum(it["prompt_len"] for it in items)
    log["prefill"] = {"tokens": ntok, "wall_s": pre_wall, "cpu_s": pre_cpu, "load": load_avg()}
    print(f"prefill {ntok} tok {pre_wall:.1f}s wall {pre_cpu:.0f}s cpu", flush=True)
    for it, h in zip(items, hs):
        lg = F.linear(h[-1:].float(), m.head)[0]
        it["next"] = int(lg.argmax())
        it["dec_top"].append(lg.topk(32))
    pruned_prefill = len(m.sel_log)

    steps = []
    active = [it for it in items]
    for step in range(args.max_new):
        for it in active:
            it["gen"].append(it["next"])
        active = [it for it in active if it["next"] != EOS and len(it["gen"]) < args.max_new]
        if not active:
            break
        c0, w0 = cpu_seconds(), time.time()
        hs = m.forward_multi([([it["next"]], it["st"]) for it in active])
        for it, h in zip(active, hs):
            lg = F.linear(h.float(), m.head)[0]
            it["next"] = int(lg.argmax())
            it["dec_top"].append(lg.topk(32))
        steps.append((len(active), time.time() - w0, cpu_seconds() - c0))
        if step % 50 == 0:
            print(f"step {step} B={len(active)} {steps[-1][1]:.2f}s load {load_avg()} rss {rss_gb():.1f}GB", flush=True)
    dec_tok = sum(b for b, _, _ in steps)
    log["decode"] = {
        "steps": len(steps),
        "tokens": dec_tok,
        "wall_s": sum(w for _, w, _ in steps),
        "cpu_s": sum(c for _, _, c in steps),
        "wall_s_per_step_by_B": {
            str(b): sum(w for bb, w, _ in steps if bb == b) / max(1, sum(1 for bb, _, _ in steps if bb == b))
            for b in sorted({b for b, _, _ in steps})
        },
        "ecache": args.ecache,
        "load": load_avg(),
        "pruned_chunks_prefill": pruned_prefill,
        "pruned_chunks_decode": len(m.sel_log) - pruned_prefill,
        "sel_log_sample": m.sel_log[:3] + m.sel_log[-3:],
    }
    print(json.dumps(log["decode"]), flush=True)

    if args.check_tf or args.mtp:
        m.ecache_cap = 0
        m.ecache.clear()
        seqs = [it["prompt"] + it["gen"] for it in items]
        c0, w0 = cpu_seconds(), time.time()
        hs = m.forward_multi([(s, m.new_state()) for s in seqs])
        tf_tok = sum(len(s) for s in seqs)
        log["teacher_forced"] = {
            "tokens": tf_tok,
            "wall_s": time.time() - w0,
            "cpu_s": cpu_seconds() - c0,
            "load": load_avg(),
        }
        print(json.dumps(log["teacher_forced"]), flush=True)
        for it, h, s in zip(items, hs, seqs):
            P = it["prompt_len"]
            n = len(it["gen"])
            # logits at positions P-1 .. P+n-2 predict gen[0..n-1]; dec_top[j] is the decode-time top-32 there
            lg = F.linear(h[P - 1 : P - 1 + n].float(), m.head)
            agree, maxd = 0, 0.0
            for j in range(n):
                vals, idx = it["dec_top"][j]
                agree += int(lg[j].argmax()) == int(idx[0])
                maxd = max(maxd, float((lg[j, idx] - vals).abs().max()))
            it["tf_vs_decode"] = {"positions": n, "top1_agree": agree / max(1, n), "max_abs_top32": maxd}
            if args.mtp:
                c0, w0 = cpu_seconds(), time.time()
                drafts = m.mtp_chain(s, h)
                it["mtp"] = {
                    "generated": chain_acceptance(drafts, s, start=P - 1),
                    "all": chain_acceptance(drafts, s, start=0),
                    "wall_s": time.time() - w0,
                }
                print(it["id"], json.dumps(it["mtp"]), flush=True)
    for it in items:
        text = decode(it["gen"])
        log["items"].append(
            {
                "id": it["id"],
                "prompt_len": it["prompt_len"],
                "gen_len": len(it["gen"]),
                "eos": bool(it["gen"]) and it["gen"][-1] == EOS,
                "gen": it["gen"],
                "text": text,
                **{k: it[k] for k in ("tf_vs_decode", "mtp") if k in it},
            }
        )
        print(f"=== {it['id']} ({len(it['gen'])} tok)\n{text}\n", flush=True)
    log["load_end"] = load_avg()
    log["rss_gb"] = rss_gb()
    with open(args.out, "w") as f:
        json.dump(log, f, indent=1)


if __name__ == "__main__":
    main()
