# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N3 gates 3-5: greedy chat smoke on the device (prefill + decode with state/KV caches), device MTP drafter
acceptance, and untraced timings.

Prompts: the N0 smoke prompts as tokenised in the N1 corpus (ids capital, math, code, long; `long` is 3416 prompt
tokens, so decode runs the indexer top-2048 path). Each prompt: one prefill from position 0, then greedy decode up
to the oracle's generation length (or EOS); the device tokens are compared with the oracle's greedy tokens (first
divergence). With --mtp the depth-3 drafter runs on the device after every target step (serving KV layout: depth-1
rows permanent, chain rows overwritten by the next step) and acceptance is scored against the device's own tokens.

    /data/tools/tt-hw -n nc95-chat .../hwguard.sh 3600 python models/demos/blackhole/nc95/tools/n3_chat.py --out f.json
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.reference.model import chain_acceptance
from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"
EOS = 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--ids", nargs="*", default=["capital", "math", "code", "long"])
    ap.add_argument("--max-new", type=int, default=0, help="0 = the oracle's generation length")
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--max-ctx", type=int, default=4096)
    a = ap.parse_args()
    corpus = {c["id"]: c for c in json.load(open(CORPUS))}
    t0 = time.time()
    out = {"args": vars(a), "load_start": load_avg(), "items": []}
    mesh = R.open_mesh(a.tp)
    import ttnn

    from models.demos.blackhole.nc95.tt.model import NC95Device

    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, load_mtp=a.mtp)
        out["model_load_s"] = m.load_s
        print("loaded", m.load_s, flush=True)
        for pid in a.ids:
            c = corpus[pid]
            P = c["prompt_len"]
            prompt, ref_gen = c["tokens"][:P], c["tokens"][P:]
            n_new = a.max_new or len(ref_gen)
            st = m.new_state(mtp=a.mtp)
            tb = time.time()
            h = m.forward(prompt, st)
            hl = ttnn.slice(h, [0, 0, P - 1, 0], [1, 1, P, m.d.dim])
            tok = int(m.argmax(hl)[0])
            prefill_s = time.time() - tb
            gen, step_s, mtp_s, drafts = [tok], [], [], []
            h_prev_all = h  # target hiddens of the prompt rows (drafter prefill input)
            for i in range(n_new):
                if a.mtp:
                    tm = time.time()
                    if i == 0:  # drafter prefill: depth-1 entries for prompt positions 0..P-1
                        nxt = prompt[1:] + [tok]
                        g = m.mtp_step(nxt, h_prev_all, st, 0)
                        g = ttnn.slice(g, [0, 0, P - 1, 0], [1, 1, P, m.d.dim])
                        dpos = P - 1
                    else:
                        g = m.mtp_step([tok], hl, st, dpos)
                    chain = [int(m.argmax(g)[0])]
                    for k in range(1, 3):
                        g = m.mtp_step([chain[-1]], g, st, dpos + k)
                        chain.append(int(m.argmax(g)[0]))
                    drafts.append(chain)
                    dpos += 1
                    mtp_s.append(time.time() - tm)
                if tok == EOS or i == n_new - 1:
                    break
                ts = time.time()
                hl = m.forward([tok], st)
                tok = int(m.argmax(hl)[0])
                step_s.append(time.time() - ts)
                gen.append(tok)
            ref = ref_gen[: len(gen)]
            div = next((j for j, (x, y) in enumerate(zip(gen, ref)) if x != y), None)
            item = {"id": pid, "prompt_len": P, "gen": gen, "ref_len": len(ref_gen), "first_div": div,
                    "same_as_oracle": div is None and len(gen) == len(ref_gen),
                    "prefill_s": prefill_s, "prefill_tok_s": P / prefill_s,
                    "decode_ms_median": 1e3 * float(torch.tensor(step_s).median()) if step_s else None,
                    "decode_ms_mean": 1e3 * sum(step_s) / max(1, len(step_s)), "load": load_avg()}
            if a.mtp and drafts:
                seq = prompt + gen
                D = torch.full((len(seq) - 1, 3), -1, dtype=torch.long)
                for j, ch in enumerate(drafts):  # anchor P-1+j drafts tokens P+1+j.., predicted after token P+j
                    D[P - 1 + j] = torch.tensor(ch)
                item["mtp_gen"] = chain_acceptance(D, seq, start=P - 1)
                item["mtp_ms_mean"] = 1e3 * sum(mtp_s[1:]) / max(1, len(mtp_s) - 1)
                item["mtp_prefill_s"] = mtp_s[0]
            out["items"].append(item)
            print(pid, json.dumps({k: v for k, v in item.items() if k != "gen"}), flush=True)
            del st
    finally:
        R.close_mesh(mesh)
    out["wall_s"] = time.time() - t0
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
