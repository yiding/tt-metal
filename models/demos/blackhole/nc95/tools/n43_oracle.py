# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N43 (CPU only): the assistant-row corpus past 2048 keys and its fp32 oracle (same arm as N1 / n5b_oracle_h).

corpus.json = [{"id", "tokens", "rows": [[r0, r1), ...]}]; a row r in `rows` predicts tokens[r + 1], a token the model
itself wrote (LG1: user-text rows say nothing), and r >= 2048 (the select path). Sequences:
- long            the N1 corpus sequence (oracle greedy reply); its oracle hidden is N1's oracle_h/long.pt
- ifb93/195/204   IFBench scouting replies (served, sampled at the model card's settings, thinking on), depth <= 9k
- ctx8k_g/_s, ctx32k_g/_s   the n35_turns conversations: a document prompt + 4 x (160-token reply, 300 user tokens),
                  greedy (O1) and sampled (O3); the two share the prompt, so the oracle runs it once

    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/n43_oracle.py --dir <val dir>/oracle
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

import torch  # noqa: E402

from models.demos.blackhole.nc95.tools.common import chat_tokens, load_avg, rss_gb  # noqa: E402

V = "/data/q38fn-ws/validation"
N1 = f"{V}/nc95-n0/n1"
SELECT_MIN = 2048


def rows_of(spans):
    return [[max(a, SELECT_MIN), b] for a, b in spans if b > max(a, SELECT_MIN)]


def corpus():
    out = []
    c = next(c for c in json.load(open(f"{N1}/corpus.json")) if c["id"] == "long")
    out.append({"id": "long", "group": "long", "tokens": c["tokens"], "rows": rows_of([(c["prompt_len"] - 1, len(c["tokens"]) - 1)])})
    items = {json.loads(l)["id"]: json.loads(l) for l in open(f"{V}/e2/data/ifbench/items.jsonl")}
    for l in open(f"{V}/nc95-ifbscout/ifb_scout_s1.jsonl"):
        d = json.loads(l)
        if d["id"] not in (93, 195, 204):
            continue
        ms = items[d["id"]]["messages"]
        assert len(ms) == 1 and ms[0]["role"] == "user"
        p = chat_tokens(ms[0]["content"], d["effort"])
        assert len(p) == d["prompt_token_ids_len"], (d["id"], len(p), d["prompt_token_ids_len"])
        t = p + d["token_ids"]
        out.append({"id": f"ifb{d['id']}", "group": "ifb", "tokens": t, "rows": rows_of([(len(p) - 1, len(t) - 1)])})
    P = {p["id"]: p["tokens"] for p in json.load(open(f"{V}/nc95-n22/bench_prompts.json"))}
    src = P["ctx32k"][1:]
    for conv in ("ctx8k", "ctx32k"):
        for tag, f in (("g", "turns_post3_o1_g"), ("s", "turns_post3_o3_s")):
            j = json.load(open(f"{V}/nc95-n35/{f}.json"))
            assert j["args"]["api"] == "completions" and j["args"]["user_from"] == "ctx32k"
            t, spans = list(P[conv]), []
            for k, tk in enumerate(j["turns"][conv]):
                if k:
                    n = j["turns"][conv][k - 1]["prompt_len"]
                    t += [src[(n * 7 + i) % len(src)] for i in range(j["args"]["user_tokens"])]
                assert tk["prompt_len"] == len(t), (conv, tag, k, tk["prompt_len"], len(t))
                spans.append((len(t) - 1, len(t) - 1 + len(tk["ids"])))
                t += tk["ids"]
            out.append({"id": f"{conv}_{tag}", "group": conv, "prompt_len": len(P[conv]), "tokens": t, "rows": rows_of(spans)})
    return out


def clone(st):
    """A branch of a reference state (its tensors are replaced, never written in place)."""
    return {"pos": st["pos"], "layers": [dict(x) for x in st["layers"]], "mtp": dict(st["mtp"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--corpus-only", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.dir, exist_ok=True)
    C = corpus()
    json.dump(C, open(f"{a.dir}/corpus.json", "w"))
    for c in C:
        print(c["id"], len(c["tokens"]), c["rows"], sum(y - x for x, y in c["rows"]), flush=True)
    if a.corpus_only:
        return
    from models.demos.blackhole.nc95.reference.model import NC95
    from models.demos.blackhole.nc95.tools.n1_arms import ARMS

    torch.set_num_threads(a.threads)
    by = {c["id"]: c for c in C}

    def save(name, h):
        assert h.shape[0] == len(by[name]["tokens"])
        torch.save(h.float().clone(), f"{a.dir}/{name}.pt.tmp")
        os.replace(f"{a.dir}/{name}.pt.tmp", f"{a.dir}/{name}.pt")

    save("long", torch.load(f"{N1}/oracle_h/long.pt"))
    t0 = time.time()
    m = NC95(prec=ARMS["oracle"], load_mtp=False)
    print("loaded", f"{time.time() - t0:.0f}s load {load_avg()}", flush=True)

    def run(segs):
        t, n = time.time(), sum(len(s) for s, _ in segs)
        h = m.forward_multi(segs)
        print("ran", n, "tokens", f"{time.time() - t:.0f}s load {load_avg()} rss {rss_gb():.0f} GB", flush=True)
        return h

    ifb = [c["id"] for c in C if c["group"] == "ifb"]
    for i, h in zip(ifb, run([(by[i]["tokens"], m.new_state()) for i in ifb])):
        save(i, h)
    for conv in ("ctx8k", "ctx32k"):
        ids, P = [f"{conv}_g", f"{conv}_s"], by[f"{conv}_g"]["prompt_len"]
        assert by[ids[0]]["tokens"][:P] == by[ids[1]]["tokens"][:P]
        st = m.new_state()
        hp = run([(by[ids[0]]["tokens"][:P], st)])[0]
        for i, h in zip(ids, run([(by[i]["tokens"][P:], clone(st)) for i in ids])):
            save(i, torch.cat([hp, h]))
    print("done", f"{time.time() - t0:.0f}s load {load_avg()}", flush=True)


if __name__ == "__main__":
    main()
