# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N1: teacher-force the corpus under one precision arm and score it against the oracle.

- oracle arm: writes the final normed hidden [n, 3072] fp32 of every sequence to <dir>/oracle_h/<seq>.pt (the
  oracle's log-probs are recomputed from it with the fp32 LM head when an arm is scored: 12 KB/position on disk
  instead of 1 MB of full-vocab log-probs);
- other arms: per position KL(oracle || arm) over the full vocab, top-1 agreement with the oracle's argmax,
  delta log-prob of the teacher token, first greedy divergence (first generated position whose arm argmax differs
  from the teacher = the oracle's greedy token: teacher forcing on a shared prefix equals greedy decoding up to
  that point), and depth-3 MTP chain acceptance on the arm's own hiddens + drafter.

    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/n1_run.py --arm dev_bf4 --dir <val dir>
corpus: <dir>/corpus.json = [{"id", "tokens", "prompt_len", "group"}]
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from models.demos.blackhole.nc95.reference.model import NC95, chain_acceptance  # noqa: E402
from models.demos.blackhole.nc95.tools.common import cpu_seconds, load_avg, rss_gb  # noqa: E402
from models.demos.blackhole.nc95.tools.n1_arms import ARMS  # noqa: E402


def teacher_force(m, seqs, chunk):
    """Final normed hidden for every position of every sequence. chunk=None: one pass over all sequences;
    else each sequence in `chunk`-token pieces with carried state (accumulate-order floor)."""
    if chunk is None:
        return m.forward_multi([(s, m.new_state()) for s in seqs])
    out = []
    for s in seqs:
        st, hs = m.new_state(), []
        for i in range(0, len(s), chunk):
            hs.append(m.forward_multi([(s[i : i + chunk], st)])[0])
        out.append(torch.cat(hs))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--no-mtp", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    prec = ARMS[args.arm]
    corpus = json.load(open(os.path.join(args.dir, "corpus.json")))
    seqs = [c["tokens"] for c in corpus]
    out_dir = os.path.join(args.dir, "runs", args.arm)
    os.makedirs(out_dir, exist_ok=True)
    h_dir = os.path.join(args.dir, "oracle_h")
    os.makedirs(h_dir, exist_ok=True)
    log = {"arm": args.arm, "prec": repr(prec), "load_start": load_avg(), "threads": args.threads}
    c0, w0 = cpu_seconds(), time.time()
    m = NC95(prec=prec)
    log["load_s"] = time.time() - w0
    hs = teacher_force(m, seqs, prec.extra.get("tf_chunk"))
    log["tf_wall_s"], log["tf_cpu_s"] = time.time() - w0, cpu_seconds() - c0
    log["tf_tokens"] = sum(len(s) for s in seqs)
    log["load_after_tf"] = load_avg()
    print(json.dumps(log), flush=True)
    ref_head = m.head if args.arm == "oracle" else m.ck.f32("output.weight")  # oracle head: fp32 (bf16 master)
    res = {}
    for c, s, h in zip(corpus, seqs, hs):
        n = len(s)
        tok = torch.tensor(s)
        tgt = tok[1:]
        fn = os.path.join(h_dir, f"{c['id']}.pt")
        if args.arm == "oracle":
            torch.save(h.float().clone(), fn + ".tmp")
            os.replace(fn + ".tmp", fn)  # atomic: arms launched in parallel wait for this file
            h_ref = None
        else:
            while not os.path.exists(fn):
                time.sleep(30)
            h_ref = torch.load(fn)
            assert h_ref.shape[0] == n
        cols = {k: [] for k in ("argmax", "teacher_lp", "kl", "ref_argmax", "ref_teacher_lp")}
        for i in range(0, n - 1, 256):  # logits at positions 0..n-2 predict tokens 1..n-1
            j = min(n - 1, i + 256)
            lp = F.linear(h[i:j].float(), m.head).log_softmax(-1)
            t = tgt[i:j, None]
            cols["argmax"].append(lp.argmax(-1))
            cols["teacher_lp"].append(lp.gather(1, t)[:, 0])
            if h_ref is not None:
                ref = F.linear(h_ref[i:j], ref_head).log_softmax(-1)
                cols["kl"].append((ref.exp() * (ref - lp)).sum(-1))
                cols["ref_argmax"].append(ref.argmax(-1))
                cols["ref_teacher_lp"].append(ref.gather(1, t)[:, 0])
        r = {k: torch.cat(v) for k, v in cols.items() if v}
        P = c["prompt_len"]
        gen_mis = (r["argmax"][P - 1 :] != tgt[P - 1 :]).nonzero()
        r["first_div"] = int(gen_mis[0]) if gen_mis.numel() else None  # in generated tokens; None = never
        r["gen_len"] = n - P
        if not args.no_mtp:
            drafts = m.mtp_chain(s, h)
            r["mtp_gen"] = chain_acceptance(drafts, s, start=P - 1)
            r["mtp_all"] = chain_acceptance(drafts, s, start=0)
            r["drafts"] = drafts
        res[c["id"]] = r
        print(c["id"], n, r.get("first_div"), r.get("mtp_gen"), flush=True)
    log["total_wall_s"], log["total_cpu_s"] = time.time() - w0, cpu_seconds() - c0
    log["rss_gb"] = rss_gb()
    log["load_end"] = load_avg()
    torch.save(res, os.path.join(out_dir, "res.pt"))
    json.dump(log, open(os.path.join(out_dir, "log.json"), "w"), indent=1)
    print(json.dumps(log), flush=True)


if __name__ == "__main__":
    main()
