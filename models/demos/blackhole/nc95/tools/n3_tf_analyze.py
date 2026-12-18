# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N3 gate 2, CPU side: score the device teacher-forced logits (tools/n3_tf.py) like the N1 arms.

Writes <n1-style dir>/runs/<arm>/res.pt (+ log.json) with per-position KL(oracle || device), argmax, teacher lp,
first greedy divergence, in the N1 format, so tools/n1_analyze.py summarises it next to the CPU arms; then prints
the paired device-vs-dev_bf4 comparison (cluster bootstrap over sequences, same resamples for both).
Optionally (--mtp) the depth-3 MTP chain acceptance on the device hiddens with the CPU dev_bf4 drafter.

    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/n3_tf_analyze.py --dev <tf dir> \
        --dir /data/q38fn-ws/validation/nc95-n2/tfa --arm device_tp2
"""

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

import torch  # noqa: E402

from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint  # noqa: E402
from models.demos.blackhole.nc95.tools.common import load_avg  # noqa: E402

N1 = "/data/q38fn-ws/validation/nc95-n0/n1"


def paired(d, corpus, a, b, iters=2000):
    def per_seq(arm):
        res = torch.load(os.path.join(d, "runs", arm, "res.pt"), weights_only=False)
        rows = []
        for c in corpus:
            r = res[c["id"]]
            gen = torch.arange(len(c["tokens"]) - 1) >= c["prompt_len"] - 1
            rows.append([float(r["kl"][gen].double().sum()), float((r["argmax"] == r["ref_argmax"])[gen].double().sum()), int(gen.sum())])
        return torch.tensor(rows, dtype=torch.float64)

    x, y = per_seq(a), per_seq(b)
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, len(corpus), (iters, len(corpus)), generator=g)
    kl_ratio = x[idx, 0].sum(1) / y[idx, 0].sum(1)
    top1_diff = (x[idx, 1].sum(1) - y[idx, 1].sum(1)) / x[idx, 2].sum(1)
    q = lambda t: [float(t.quantile(0.025)), float(t.quantile(0.975))]  # noqa: E731
    n = x[:, 2].sum()
    return {
        "kl_a": float(x[:, 0].sum() / n), "kl_b": float(y[:, 0].sum() / n),
        "top1_a": float(x[:, 1].sum() / n), "top1_b": float(y[:, 1].sum() / n),
        "kl_ratio": float(x[:, 0].sum() / y[:, 0].sum()), "kl_ratio_ci95": q(kl_ratio),
        "top1_diff": float((x[:, 1].sum() - y[:, 1].sum()) / n), "top1_diff_ci95": q(top1_diff),
        "per_seq_kl_a": (x[:, 0] / x[:, 2]).tolist(), "per_seq_kl_b": (y[:, 0] / y[:, 2]).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", required=True, help="n3_tf.py output dir")
    ap.add_argument("--dir", required=True, help="n1-style analysis dir to create/extend")
    ap.add_argument("--arm", default="device_tp2")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--mtp", action="store_true")
    ap.add_argument("--link", nargs="*", default=[], help="name=run_dir: extra arms to link into runs/ (e.g. the N3 device)")
    ap.add_argument("--pair", nargs="*", default=["dev_bf4", "dev_bf8"], help="arms to pair the new arm against")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    t0 = time.time()
    os.makedirs(os.path.join(a.dir, "runs"), exist_ok=True)
    for f in ("corpus.json",):
        if not os.path.exists(os.path.join(a.dir, f)):
            os.symlink(os.path.join(N1, f), os.path.join(a.dir, f))
    for arm in ("oracle", "dev_bf4", "dev_bf8", "serving"):
        src, dst = os.path.join(N1, "runs", arm), os.path.join(a.dir, "runs", arm)
        if os.path.exists(src) and not os.path.exists(dst):
            os.symlink(src, dst)
    for spec in a.link:
        name, src = spec.split("=", 1)
        dst = os.path.join(a.dir, "runs", name)
        if not os.path.exists(dst):
            os.symlink(src, dst)
    corpus = json.load(open(os.path.join(N1, "corpus.json")))
    head = Checkpoint().f32("output.weight")
    m = None
    if a.mtp:
        from models.demos.blackhole.nc95.reference.model import NC95, chain_acceptance
        from models.demos.blackhole.nc95.tools.n1_arms import ARMS

        m = NC95(prec=ARMS["dev_bf4"])
    res = {}
    for c in corpus:
        s = c["tokens"]
        n, P = len(s), c["prompt_len"]
        tgt = torch.tensor(s)[1:]
        dv = torch.load(os.path.join(a.dev, f"{c['id']}.pt"))
        lg, h = dv["logits"], dv["h"]
        h_ref = torch.load(os.path.join(N1, "oracle_h", f"{c['id']}.pt"))
        cols = {k: [] for k in ("argmax", "teacher_lp", "kl", "ref_argmax", "ref_teacher_lp")}
        for i in range(0, n - 1, 256):
            j = min(n - 1, i + 256)
            lp = lg[i:j].float().log_softmax(-1)
            ref = (h_ref[i:j].float() @ head.t()).log_softmax(-1)
            t = tgt[i:j, None]
            cols["argmax"].append(lp.argmax(-1))
            cols["teacher_lp"].append(lp.gather(1, t)[:, 0])
            cols["kl"].append((ref.exp() * (ref - lp)).sum(-1))
            cols["ref_argmax"].append(ref.argmax(-1))
            cols["ref_teacher_lp"].append(ref.gather(1, t)[:, 0])
        r = {k: torch.cat(v) for k, v in cols.items()}
        mis = (r["argmax"][P - 1 :] != tgt[P - 1 :]).nonzero()
        r["first_div"] = int(mis[0]) if mis.numel() else None
        r["gen_len"] = n - P
        if m is not None:
            drafts = m.mtp_chain(s, h.float())
            r["mtp_gen"] = chain_acceptance(drafts, s, start=P - 1)
            r["mtp_all"] = chain_acceptance(drafts, s, start=0)
        res[c["id"]] = r
        gen = torch.arange(n - 1) >= P - 1
        print(c["id"], n, "kl_gen", float(r["kl"][gen].mean()), "top1", float((r["argmax"] == r["ref_argmax"])[gen].float().mean()),
              r["first_div"], r.get("mtp_gen", {}) and r["mtp_gen"]["mean_accepted"], flush=True)
    od = os.path.join(a.dir, "runs", a.arm)
    os.makedirs(od, exist_ok=True)
    torch.save(res, os.path.join(od, "res.pt"))
    dlog = json.load(open(os.path.join(a.dev, "log.json")))
    log = {"tf_wall_s": sum(v["tf_s"] for v in dlog["seqs"].values()), "tf_tokens": sum(v["n"] for v in dlog["seqs"].values()),
           "load_start": dlog["load_start"], "load_end": dlog["load_end"], "analysis_wall_s": time.time() - t0,
           "analysis_load_end": load_avg()}
    json.dump(log, open(os.path.join(od, "log.json"), "w"), indent=1)
    out = {f"{a.arm}_vs_{b}": paired(a.dir, corpus, a.arm, b) for b in a.pair}
    json.dump(out, open(os.path.join(a.dir, f"paired_{a.arm}.json"), "w"), indent=1)
    for k, v in out.items():
        print(k, json.dumps({kk: vv for kk, vv in v.items() if not kk.startswith("per_seq")}))


if __name__ == "__main__":
    main()
