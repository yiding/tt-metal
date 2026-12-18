# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Summarise N1 runs: per arm KL(oracle || arm), top-1 agreement, teacher delta-lp, first greedy divergence and
MTP chain acceptance, by position group.

    python -I n1_analyze.py <val dir> [arm ...]
"""

import json
import os
import sys

import torch


def stats(x):
    x = x.double()
    if x.numel() == 0:
        return None
    return {
        "n": int(x.numel()),
        "mean": float(x.mean()),
        "median": float(x.median()),
        "p99": float(torch.quantile(x, 0.99)) if x.numel() > 1 else float(x[0]),
    }


def boot_ci(per_seq, iters=2000, seed=0):
    """Cluster bootstrap (by sequence) of the position-weighted mean: per_seq = [(sum, count)]."""
    g = torch.Generator().manual_seed(seed)
    s = torch.tensor([a for a, _ in per_seq], dtype=torch.float64)
    c = torch.tensor([b for _, b in per_seq], dtype=torch.float64)
    idx = torch.randint(0, len(per_seq), (iters, len(per_seq)), generator=g)
    m = s[idx].sum(1) / c[idx].sum(1)
    return [float(torch.quantile(m, 0.025)), float(torch.quantile(m, 0.975))]


def main():
    d = sys.argv[1]
    corpus = json.load(open(os.path.join(d, "corpus.json")))
    arms = sys.argv[2:] or sorted(os.listdir(os.path.join(d, "runs")))
    out = {}
    for arm in arms:
        fn = os.path.join(d, "runs", arm, "res.pt")
        if not os.path.exists(fn):
            continue
        res = torch.load(fn, weights_only=False)
        log = json.load(open(os.path.join(d, "runs", arm, "log.json")))
        A = {
            "log": {
                k: log[k]
                for k in ("tf_wall_s", "tf_cpu_s", "total_wall_s", "total_cpu_s", "load_start", "load_end", "tf_tokens")
                if k in log
            }
        }
        groups = {
            "gen": [],
            "gen_effort_high": [],
            "gen_other_effort": [],
            "long_prompt_lt2k": [],
            "long_prompt_ge2k": [],
            "gen_long": [],
        }
        per_seq_kl, per_seq_top1 = [], []
        divs, mtp = [], []
        for c in corpus:
            r = res[c["id"]]
            P, n = c["prompt_len"], len(c["tokens"])
            pos = torch.arange(n - 1)  # position j predicts token j+1
            gen = pos >= P - 1
            row = {"id": c["id"], "group": c["group"]}
            if "kl" in r:
                kl, top1 = r["kl"], (r["argmax"] == r["ref_argmax"]).double()
                dlp = r["teacher_lp"] - r["ref_teacher_lp"]
                sel = {"gen": gen}
                if c["group"] == "long":
                    sel["gen_long"] = gen
                    sel["long_prompt_lt2k"] = (~gen) & (pos < 2048)
                    sel["long_prompt_ge2k"] = (~gen) & (pos >= 2048)
                elif c["group"] == "effort_high":
                    sel["gen_effort_high"] = gen
                else:
                    sel["gen_other_effort"] = gen
                for k, m in sel.items():
                    groups[k].append((kl[m], top1[m], dlp[m]))
                per_seq_kl.append((float(kl[gen].double().sum()), int(gen.sum())))
                per_seq_top1.append((float(top1[gen].sum()), int(gen.sum())))
            fd = r["first_div"]
            divs.append(fd if fd is not None else r["gen_len"])
            row["first_div"] = fd
            row["gen_len"] = r["gen_len"]
            if r.get("mtp_gen"):
                mtp.append(r["mtp_gen"])
            A.setdefault("per_seq", []).append(row)
        for k, v in groups.items():
            if not v:
                continue
            kl = torch.cat([a for a, _, _ in v])
            t1 = torch.cat([b for _, b, _ in v])
            dl = torch.cat([c_ for _, _, c_ in v])
            A[k] = {"kl": stats(kl), "top1": float(t1.mean()), "dlp_mean": float(dl.double().mean())}
        if per_seq_kl:
            A["gen"]["kl_mean_ci95"] = boot_ci(per_seq_kl)
            A["gen"]["top1_ci95"] = boot_ci(per_seq_top1)
        dv = torch.tensor(divs, dtype=torch.float64)
        A["first_div"] = {
            "median": float(dv.median()),
            "mean": float(dv.mean()),
            "never_diverged": sum(1 for row in A["per_seq"] if row["first_div"] is None),
            "n_seq": len(divs),
        }
        if mtp:
            an = sum(x["anchors"] for x in mtp)
            hist = [sum(x["hist"][i] for x in mtp) for i in range(4)]
            A["mtp_gen"] = {
                "anchors": an,
                "mean_accepted": sum(i * h for i, h in enumerate(hist)) / an,
                "hist": hist,
                "cond_accept": [sum(hist[k + 1 :]) / max(1, sum(hist[k:])) for k in range(3)],
            }
        out[arm] = A
    # paired ratios / differences, cluster bootstrap over sequences (same resampled sequences for both arms)
    pairs = [
        ("dev_bf4", "serving"),
        ("dev_bf4", "dev_bf8"),
        ("serving", "dev_bf8"),
        ("dev_bf8", "floor_bf16act"),
        ("dev_bf4", "exp_bf4_only"),
    ]
    loaded = {}

    def per_seq(arm):
        if arm not in loaded:
            res = torch.load(os.path.join(d, "runs", arm, "res.pt"), weights_only=False)
            rows = []
            for c in corpus:
                r = res[c["id"]]
                gen = torch.arange(len(c["tokens"]) - 1) >= c["prompt_len"] - 1
                m = r.get("mtp_gen") or {"anchors": 0, "mean_accepted": 0.0}
                rows.append(
                    (
                        float(r["kl"][gen].double().sum()),
                        float((r["argmax"] == r["ref_argmax"])[gen].double().sum()),
                        int(gen.sum()),
                        m["anchors"] * m["mean_accepted"],
                        m["anchors"],
                    )
                )
            loaded[arm] = torch.tensor(rows, dtype=torch.float64)
        return loaded[arm]

    out["_paired"] = {}
    g = torch.Generator().manual_seed(0)
    for a1, a2 in pairs:
        if not all(os.path.exists(os.path.join(d, "runs", a, "res.pt")) for a in (a1, a2)):
            continue
        x, y = per_seq(a1), per_seq(a2)
        idx = torch.randint(0, len(corpus), (2000, len(corpus)), generator=g)
        kl_ratio = x[idx, 0].sum(1) / y[idx, 0].sum(1)
        top1_diff = (x[idx, 1].sum(1) - y[idx, 1].sum(1)) / x[idx, 2].sum(1)
        mtp_diff = x[idx, 3].sum(1) / x[idx, 4].sum(1) - y[idx, 3].sum(1) / y[idx, 4].sum(1)
        q = lambda t: [float(torch.quantile(t, 0.025)), float(torch.quantile(t, 0.975))]  # noqa: E731
        out["_paired"][f"{a1}/{a2}"] = {
            "kl_ratio": float(x[:, 0].sum() / y[:, 0].sum()),
            "kl_ratio_ci95": q(kl_ratio),
            "top1_diff": float((x[:, 1].sum() - y[:, 1].sum()) / x[:, 2].sum()),
            "top1_diff_ci95": q(top1_diff),
            "mtp_diff": float(x[:, 3].sum() / x[:, 4].sum() - y[:, 3].sum() / y[:, 4].sum()),
            "mtp_diff_ci95": q(mtp_diff),
        }
    json.dump(out, open(os.path.join(d, "analysis.json"), "w"), indent=1)
    # compact table
    print(
        f"{'arm':16s} {'KL mean':>9s} {'CI95':>19s} {'median':>9s} {'p99':>7s} {'top1':>6s} {'dlp':>8s} "
        f"{'div med':>7s} {'same':>4s} {'MTP acc':>7s} {'KL>=2k':>7s} {'top1>=2k':>8s}"
    )
    for arm, A in out.items():
        if arm.startswith("_"):
            continue
        g = A.get("gen")
        mt = A.get("mtp_gen", {}).get("mean_accepted", float("nan"))
        if g:
            ci = g.get("kl_mean_ci95", [float("nan")] * 2)
            l2 = A.get("long_prompt_ge2k") or {"kl": {"mean": float("nan")}, "top1": float("nan")}
            print(
                f"{arm:16s} {g['kl']['mean']:9.5f} [{ci[0]:.5f},{ci[1]:.5f}] {g['kl']['median']:9.2e} {g['kl']['p99']:7.3f} "
                f"{100 * g['top1']:6.2f} {g['dlp_mean']:8.4f} {A['first_div']['median']:7.0f} "
                f"{A['first_div']['never_diverged']:4d} {mt:7.3f} {l2['kl']['mean']:7.4f} {100 * l2['top1']:8.2f}"
            )
        else:
            print(f"{arm:16s} (reference) MTP acc {mt:.3f}")
    for k, v in out.get("_paired", {}).items():
        print(
            f"{k:24s} KL x{v['kl_ratio']:.2f} [{v['kl_ratio_ci95'][0]:.2f},{v['kl_ratio_ci95'][1]:.2f}]  "
            f"top1 {100 * v['top1_diff']:+.2f} pt [{100 * v['top1_diff_ci95'][0]:+.2f},{100 * v['top1_diff_ci95'][1]:+.2f}]  "
            f"MTP {v['mtp_diff']:+.3f} [{v['mtp_diff_ci95'][0]:+.3f},{v['mtp_diff_ci95'][1]:+.3f}]"
        )


if __name__ == "__main__":
    main()
