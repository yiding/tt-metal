# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N6b: MTP acceptance table from n4_bench outputs (one file per arm): per prompt and pooled mean accepted drafts per
spec step with 95% block-bootstrap CIs (blocks of 16 consecutive steps; the pooled CI resamples blocks within each
prompt), decode tok/s, steps, and off-vs-on first divergence where the arm ran both modes.

    python n6b_acc_table.py default=acc_default.json select0=acc_select0.json ...
"""

import json
import sys

import torch

NB, B = 16, 4000


def blocks(acc):
    x = torch.tensor(acc, dtype=torch.float64)
    n = (x.numel() + NB - 1) // NB
    return torch.stack([x[i * NB:(i + 1) * NB].sum() for i in range(n)]), torch.tensor(
        [min(NB, x.numel() - i * NB) for i in range(n)], dtype=torch.float64)


def boot(per_prompt, seed=0):
    g = torch.Generator().manual_seed(seed)
    num, den = torch.zeros(B, dtype=torch.float64), torch.zeros(B, dtype=torch.float64)
    for s, c in per_prompt:
        idx = torch.randint(0, s.numel(), (B, s.numel()), generator=g)
        num += s[idx].sum(1)
        den += c[idx].sum(1)
    r = num / den
    return [float(r.quantile(0.025)), float(r.quantile(0.975))]


def main():
    arms = dict(a.split("=", 1) for a in sys.argv[1:])
    res = {}
    for name, f in arms.items():
        d = json.load(open(f))
        on = {i["id"]: i for i in d["items"] if i["mode"] == "on"}
        res[name] = {"on": on, "div": d.get("off_vs_on_first_div", {})}
    ids = list(next(iter(res.values()))["on"])
    print("| prompt | " + " | ".join(f"{n}: acc [CI] / steps / tok/s" for n in res) + " |")
    print("|---|" + "---|" * len(res))
    pooled = {n: [] for n in res}
    for pid in ids:
        cells = []
        for n, r in res.items():
            it = r["on"].get(pid)
            if it is None:
                cells.append("-")
                continue
            s, c = blocks(it["accepted"])
            pooled[n].append((s, c))
            ci = boot([(s, c)])
            div = r["div"].get(pid, "")
            cells.append(f"{it['mean_accepted']:.3f} [{ci[0]:.2f}, {ci[1]:.2f}] / {it['steps']} / {it.get('decode_tok_s', 0):.2f}"
                         + (f" (off div {div})" if pid in r["div"] else ""))
        print(f"| {pid} | " + " | ".join(cells) + " |")
    cells = []
    for n in res:
        tot = sum(float(s.sum()) for s, _ in pooled[n]) / sum(float(c.sum()) for _, c in pooled[n])
        ci = boot(pooled[n])
        tps = [res[n]["on"][p].get("decode_tok_s", 0) for p in ids if p in res[n]["on"]]
        cells.append(f"**{tot:.3f}** [{ci[0]:.3f}, {ci[1]:.3f}] / {sum(int(c.sum()) for _, c in pooled[n])} / {sum(tps) / len(tps):.2f} mean")
    print("| pooled | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
