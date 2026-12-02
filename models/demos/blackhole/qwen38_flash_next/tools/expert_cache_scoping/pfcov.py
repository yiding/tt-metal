"""D33: prefill (expert, row) pair coverage of a decode-fit static cache (home-card per-card top-K by decode pass
frequency, fit on the other half of the requests) -> CPU share of a chunk-driver prefill for a cached layer."""
import sys
import numpy as np
import torch

d = torch.load(sys.argv[1], weights_only=False)
reqs = d["requests"]
comp = [p for p in d["passes"] if p["complete"]]
# decode pass frequency per layer per request parity (pass -> request by active window)
freq = np.zeros((2, 48, 512))
for p in comp:
    if not p["active_requests"]:
        continue
    par = p["active_requests"][0] % 2
    for l in range(48):
        e = np.unique(p["ids"][l].reshape(-1))
        e = e[e >= 0]
        freq[par, l, e] += 1
for f in (0.25, 0.375, 0.5):
    k = int(f * 256)
    cov, tot = 0.0, 0.0
    for ri, r in enumerate(reqs):
        h = r["prefill_hist"]
        if h.sum() == 0:
            continue
        other = 1 - ri % 2
        for l in range(48):
            fr = freq[other, l]
            keep = np.concatenate([np.argsort(-fr[:256])[:k], 256 + np.argsort(-fr[256:])[:k]])
            cov += h[l, keep].sum(); tot += h[l].sum()
    print(f"f={f}: prefill pair coverage by the held-out static decode set {cov / tot:.3f}")
