"""D33 validation: the RESIDENT=0 capture (C1) vs the production-placement capture (V1) on the layers that are CPU
layers in both (30-47), all passes and the same 12 requests (V1 replays C1's first 4 thinking / instruct / code prompts
with the same seeds; sampling diverges after the first rounding difference, so only statistics are compared)."""
import sys
import numpy as np
import torch

c1 = torch.load("sim/c1.pt", weights_only=False)
v1 = torch.load("sim/v1.pt", weights_only=False)
layers = list(range(30, 48))
names_v = {r["name"] for r in v1["meta"][0]["req"]}
reqs_c = c1["meta"][0]["req"]
pols = ["static_in", "static_req", "lru_all", "lfu_u1", "lfu_u0.5", "oracle_req"]
print("set        passes  meanD  " + "  ".join(f"{p}@.25 {p}@.5".rjust(22) for p in pols))
for label, sim, filt in (("C1 all", c1, None), ("C1 same12", c1, names_v), ("V1", v1, None)):
    reqs = sim["meta"][0]["req"]
    first = sim["layers"][layers[0]][0]
    m = np.ones(len(first["D"]), bool)
    if filt is not None:
        m = np.array([r >= 0 and reqs[r]["name"] in filt and reqs[r]["set"] in ("thinking", "instruct", "code") for r in first["req"]])
    D = sum(sim["layers"][l][0]["D"][m].sum() for l in layers)
    row = []
    for p in pols:
        for f in (0.25, 0.5):
            H = sum(sim["layers"][l][0][f"{p}@{f}"]["H"][m].sum() for l in layers)
            row.append(f"{H / D:.3f}")
    print(f"{label:10s} {m.sum():7d} {D / m.sum() / len(layers):6.2f}  " + "  ".join(f"{a} {b}".rjust(22) for a, b in zip(row[::2], row[1::2])))
# per layer mean D
for label, sim in (("C1", c1), ("V1", v1)):
    print(label, "mean D by layer", [round(float(sim["layers"][l][0]["D"].mean()), 1) for l in layers])
