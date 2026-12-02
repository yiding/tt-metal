"""Warm-up after a request switch: pooled distinct hit over an allocation's cached layers by the pass's age (passes
since the youngest lane's request started), for several dynsim grid keys. usage: dynwarm.py GRID.pt ALLOC.json U"""
import json, sys
import numpy as np, torch
g = torch.load(sys.argv[1], weights_only=False); alloc = json.load(open(sys.argv[2])); u = sys.argv[3]
age = g["meta"]["age"]; bins = [(0, 4), (4, 16), (16, 64), (64, 256), (256, 10**9)]
keys = {"static frozen (cross-run set)": "static@{f}/warm", "w8 empty start": "w8@{f}/u%s/empty" % u,
        "w8 warm start": "w8@{f}/u%s/warm" % u, "w8 reset to warm at request start": "w8@{f}/u%s/reset" % u,
        "first warm start": "first@{f}/u%s/warm" % u, "tlfu warm start": "tlfu@{f}/u%s/warm" % u}
print("passes per bin:", [int(((age >= a) & (age < b)).sum()) for a, b in bins])
print(f"{'policy':36s} " + " ".join(f"{a}-{b if b < 10**9 else 'inf'}".rjust(8) for a, b in bins) + "   all")
for name, fmt in keys.items():
    Hs = np.zeros(len(age)); Ds = np.zeros(len(age))
    for l, f in alloc.items():
        r = g["layers"][int(l)].get(fmt.format(f=float(f)))
        if r is None:
            break
        Hs += r[0]; Ds += g["layers"][int(l)]["D"]
    else:
        vals = [Hs[(age >= a) & (age < b)].sum() / max(1, Ds[(age >= a) & (age < b)].sum()) for a, b in bins]
        print(f"{name:36s} " + " ".join(f"{v:8.3f}" for v in vals) + f" {Hs.sum() / Ds.sum():.3f}")
