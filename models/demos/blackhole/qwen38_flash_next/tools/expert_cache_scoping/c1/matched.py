"""Content-matched A/B: pass_X - pass_Y minus the host (kernel+post+issue) difference on the layers that are CPU
(uncached) in both configs. usage: matched.py PREFIX MINROWS X:Y ..."""
import sys, os, glob, json, statistics as st
sys.path.insert(0, "/data/q38fn-ws/validation/m5-c1"); os.environ["MINROWS"] = sys.argv[2]
import cuts
agg = json.load(open(f"/data/q38fn-ws/validation/m5-c1/agg-{sys.argv[1]}.json"))["configs"]
def host(cfg):
    acc = {}
    for d in sorted(glob.glob(f"/data/q38fn-ws/validation/m5-c1/hw/{sys.argv[1]}-{cfg}-[0-9]")):
        t = cuts.table(cuts.load(d))
        for L, v in t.items():
            acc.setdefault(L, []).append(v["kernel"] + v["post"] + v["issue"])
    return {L: st.mean(v) for L, v in acc.items()}
for pair in sys.argv[3:]:
    x, y = pair.split(":"); a, b, skip = None, None, set()
    if "/" in y: y, s = y.split("/"); skip = {int(v) for v in s.split(",")}
    hx, hy = host(x), host(y)
    common = [L for L in hx if L in hy and L not in skip]
    corr = sum(hx[L] - hy[L] for L in common) / 1e3
    px, py = agg[f"{sys.argv[1]}-{x}"]["mean"], agg[f"{sys.argv[1]}-{y}"]["mean"]
    print(f"{x} - {y}: wall {px - py:+.3f} ms, common-layer host diff {corr:+.3f} ({len(common)} layers), matched {px - py - corr:+.3f}")
