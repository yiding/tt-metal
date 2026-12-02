"""Aggregate the timed queue: pass ms per config (d30 ana.py), per-rep values, mean, sd; cut-trace means of the key
layers. usage: agg.py [PREFIX]"""
import glob, json, os, re, subprocess, sys, statistics as st
sys.path.insert(0, os.path.dirname(__file__))
import cuts
H = "/data/q38fn-ws/validation/m5-c1/hw"
pre = sys.argv[1] if len(sys.argv) > 1 else "b"
runs = sorted(d for d in glob.glob(f"{H}/{pre}*-*-[0-9]") if os.path.exists(f"{d}/run.log") and "load_end" in open(f"{d}/load.txt").read())
cfg = {}
for d in runs:
    name = os.path.basename(d); b, c, rep = name.split("-")
    out = subprocess.run(["python3", "/data/q38fn-ws/validation/d30/ana.py", d], capture_output=True, text=True).stdout
    j = json.loads(out.splitlines()[0])
    t = cuts.table(cuts.load(d))
    cpu_layers = [L for L in t]
    cut_sum = sum(t[L]["seg"] for L in t) / 1e3  # ms of segment-to-next per pass (all cut layers)
    kern = {L: round(t[L]["kernel"], 1) for L in t}
    cfg.setdefault((b, c), []).append({"rep": int(rep), "pass_ms": j["pass_ms"], "tpp": j["tok_per_pass"],
        "load": (round(j["load_start"], 1), round(j["load_end"], 1)), "ncut": len(t), "cut_ms": round(cut_sum, 2),
        "kernel": kern, "read": {L: round(t[L]["read"], 1) for L in t}})
res = {}
for (b, c), v in sorted(cfg.items()):
    p = [x["pass_ms"] for x in sorted(v, key=lambda x: x["rep"])]
    res[f"{b}-{c}"] = {"pass_ms": p, "mean": round(st.mean(p), 3), "sd": round(st.stdev(p), 3) if len(p) > 1 else None,
                       "tpp": round(st.mean(x["tpp"] for x in v), 3), "cut_ms": round(st.mean(x["cut_ms"] for x in v), 2),
                       "ncut": v[0]["ncut"], "loads": [x["load"] for x in v]}
    print(f"{b}-{c:5s} n={len(p)} pass {res[f'{b}-{c}']['mean']:7.3f} sd {res[f'{b}-{c}']['sd']} {p} tpp {res[f'{b}-{c}']['tpp']} "
          f"cuts {v[0]['ncut']} cut_ms {res[f'{b}-{c}']['cut_ms']}")
json.dump({"configs": res, "runs": {f"{b}-{c}": v for (b, c), v in cfg.items()}}, open(f"/data/q38fn-ws/validation/m5-c1/agg-{pre}.json", "w"), indent=1)
