"""D33: parse a capture run (hw/<run>/cap + client.json) into passes and requests.

Output <run>/parsed.npz-like pickle (parsed.pt via torch.save) with:
  layers: 48 backbone layers seen
  passes: list of dicts {t0, t1, rows, lanes: [(lane, request index, accepted, committed, position)], verify ids per layer
          as int16 [48, rows, 10]}
  requests: list of dicts {name, set, job, turn, sent, first, done, tokens, prompt_tokens, prefill_hist int32 [48, 512]
            (slot counts over the request's prefill rows, all layers), prefill_rows}
  other: counts of calls by rows (decode 1/2-row calls, prefill chunks, unattributed)
Usage: python parse.py hw/C1 [hw/C2 ...]
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np
import torch

VERIFY_ROWS = (5, 10)
LAYERS = 48


def load_calls(cap):
    hdrs, idss = [], []
    for f in sorted(glob.glob(f"{cap}/calls-*.npz")):
        d = np.load(f)
        hdrs.append(d["hdr"])
        idss.append(d["ids"])
    if not hdrs:
        return np.zeros((0, 5), np.int64), []
    hdr = np.concatenate(hdrs)
    ids = np.concatenate(idss)
    off = np.concatenate([[0], np.cumsum(hdr[:, 2])])
    per = [ids[off[i]: off[i + 1]] for i in range(len(hdr))]
    order = np.argsort(hdr[:, 0], kind="stable")
    return hdr[order], [per[i] for i in order]


def load_events(cap):
    ev = []
    for f in sorted(glob.glob(f"{cap}/events-*.jsonl")):
        for line in open(f):
            ev.append(json.loads(line))
    return ev


def parse(run):
    run = Path(run)
    hdr, ids = load_calls(run / "cap")
    ev = load_events(run / "cap")
    client = json.load(open(run / "client.json"))
    reqs = []
    for r in client["requests"]:
        if r.get("status") or not r["ids"]:
            continue
        reqs.append({"name": r["name"], "set": r.get("set"), "job": r["job"], "turn": r.get("turn", 0),
                     "sent": int(r["sent"] * 1e9), "first": int(r["stamps"][0] * 1e9), "done": int(r["done"] * 1e9),
                     "tokens": len(r["ids"]), "prompt_tokens": r["prompt_tokens"], "finish": r.get("finish_reason"),
                     "prefill_hist": np.zeros((LAYERS, 512), np.int32), "prefill_rows": 0})
    reqs.sort(key=lambda r: r["sent"])
    plans = [e for e in ev if e[0] == "plan"]
    drams = [e for e in ev if e[0] == "dram"]
    pev = sorted([e for e in ev if e[0] == "p"], key=lambda e: e[1])
    counts = {}
    cpu_layers = set(range(LAYERS))
    if plans:
        cpu_layers = {l for l in plans[-1][2]["offloaded"] if l < LAYERS}
    # verify passes: consecutive verify-row calls with increasing layer
    passes, cur = [], None
    prefill_unattributed = 0
    for i in range(len(hdr)):
        t0, layer, rows, call_ns, kern = (int(x) for x in hdr[i])
        if layer >= LAYERS:
            counts["mtp_layer"] = counts.get("mtp_layer", 0) + 1
            continue
        if rows in VERIFY_ROWS:
            if cur is None or layer <= cur["last_layer"] or rows != cur["rows"]:
                cur = {"t0": t0, "rows": rows, "ids": {}, "call_ns": {}, "kern_ns": {}, "last_layer": -1}
                passes.append(cur)
            cur["ids"][layer] = ids[i]
            cur["call_ns"][layer] = call_ns
            cur["kern_ns"][layer] = kern
            cur["last_layer"] = layer
            cur["t1"] = t0 + call_ns
            continue
        counts[f"rows{rows}"] = counts.get(f"rows{rows}", 0) + 1
        if True:  # prefill (chunks, and the 1-row forced steps of a reused prefix): the request being prefilled (sent <= t <= first token, earliest first token)
            cands = [r for r in reqs if r["sent"] <= t0 <= r["first"]]
            if not cands:
                prefill_unattributed += 1
                continue
            r = min(cands, key=lambda r: r["first"])
            np.add.at(r["prefill_hist"][layer], ids[i].reshape(-1).astype(np.int64), 1)
            if layer == 0:
                r["prefill_rows"] += rows
    # attach the complete_pass events: those after a pass's last call and before the next pass's first call
    j = 0
    for k, p in enumerate(passes):
        nxt = passes[k + 1]["t0"] if k + 1 < len(passes) else 1 << 62
        lanes = []
        while j < len(pev) and pev[j][1] < p["t1"]:
            j += 1
        while j < len(pev) and pev[j][1] < nxt:
            e = pev[j]
            lanes.append({"lane": e[3], "chain": e[4], "position": e[5], "rows": e[6], "accepted": e[7],
                          "committed": e[8], "finished": e[9], "t": e[1]})
            j += 1
        p["lanes"] = lanes
        full = set(p["ids"]) == cpu_layers
        p["complete"] = full
        if full:
            blank = np.full((p["rows"], 10), -1, np.int16)
            p["ids"] = np.stack([p["ids"].get(l, blank) for l in range(LAYERS)])
            p["call_ns"] = np.array([p["call_ns"].get(l, -1) for l in range(LAYERS)])
            p["kern_ns"] = np.array([p["kern_ns"].get(l, -1) for l in range(LAYERS)])
        del p["last_layer"]
    # request of each lane-pass: the request active at the pass time (B=1: the one whose [first, done] holds t; B=2:
    # lanes by chain id + position resets, mapped to requests by time order)
    for p in passes:
        t = p["t0"]
        act = [ri for ri, r in enumerate(reqs) if r["sent"] <= t <= r["done"]]
        p["active_requests"] = act
    return {"run": str(run), "cpu_layers": sorted(cpu_layers), "passes": passes, "requests": reqs, "counts": counts, "plans": plans, "dram": drams,
            "prefill_unattributed": prefill_unattributed, "client_summary": client["summary"],
            "load": [client.get("load_at_start"), client.get("load_at_end")]}


def main():
    for run in sys.argv[1:]:
        d = parse(run)
        comp = [p for p in d["passes"] if p["complete"]]
        print(run, "passes", len(d["passes"]), "complete", len(comp), "rows", {r: sum(p["rows"] == r for p in comp) for r in VERIFY_ROWS},
              "lane-events", sum(len(p["lanes"]) for p in comp), "requests", len(d["requests"]), "counts", d["counts"],
              "unattributed prefill", d["prefill_unattributed"])
        torch.save(d, Path(run) / "parsed.pt")


if __name__ == "__main__":
    main()
