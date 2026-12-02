"""Per-layer cut-trace spans (mean us) of a run dir's prof/cuts-*.jsonl, decode rows only (rows <= MAXROWS).
usage: cuts.py RUNDIR [RUNDIR...]  -> table per layer: read, kernel, cut (read_issued -> next_enqueued), n"""
import glob, json, os, sys
from collections import defaultdict
F = ["layer", "rows", "segment_enqueued", "shared_enqueued", "read_issued", "read_done", "kernel_start", "kernel_end",
     "routed_done", "image_done", "write_done", "next_enqueued"]
I = {n: i for i, n in enumerate(F)}
SP = {"issue": ("segment_enqueued", "read_issued"), "read": ("read_issued", "read_done"),
      "kernel": ("kernel_start", "kernel_end"), "post": ("kernel_end", "write_done"),
      "cut": ("read_issued", "next_enqueued"), "seg": ("segment_enqueued", "next_enqueued")}
MAXROWS = int(os.environ.get("MAXROWS", "10"))

def load(run):
    recs = []
    for p in glob.glob(os.path.join(run, "prof", "cuts-*.jsonl")):
        for line in open(p):
            r = json.loads(line)
            if r[I["next_enqueued"]] and r[I["read_issued"]] and int(os.environ.get("MINROWS", "1")) <= r[1] <= MAXROWS:
                recs.append(r)
    return recs

def table(recs):
    acc = defaultdict(lambda: defaultdict(list))
    for r in recs:
        for k, (a, b) in SP.items():
            if r[I[a]] and r[I[b]]:
                acc[r[0]][k].append((r[I[b]] - r[I[a]]) / 1e3)
    return {L: {k: sum(v) / len(v) for k, v in d.items()} | {"n": len(d["cut"])} for L, d in sorted(acc.items())}

if __name__ == "__main__":
    for run in sys.argv[1:]:
        t = table(load(run))
        print(run)
        print("layer " + " ".join(f"{k:>8}" for k in SP) + "        n")
        for L, d in t.items():
            print(f"{L:5d} " + " ".join(f"{d.get(k, 0):8.1f}" for k in SP) + f" {d['n']:8d}")
