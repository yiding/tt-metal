# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4 W1 (no device): CPU expert call time per row-set kind, replaying real decode routing from the bench's
``routing.jsonl``: R=1 (one token), R=2 consecutive tokens of one sequence, R=2 one token each of two unrelated
sequences (a batch-2 decode step), R=4 consecutive. Same layer cycle as decode (the routed layer of each record), the
real BF4 pair cache, 24 workers (the server default).

usage: python cpu_rows_bench.py CACHE_ROOT ROUTING.jsonl [ROUTING.jsonl ...] [--calls N]"""
import argparse
import json
import random
import statistics
import time
from collections import defaultdict

import torch

from models.demos.blackhole.qwen38_flash_next.cpu.moe import Qwen38CpuMoE

parser = argparse.ArgumentParser()
parser.add_argument("cache_root")
parser.add_argument("routing", nargs="+")
parser.add_argument("--calls", type=int, default=3000)
args = parser.parse_args()

streams = defaultdict(lambda: defaultdict(list))
for path in args.routing:
    for line in open(path):
        rec = json.loads(line)
        if len(rec["ids"]) == 1:
            streams[f"{path}:{rec['r']}"][rec["l"]].append(rec["ids"][0])
names = [s for s in streams if sum(len(v) for v in streams[s].values()) > 200]
layers = sorted({l for s in names for l in streams[s]})
moe = Qwen38CpuMoE(args.cache_root, layers=layers)
rng = random.Random(1)


def sample(kind):
    s = rng.choice(names)
    layer = rng.choice(sorted(streams[s]))
    seq = streams[s][layer]
    i = rng.randrange(len(seq) - 4)
    if kind == "r1":
        rows = [seq[i]]
    elif kind == "r2_consecutive":
        rows = [seq[i], seq[i + 1]]
    elif kind == "r4_consecutive":
        rows = seq[i:i + 4]
    elif kind == "r5_consecutive":
        rows = seq[i:i + 5]
    else:
        others = [o for o in names if o.split("#")[0] != s.split("#")[0] and layer in streams[o]]
        o = rng.choice(others)
        rows = [seq[i], rng.choice(streams[o][layer])]
    return layer, rows


result = {"layers": layers, "streams": len(names), "threads": moe.threads}
for kind in ("r1", "r2_consecutive", "r2_unrelated", "r4_consecutive", "r5_consecutive"):
    times, distinct = [], []
    for n in range(args.calls):
        layer, rows = sample(kind)
        r = len(rows)
        hidden = torch.randn(r, 2560, dtype=torch.bfloat16)
        idx = torch.tensor(rows, dtype=torch.int32)
        scores = torch.full((r, 10), 0.1, dtype=torch.float32)
        moe.wake()
        t = time.perf_counter_ns()
        moe.routed(layer, hidden, idx, scores)
        times.append((time.perf_counter_ns() - t) / 1e6)
        distinct.append(len({e for row in rows for e in row}))
    times = times[100:]
    result[kind] = {"ms_mean": round(statistics.mean(times), 4), "ms_median": round(statistics.median(times), 4),
                    "distinct_mean": round(statistics.mean(distinct), 2)}
    print(kind, result[kind], flush=True)
print(json.dumps(result))
moe.close()
