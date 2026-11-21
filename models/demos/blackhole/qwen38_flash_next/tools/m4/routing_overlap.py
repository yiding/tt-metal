# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4 W1: distinct routed experts per layer for a batch-2 decode step, from the bench's ``routing.jsonl`` (R=1 decode
calls of the CPU-offloaded layers). Compares one sequence's two consecutive tokens with two unrelated sequences'
tokens at the same step index. No device.  usage: python routing_overlap.py ROUTING.jsonl [...]"""
import itertools
import json
import random
import sys
from collections import defaultdict

steps = defaultdict(lambda: defaultdict(list))  # stream label -> layer -> [ids of each R=1 call]
multi = defaultdict(list)  # rows -> distinct per call
for path in sys.argv[1:]:
    for line in open(path):
        rec = json.loads(line)
        rows = rec["ids"]
        if len(rows) == 1:
            steps[f"{path}:{rec['r']}"][rec["l"]].append(frozenset(rows[0]))
        else:
            multi[len(rows)].append(len({e for row in rows for e in row}))
streams = [s for s in steps if sum(len(v) for v in steps[s].values()) > 200]
consecutive, unrelated, four = [], [], []
for s in streams:
    for layer, seq in steps[s].items():
        consecutive += [len(a | b) for a, b in zip(seq, seq[1:])]
        four += [len(seq[i] | seq[i + 1] | seq[i + 2] | seq[i + 3]) for i in range(0, len(seq) - 3, 4)]
rng = random.Random(0)
for a, b in itertools.combinations(streams, 2):
    if a.split("#")[0] == b.split("#")[0]:
        continue  # same prompt: not unrelated
    for layer in set(steps[a]) & set(steps[b]):
        sa, sb = steps[a][layer], steps[b][layer]
        for i in range(min(len(sa), len(sb))):
            unrelated.append(len(sa[i] | sb[(i + rng.randrange(len(sb))) % len(sb)]))
mean = lambda v: round(sum(v) / len(v), 2) if v else None
print(json.dumps({
    "streams": len(streams),
    "one_token": 10,
    "one_sequence_two_consecutive_tokens": {"mean": mean(consecutive), "n": len(consecutive)},
    "one_sequence_four_consecutive_tokens": {"mean": mean(four), "n": len(four)},
    "two_unrelated_sequences_one_token_each": {"mean": mean(unrelated), "n": len(unrelated)},
    "multi_row_calls_distinct": {str(r): {"mean": mean(v), "n": len(v)} for r, v in sorted(multi.items())},
}, indent=1))
