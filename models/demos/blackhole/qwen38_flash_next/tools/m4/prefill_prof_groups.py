# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""W22: group prefill_prof_analyze's w22.json ops into fix-relevant buckets (markdown table). No device.

usage: python -m models.demos.blackhole.qwen38_flash_next.tools.m4.prefill_prof_groups RUNDIR PHASE [scale]"""
import json, sys
from collections import defaultdict
run, phase = sys.argv[1], sys.argv[2]
scale = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0
d = json.load(open(f"{run}/w22.json"))[phase]
CCL = ("all_gather", "reduce_scatter", "all_reduce")
def bucket(e):
    c, s, o = e["class"], e["site"], e["op"]
    if o == "moe_compute": return "MoE: moe_compute (routed experts)"
    if c.startswith("MoE"):
        if "router" in s or s.endswith(":_route") or "router_tail" in s or "topk" in o or "softmax" in o: return "MoE: router + top-k"
        if "shared" in s: return "MoE: shared expert"
        if any(x in o for x in CCL): return "MoE: CCL (gather hidden, RS)"
        return "MoE: routed reduce / tilize / slices / other"
    if c == "GDN attn":
        if o == "chunk_gated_delta_rule": return "GDN: chunk scan kernel"
        if o in ("linear", "matmul") and e["gflop_per_dev"] and "chunk_inputs" not in s: return "GDN: projections (linear)"
        if "chunk_inputs" in s and o == "matmul": return "GDN: qk expand matmul"
        if any(x in o for x in CCL): return "GDN: CCL"
        return "GDN: data movement / eltwise (reshape, conv, gates, norms)"
    if c == "QSA attn":
        if o == "sparse_sdpa": return "QSA: sparse sdpa"
        if "indices" in s or "index" in s or "indexer" in o or "block_mask" in s or "score" in s: return "QSA: indexer / selection"
        if "paged" in s or "cache" in s or "kv" in s.lower(): return "QSA: KV / index cache writes"
        if o in ("linear", "matmul"): return "QSA: projections (linear)"
        if any(x in o for x in CCL): return "QSA: CCL"
        return "QSA: other (chunk inputs, gates, norms)"
    if c.startswith("GR"):
        if o in ("linear", "matmul"): return "GR: low-rank linears"
        if any(x in o for x in CCL): return "GR: CCL"
        return "GR: eltwise / slices / norms"
    if c == "PLE": return "PLE"
    return "model (embed, LM head)"
g = defaultdict(lambda: [0.0, 0, 0.0])
for e in d["ops"]:
    b = g[bucket(e)]; b[0] += e["ms"] * scale; b[1] += e["calls"]; b[2] += e["gflop_per_dev"] or 0
tot = sum(v[0] for v in g.values())
print(f"| bucket | ms | % | programs | matmul GFLOP/dev |\n|---|---|---|---|---|")
for k, (ms, n, gf) in sorted(g.items(), key=lambda kv: -kv[1][0]):
    print(f"| {k} | {ms:.0f} | {100*ms/tot:.1f} | {n} | {gf:.0f} |")
print(f"| total | {tot:.0f} | 100 | {sum(v[1] for v in g.values())} | {sum(v[2] for v in g.values()):.0f} |")
