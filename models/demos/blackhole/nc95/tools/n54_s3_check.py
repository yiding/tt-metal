# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N54 S3b served checks (the S3 merge gate's 4-stream job: one open, coordinator 12-25 jobs 2 + 4). One server at
--max-num-seqs 4 on the shared paged pool (NC95_KV_POOL_TOKENS), MTP K=2, the prefix cache and VERIFY on, decode
traces resident and recorded at the open (NC95_TRACE_RESIDENT=1, NC95_DSA_RT_WIDTH=2). Clients in order
(job_multi.sh, one at a time):
  g4    four conversations in one group (--concurrency 4 --follow-after 30): s3lead (ctx8k, 120 tokens) streams
        first; once it has 30 tokens, s3short (ctx1k, 200), s3chunk (12,000 tokens of ctx32k: two 8,192-token chunks
        while the others decode, 300) and s3code (code, 400) are sent together. All ignore_eos, greedy. s3lead
        (lane 0) ends first with three streams live, so the stream on the highest live lane moves down to lane 0
        (a packed-lane swap) whatever lanes vLLM gave the followers.
  1lead, 1short, 1chunk, 1code: each conversation alone.
Checks:
  open   one shared pool for 4 lanes; the serving open recorded every key of the packed plan (4 step_s: lane 0's B=1
         decoder and the lanes decoders of 2 / 3 / 4 live lanes; 4 chain_h: lanes 0..3), none skipped; the swap
         programs warmed (swap_warm); misses forbidden; no program-cache miss after the open
  g4     the four streams streamed at a common time (4 live streams); s3chunk loaded in 2 chunks, the others whole;
         at least one lane swap logged (seconds listed)
  ids    every conversation's greedy ids in the group == alone
  health no PoolDry / VERIFY failure / cold retry / hand-back failure / residency mismatch; pool counters dry 0
Prints the swap seconds (each swap's copy time is a pause every live stream sees) and the group's median step.
    S3_V=dir S3_TAG=tag S3_PROMPTS=prompts_s3.json S3_POOL=rows python3 n54_s3_check.py
"""

import ast
import json
import os
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from n35_turns import parse_prefix  # noqa: E402

V = os.environ.get("S3_V", "/data/q38fn-ws/validation/nc95-n54-gate")
TAG = os.environ.get("S3_TAG", "n54s3")
PROMPTS = os.environ.get("S3_PROMPTS", f"{V}/prompts_s3.json")
POOL = int(os.environ.get("S3_POOL", "65536"))
BS, CHUNK = 2048, 8192
CONVS = ("s3lead", "s3short", "s3chunk", "s3code")
LONE = {"s3lead": "1lead", "s3short": "1short", "s3chunk": "1chunk", "s3code": "1code"}
SWAP = re.compile(r"nc95 packed lanes: lanes (\d+) and (\d+) swapped in ([0-9.]+) s")
WANT_KEYS = 8  # 4 step_s + 4 chain_h at 4 lanes (tools/nc95_vllm.NC95DeviceBackend: the packed key plan)


def turns(name):
    d = json.load(open(f"{V}/turns_{TAG}_{name}.json"))["turns"]
    for c in d.values():
        for t in c:
            t["pd"] = parse_prefix(t.get("prefix"))
    return d


def stream_times(t):
    return [(t["t_send"] + a, n) for a, n in (t.get("arrivals") or [])]


def serving_open(log):
    """the backend's open record (the 'nc95: serving open {...}' line), or {}"""
    for line in log.splitlines():
        if line.startswith("nc95: serving open "):
            try:
                return ast.literal_eval(line[len("nc95: serving open "):].strip())
            except (ValueError, SyntaxError):
                return {}
    return {}


def main():
    bad = []

    def want(ok, what):
        print(("ok   " if ok else "FAIL ") + what)
        if not ok:
            bad.append(what)

    P = {p["id"]: len(p["tokens"]) for p in json.load(open(PROMPTS))}
    print(f"     pool {POOL} rows ({POOL // BS} blocks); prompts {P}")
    log = open(f"{V}/serve_{TAG}.log", errors="replace").read()
    # open (job 2)
    po = re.findall(r"nc95 paged: shared pool open lanes (\d+) rows (\d+) blocks (\d+) bs (\d+) states (\d+)", log)
    want(len(po) == 1 and po[0][0] == "4" and po[0][2] == str(POOL // BS + 1),
         f"one shared pool of {POOL // BS} blocks for 4 lanes: {po}")
    so = serving_open(log)
    rec = so.get("record") or {}
    keys = {k: v.get("keys") or [] for k, v in rec.items()}
    skipped = {k: v["skipped"] for k, v in rec.items() if v.get("skipped")}
    nkeys = sum(len(v) for v in keys.values())
    want(so.get("lanes") == 4 and so.get("trace_resident") is True and nkeys == WANT_KEYS and not skipped,
         f"open: 4 lanes, decode traces resident, {nkeys} keys recorded (want {WANT_KEYS}), skipped {skipped or 'none'}; "
         f"record {so.get('record_s')} s, trace region use {so.get('record_trace_mb')} MB; per decoder "
         f"{ {k: len(v) for k, v in keys.items()} }")
    sw = so.get("swap_warm") or {}
    want(bool(sw.get("copies")) and so.get("forbidden") is True,
         f"open: the swap programs warmed ({sw}); misses forbidden after the open ({so.get('forbidden')}); "
         f"{so.get('programs')} programs, open {so.get('open_s')} s")
    want(not re.search(r"program cache miss|cache misses are forbidden", log),
         "no program-cache miss after the open")
    # the group (job 4)
    g, lone = turns("g4"), {c: turns(LONE[c]) for c in CONVS}
    G = {c: g[c][0] for c in CONVS}
    L = {c: lone[c][c][0] for c in CONVS}
    arr = {c: stream_times(G[c]) for c in CONVS}
    if all(arr.values()):
        common = max(a[0][0] for a in arr.values()) < min(a[-1][0] for a in arr.values())
        want(common, "g4: all four streams streaming at a common time (first arrivals before every last one)")
        steps = sorted(t for a in arr.values() for t in (b[0] - x[0] for x, b in zip(a, a[1:])))
        print(f"     g4: median step (any stream) {statistics.median(steps):.3f} s, longest gap {max(steps):.3f} s")
    else:
        want(False, "g4: token arrivals recorded for every stream (--times / --follow-after)")
    lead_first = bool(arr["s3lead"]) and all(arr[c] and arr["s3lead"][-1][0] < arr[c][-1][0] for c in CONVS[1:])
    want(lead_first, "g4: s3lead ended first (its lane 0 freed with three streams live)")
    for c in CONVS:
        want_chunks = -(-P[c] // CHUNK) if P[c] > CHUNK else None
        want(G[c].get("prefill_chunks") == want_chunks and L[c].get("prefill_chunks") is None,
             f"{c}: in the group {G[c].get('prefill_chunks')} chunks (want {want_chunks}), alone "
             f"{L[c].get('prefill_chunks')} (whole); lane {G[c].get('lane')} / alone {L[c].get('lane')}; "
             f"tokens {G[c].get('tokens')} / {L[c].get('tokens')}; TTFT {G[c].get('ttft_s', -1) or -1:.2f} / "
             f"{L[c].get('ttft_s', -1) or -1:.2f} s ({G[c]['pd'].get('mode')} / {L[c]['pd'].get('mode')})")
        want(bool(G[c].get("ids")) and G[c].get("ids") == L[c].get("ids"),
             f"{c}: greedy ids in the group == alone ({len(G[c].get('ids') or [])} ids)")
    swaps = SWAP.findall(log)
    secs = [float(x[2]) for x in swaps]
    want(bool(swaps), f"lane swaps: {len(swaps)} ({[(int(a), int(b), float(s)) for a, b, s in swaps][:12]})")
    if secs:
        print(f"     swap seconds: median {statistics.median(secs):.4f}, max {max(secs):.4f}, total {sum(secs):.3f}")
    # health
    st = re.findall(r"nc95 shared KV pool: (\{.*\})", log)
    ps = ast.literal_eval(st[-1]) if st else {}
    want(bool(ps) and ps.get("dry") == 0, f"pool counters at close: dry {ps.get('dry')}, swaps {ps.get('swaps')}, "
         f"idle_release {ps.get('idle_release')}, sync_spill {ps.get('sync_spill')}, grown {ps.get('grown')}")
    want("PoolDry" not in log and "NC95_PREFIX_VERIFY failed" not in log and "retried cold" not in log
         and "hand-back failed" not in log, "no PoolDry, no VERIFY failure, no cold retry, no hand-back failure")
    res = re.findall(r"nc95 residency: (\w+) left (\d+) new block", log)
    want(not res, f"no residency section left new blocks: {res[:4]}")
    want("Traceback" not in log, "no traceback in the server log")
    print("post", "FAIL" if bad else "OK")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
