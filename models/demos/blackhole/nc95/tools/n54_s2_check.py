# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N54 S2 served checks (s2_queue.sh step 4): the coordinator's idle-lane example at real numbers on a 262,144-row
pool shared by two streams. Clients in order on one server: a (idleA 200k cold, lane 0), c (growC 59k cold on the
other lane, 3000 tokens with ignore_eos: its decode needs A's blocks, A goes to the host DURING a decode step), b
(idleB 200k cold: takes idle C's blocks), a2 (idleA again: a host restore that takes idle B's blocks, then A's
follow-up continues its own lane), b2 (idleB again from the host, takes A's). Per release: rows, seconds, phase (the
coordinator's bar: above ~0.5 s during decode, the trickle copies move up). Exit 1 on any failed check; prints the numbers.

Run 3 (12-25, fd6eb67e): the paged launch is chunked prefill (8192-token chunks, resident decode traces, N52), the only
way a paged launch runs now. Added: the launch summary and open line say so, every 200k prompt loads in chunks, no
residency section left new blocks (which releases every trace). What this run no longer separates: TTFT now includes
vLLM's engine step per chunk (25 steps for a 200k prompt, each through the scheduler and the plugin), so TTFT and
"TTFT - verify" are not the whole-prompt prefill + copy time of S1's served run and not comparable to it; copies are
still summed per prompt over its chunks (the prefix log line), so the copy MB / s stay comparable. A release forced by
a chunk is labelled "prefill" as before (no other stream decodes between these chunks: the clients run one at a
time), so releases during a chunked prompt are not told apart from one at a whole prompt's start.

Run 5b (12-25): moved into the repo from validation/nc95-n54-s2/s2_check.py (the copy runs 1-5 used) so the queue runs
the pinned commit's version and tests/test_n54_s5_clients_no_device.py runs it off the cards first. Run 5 opened but
sent no request; had it, n35_turns' prefix text of a chunked prompt carried the core's ", N chunks" and
ast.literal_eval raised here. The prefix dict now comes from n35_turns.parse_prefix, and the client's prefill_chunks
(the core's count) must match the cold prompts' chunk count. S2_V: the directory of the turns / serve files.
"""

import ast
import json
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from n35_turns import parse_prefix  # noqa: E402

V = os.environ.get("S2_V", "/data/q38fn-ws/validation/nc95-n54-s2")
TAG = os.environ.get("S2_TAG", "n54s2")  # run 4: S2_TAG=n54s4 (s4_queue.sh); run 5: n54s5
# run 5: the expectations follow the pool and the prompts (S2_POOL rows, S2_PROMPTS), not fixed numbers
POOL = int(os.environ.get("S2_POOL", "262144"))
PROMPTS = os.environ.get("S2_PROMPTS", f"{V}/prompts_s2.json")
BS, SEG, CHUNK = 2048, 8192, 8192
ROW_BYTES = 11520  # DSA + MTP cache bytes per row per card (9 states: 0.755 GB per 65,536 rows)


def turns(name):
    d = json.load(open(f"{V}/turns_{TAG}_{name}.json"))["turns"]
    for c in d.values():
        for t in c:
            t["pd"] = parse_prefix(t.get("prefix"))
    return d


def main():
    bad = []

    def want(ok, what):
        print(("ok   " if ok else "FAIL ") + what)
        if not ok:
            bad.append(what)

    a, c, b, a2, b2 = (turns(n) for n in ("a", "c", "b", "a2", "b2"))
    P = {p["id"]: len(p["tokens"]) for p in json.load(open(PROMPTS))}
    nA, nB, nC = P["idleA"], P["idleB"], P["growC"]
    gA, gB = nA // SEG * SEG, nB // SEG * SEG  # the last grid point of A / B (a host restore starts there or later)
    print(f"     pool {POOL} rows ({POOL // BS} blocks), A {nA}, B {nB}, C {nC} (+3000 decoded), grid A {gA}, B {gB}")
    a0, c0, b0 = a["idleA"][0], c["growC"][0], b["idleB"][0]
    a20, a21, b20 = a2["idleA"][0], a2["idleA"][1], b2["idleB"][0]
    def show(t):
        # copy times next to the TTFT (coordinator, S1: every served TTFT carries ~3.6-3.9 s of NC95_PREFIX_VERIFY row
        # checks): kv_rows_verify is that check, the rest are the real copies; TTFT - verify is the speed-relevant one
        cp = t["pd"].get("copies") or {}
        ver = (cp.get("kv_rows_verify") or [0, 0])[1]
        moved = {k: f"{v[0]:.0f} MB {v[1]:.3f} s" for k, v in cp.items() if k != "kv_rows_verify"}
        ttft = t.get("ttft_s", -1)
        return (f"lane {t.get('lane')} {t['pd'].get('mode')} start {t['pd'].get('start')} TTFT {ttft:.2f} s "
                f"(verify {ver:.2f} s, TTFT - verify {ttft - ver:.2f} s) copies {moved}")
    for name, t, n in (("a", a0, nA), ("c", c0, nC), ("b", b0, nB)):
        want(t.get("prefill_chunks") == -(-n // CHUNK),
             f"{name}: the prefill line's chunk count {t.get('prefill_chunks')} == {-(-n // CHUNK)} ({n} tokens)")
    want(a0["pd"].get("mode") == "cold", f"a: idleA cold: {show(a0)}")
    want(c0["pd"].get("mode") == "cold" and c0.get("lane") != a0.get("lane") and (c0.get("tokens") or 0) >= 2500,
         f"c: growC cold on the other lane (A's history stays until the pool needs it), {c0.get('tokens')} tokens: {show(c0)}")
    want(b0["pd"].get("mode") == "cold", f"b: idleB cold: {show(b0)}")
    want(a20["pd"].get("mode") == "host" and a20["pd"].get("start", 0) >= gA,
         f"a2 t0: idleA from the host (grid point >= {gA}): {show(a20)}")
    want(a20.get("ids") == a0.get("ids"), f"a2 t0 greedy ids == a t0 ({len(a0.get('ids') or [])} ids)")
    want(a21["pd"].get("mode") == "own", f"a2 t1: A's follow-up continues its lane: {show(a21)}")
    want(b20["pd"].get("mode") == "host" and b20["pd"].get("start", 0) >= gB,
         f"b2 t0: idleB from the host: {show(b20)}")
    want(b20.get("ids") == b0.get("ids"), f"b2 t0 greedy ids == b t0 ({len(b0.get('ids') or [])} ids)")
    log = open(f"{V}/serve_{TAG}.log", errors="replace").read()
    po = re.findall(r"nc95 paged: shared pool open lanes (\d+) rows (\d+) blocks (\d+) bs (\d+) states (\d+)", log)
    want(len(po) == 1 and po[0][0] == "2" and po[0][2] == str(POOL // BS + 1) and po[0][3] == str(BS),
         f"one shared pool of {POOL // BS} usable blocks opened: {po}")
    rel = re.findall(r"idle lane (\d+) released for another stream \((\d+) rows to the host\) in ([0-9.]+) s during (\w+)", log)
    for r in rel:
        gb = int(r[1]) * ROW_BYTES / 1e9
        print(f"     release: lane {r[0]} rows {r[1]} ({gb:.2f} GB per card) {r[2]} s during {r[3]}"
              + (f", {gb / float(r[2]):.2f} GB/s" if float(r[2]) > 0 else ""))
    want(len(rel) >= 4, f"idle-lane releases (c's decode takes A's, b takes C's, a2 takes B's, b2 takes A's): {len(rel)}")
    dec = [float(r[2]) for r in rel if r[3] == "decode"]
    want(bool(dec), f"a release during a decode step (the stall a reply sees): {dec} s")
    if dec and max(dec) > 0.5:
        print(f"NOTE the decode-time stall {max(dec):.2f} s is above ~0.5 s: trickle copies move up (coordinator)")
    st = re.findall(r"nc95 shared KV pool: (\{.*\})", log)
    ps = ast.literal_eval(st[-1]) if st else {}
    want(bool(ps) and ps.get("dry") == 0 and ps.get("sync_spill") == 0 and ps.get("idle_release", 0) >= 4,
         f"pool counters at close: idle_release {ps.get('idle_release')} blocks {ps.get('idle_release_blocks')} "
         f"rows {ps.get('idle_release_rows')} s {ps.get('idle_release_s', 0):.2f}, sync_spill {ps.get('sync_spill')}, "
         f"dry {ps.get('dry')}, grown {ps.get('grown')}")
    ex = ps.get("extents") or {}
    print(f"     extents (blocks per run, finished + live streams; the order real use produces): {ex}")
    want("PoolDry" not in log and "NC95_PREFIX_VERIFY failed" not in log and "retried cold" not in log
         and "hand-back failed" not in log, "no PoolDry, no VERIFY failure, no cold retry, no hand-back failure")
    want("chunked prefill (8192-token chunks" in log, "launch: chunked prefill with resident decode traces")
    want(re.search(r"nc95: chunked prefill: (no resident embedding table|largest free block)", log) is not None,
         "open: the chunked-prefill fit line")
    ch = re.findall(r"nc95 chunked prefill: lane (\d+) slot (\d+), chunk (\d+) to (\d+) of (\d+) tokens, ([0-9.]+) s", log)
    big = sorted({int(c[4]) for c in ch})
    print(f"     chunk lines {len(ch)}, prompt sizes chunked {big}, chunk s median "
          f"{sorted(float(c[5]) for c in ch)[len(ch) // 2] if ch else -1:.3f}")
    # the cold prompts A, C, B: a chunk line per chunk but the last (that one logs the prefill line; run 5b: was every
    # chunk, which only the host restores' chunk lines made up for)
    need = sum(-(-n // CHUNK) - 1 for n in (nA, nB, nC))
    want(len(ch) >= need and {nA, nB} <= set(big),
         f"the cold prompts A / B / C loaded in chunks (>= {need} chunk lines; A {nA} and B {nB} among {big})")
    res = re.findall(r"nc95 residency: (\w+) left (\d+) new block", log)
    want(not res, f"no residency section left new blocks (each releases every trace): {res[:4]}")
    print("post", "FAIL" if bad else "OK")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
