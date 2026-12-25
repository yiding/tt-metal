# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N54 s5c served checks (the S2 merge gate's served job; coordinator 12-25, after run 5b). One open, a 131,072-row
pool (64 blocks) shared by two streams, VERIFY on; clients in order (job_multi.sh, one at a time):
  a   idleA 100,000 alone: cold, whole (a lone prompt is not chunked: vLLM drops long_prefill_token_threshold when
      only one request is eligible), 64 tokens, then idle on its lane with 49 blocks
  c   growC 30,000 alone, 3,000 tokens (ignore_eos): 15 blocks beside idle A, none left; its decode needs a 16th
      block 714-720 tokens in (tests/test_n54_s5c_blocks_no_device.py): A released DURING a decode step
  dl  dshort (ctx8k, 400 tokens, ignore_eos) and idleB 100,000 in one group (--concurrency 2 --follow-after 50): B is
      sent once dshort has streamed 50 tokens, loads in 8,192-token chunks (13) while dshort decodes, one decode step
      per chunk
  d1  dshort alone, l1 idleB alone: greedy ids equal to their runs in dl
Prints, for the user (what one loading prompt costs the other chat): dshort's longest gap between tokens, its median
step before and during B's load, B's TTFT beside its lone 100k cold TTFT (run 5b: 24.8 s), and every release's
seconds split into host copies and VERIFY's row checks. Exit 1 on any failed check.
    S5C_V=dir S5C_TAG=tag S5C_PROMPTS=prompts_s5c.json python3 n54_s5c_check.py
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

V = os.environ.get("S5C_V", "/data/q38fn-ws/validation/nc95-n54-s2")
TAG = os.environ.get("S5C_TAG", "n54s5c")
PROMPTS = os.environ.get("S5C_PROMPTS", f"{V}/prompts_s5c.json")
POOL = int(os.environ.get("S5C_POOL", "131072"))
BS, CHUNK = 2048, 8192
LONE_100K_TTFT = 24.8  # run 5b: idleA 100,000 cold alone (VERIFY's share 0 there: no copies)
STALL_TOKENS = (680, 760)  # C's release step, 714-720 by acceptance (the off-card test), a chunk either side
RELEASE = re.compile(r"idle lane (\d+) released for another stream \((\d+) rows to the host\) in ([0-9.]+) s during "
                     r"(\w+)(?: \(copies ([0-9.]+) s, verify ([0-9.]+) s\))?")


def turns(name):
    d = json.load(open(f"{V}/turns_{TAG}_{name}.json"))["turns"]
    for c in d.values():
        for t in c:
            t["pd"] = parse_prefix(t.get("prefix"))
    return d


def stream_times(t):
    """[(absolute seconds since the client run's start, tokens)] of a turn recorded with --times"""
    return [(t["t_send"] + a, n) for a, n in (t.get("arrivals") or [])]


def gaps(arr):
    return [b[0] - a[0] for a, b in zip(arr, arr[1:])]


def main():
    bad = []

    def want(ok, what):
        print(("ok   " if ok else "FAIL ") + what)
        if not ok:
            bad.append(what)

    a, c, dl, d1, l1 = (turns(n) for n in ("a", "c", "dl", "d1", "l1"))
    P = {p["id"]: len(p["tokens"]) for p in json.load(open(PROMPTS))}
    a0, c0, D, L = a["idleA"][0], c["growC"][0], dl["dshort"][0], dl["idleB"][0]
    D1, L1 = d1["dshort"][0], l1["idleB"][0]
    print(f"     pool {POOL} rows ({POOL // BS} blocks); prompts {P}")

    def cp(t):
        x = t["pd"].get("copies") or {}
        ver = (x.get("kv_rows_verify") or [0, 0])[1]
        return ver, {k: f"{v[0]:.0f} MB {v[1]:.3f} s" for k, v in x.items() if k != "kv_rows_verify"}

    for name, t in (("a", a0), ("c", c0), ("d1", D1), ("l1", L1)):
        ver, moved = cp(t)
        want(t.get("prefill_chunks") is None,
             f"{name}: a lone prompt loads whole (prefill_chunks {t.get('prefill_chunks')}): lane {t.get('lane')} "
             f"{t['pd'].get('mode')} start {t['pd'].get('start')} TTFT {t.get('ttft_s', -1):.2f} s "
             f"(verify {ver:.2f} s) copies {moved}")
    want(a0["pd"].get("mode") == "cold" and c0["pd"].get("mode") == "cold" and c0.get("lane") != a0.get("lane")
         and c0.get("tokens") == 3000, f"a, c cold on two lanes, c {c0.get('tokens')} tokens")
    log = open(f"{V}/serve_{TAG}.log", errors="replace").read()
    rel = RELEASE.findall(log)
    for r in rel:
        gb = int(r[1]) * 11520 / 1e9
        sp = f", copies {r[4]} s, verify {r[5]} s" if r[4] else ""
        raw = f", {gb / float(r[4]):.2f} GB/s raw" if r[4] and float(r[4]) > 0 else ""
        print(f"     release: lane {r[0]} rows {r[1]} ({gb:.2f} GB per card) {r[2]} s during {r[3]}{sp}{raw}")
    want(len(rel) == 1 and rel[0][0] == str(a0.get("lane")) and rel[0][3] == "decode"
         and int(rel[0][1]) == P["idleA"] + 63,
         f"exactly one idle release: A's lane during C's decode, {P['idleA'] + 63} rows (got {rel})")
    ca = stream_times(c0)
    if len(ca) > 1:
        g = gaps(ca)
        j = max(range(len(g)), key=g.__getitem__)
        at = sum(n for _, n in ca[: j + 1])
        want(STALL_TOKENS[0] <= at <= STALL_TOKENS[1],
             f"C's longest gap {g[j]:.3f} s after token {at} (predicted 714-720: the step that needs a 16th block); "
             f"C's median step {statistics.median(g):.3f} s")
    else:
        want(False, "C's token arrivals recorded (--times)")
    # (b) the load beside a decoding stream
    da, l_send = stream_times(D), L["t_send"]
    l_first = l_send + (L.get("ttft_s") or 0)
    before = [x for x in da if x[0] < l_send]
    during = [x for x in da if l_send <= x[0] <= l_first]
    after = [x for x in da if x[0] > l_first]
    gb, gd, ga = gaps(before), gaps([before[-1]] + during if before else during), gaps(da)
    ch = re.findall(r"nc95 chunked prefill: lane (\d+) slot \d+, chunk (\d+) to (\d+) of (\d+) tokens, ([0-9.]+) s", log)
    lch = [x for x in ch if int(x[3]) == P["idleB"]]
    want(L["pd"].get("mode") == "cold" and L.get("prefill_chunks") == -(-P["idleB"] // CHUNK)
         and len(lch) == L.get("prefill_chunks", 0) - 1,
         f"dl: B {P['idleB']} cold in {L.get('prefill_chunks')} chunks ({len(lch)} chunk lines + the prefill line), "
         f"lane {L.get('lane')} beside dshort on lane {D.get('lane')}")
    want(sum(n for _, n in before) >= 50, f"dl: B sent after dshort's {sum(n for _, n in before)} tokens (>= 50)")
    want(len(during) >= (L.get("prefill_chunks") or 0) - 1,
         f"dl: dshort stepped during the load: {len(during)} streamed chunks over {L.get('prefill_chunks')} prefill "
         f"chunks (one decode step per chunk)")
    want(bool(after), f"dl: dshort still decoding after B's first token ({len(after)} chunks after)")
    want(D.get("tokens") == 400, f"dl: dshort {D.get('tokens')} tokens")
    if gb and gd:
        print(f"     dshort: median step before the load {statistics.median(gb):.3f} s, during "
              f"{statistics.median(gd):.3f} s, longest gap during {max(gd):.3f} s, longest overall {max(ga):.3f} s")
    lt = L.get("ttft_s") or -1
    ver, moved = cp(L)
    print(f"     B's TTFT beside a decoding stream {lt:.2f} s (verify {ver:.2f} s, TTFT - verify {lt - ver:.2f} s) vs "
          f"{LONE_100K_TTFT} s alone (run 5b): x{(lt - ver) / LONE_100K_TTFT:.2f}; copies {moved}; chunk s median "
          f"{statistics.median(float(x[4]) for x in lch) if lch else -1:.3f}")
    want(D1.get("ids") == D.get("ids"), f"d1: dshort alone == dshort beside the load ({len(D.get('ids') or [])} ids)")
    want(L1.get("ids") == L.get("ids"), f"l1: idleB alone == idleB loaded beside dshort ({len(L.get('ids') or [])} ids)")
    po = re.findall(r"nc95 paged: shared pool open lanes (\d+) rows (\d+) blocks (\d+) bs (\d+) states (\d+)", log)
    want(len(po) == 1 and po[0][0] == "2" and po[0][2] == str(POOL // BS + 1), f"one shared pool of {POOL // BS} blocks: {po}")
    st = re.findall(r"nc95 shared KV pool: (\{.*\})", log)
    ps = ast.literal_eval(st[-1]) if st else {}
    want(bool(ps) and ps.get("dry") == 0 and ps.get("sync_spill") == 0 and ps.get("idle_release") == 1,
         f"pool counters at close: idle_release {ps.get('idle_release')}, sync_spill {ps.get('sync_spill')}, "
         f"dry {ps.get('dry')}, grown {ps.get('grown')}, extents {ps.get('extents')}")
    want("PoolDry" not in log and "NC95_PREFIX_VERIFY failed" not in log and "retried cold" not in log
         and "hand-back failed" not in log, "no PoolDry, no VERIFY failure, no cold retry, no hand-back failure")
    want("chunked prefill (8192-token chunks" in log, "launch: chunked prefill with resident decode traces")
    res = re.findall(r"nc95 residency: (\w+) left (\d+) new block", log)
    want(not res, f"no residency section left new blocks: {res[:4]}")
    print("post", "FAIL" if bad else "OK")
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
