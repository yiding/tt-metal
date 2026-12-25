# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 target run T2 (served): the four tools/n38_target_prompts prompts against ONE nc95 vLLM server at
--max-num-seqs 4, staggered (each next prompt sent `--gap-s` seconds after the previous one's first token, as T1
lets the earlier lanes decode before the next arrives), streamed /v1/completions with the prompt as token ids (the
chat template is already in them), sampled with the server's defaults (the model card's generation_config; no
sampling field is sent, only a fixed seed per prompt), max_tokens --max-new, ending at EOS or max_tokens.

Per stream: send time, TTFT, completion tokens (usage), the stream's chunk times (a speculative step may deliver
several tokens in one chunk), decode tok/s after the first token, the longest gap between two chunks while another
prompt was loading (sent, no first token yet) and otherwise; the text. Aggregate: chunks/s while all streams decode.
Standard library only (job_multi.sh's clients run under the system python3).

Exit 0: every stream ended (finish_reason stop or length) with usage and no error; 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import urllib.request


def stream_one(url, model, rec, tokens, max_new, seed, timeout):
    body = {"model": model, "prompt": tokens, "max_tokens": max_new, "seed": seed, "stream": True,
            "stream_options": {"include_usage": True}, "skip_special_tokens": False}
    req = urllib.request.Request(f"{url}/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    rec["sent"] = time.time()
    text, times = [], []
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("usage"):
                    rec["usage"] = ev["usage"]
                for ch in ev.get("choices") or []:
                    piece = ch.get("text") or ""
                    if piece:
                        now = time.time()
                        if "first" not in rec:
                            rec["first"] = now
                            rec["first_event"].set()
                        times.append(now)
                        text.append(piece)
                    if ch.get("finish_reason"):
                        rec["finish"] = ch["finish_reason"]
    except Exception as e:  # noqa: BLE001 (recorded; the exit code fails)
        rec["error"] = f"{type(e).__name__}: {e}"
    finally:
        rec["first_event"].set()
        rec["end"] = time.time()
        rec["times"], rec["text"] = times, "".join(text)


def summarize(recs):
    out = {}
    for r in recs:
        t, first = r.get("times") or [], r.get("first")
        loading = [(o["sent"], o.get("first", o["end"])) for o in recs if o is not r and "sent" in o]
        gl = gn = 0.0
        for a, b in zip(t, t[1:]):
            if any(s < b and e > a for s, e in loading):
                gl = max(gl, b - a)
            else:
                gn = max(gn, b - a)
        n = (r.get("usage") or {}).get("completion_tokens")
        dec = (n - 1) / (r["end"] - first) if n and first and r["end"] > first else None
        out[r["id"]] = {"P": r["P"], "ttft_s": None if first is None else round(first - r["sent"], 3),
                        "tokens": n, "finish": r.get("finish"), "decode_tok_s": None if dec is None else round(dec, 2),
                        "chunks": len(t), "max_gap_while_loading_ms": round(1e3 * gl, 1),
                        "max_gap_otherwise_ms": round(1e3 * gn, 1), "error": r.get("error")}
    firsts = [r.get("first") for r in recs]
    agg = None
    if recs and all(firsts):
        a, b = max(firsts), min(r["end"] for r in recs)
        if b > a:
            n = sum(sum(1 for x in r["times"] if a <= x <= b) for r in recs)
            agg = {"window_s": round(b - a, 2), "chunks_per_s": round(n / (b - a), 2)}
    return {"per_stream": out, "all_decoding": agg}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="nc95")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--gap-s", type=float, default=2.0, help="seconds after a prompt's first token before the next")
    ap.add_argument("--seed", type=int, default=1225)
    ap.add_argument("--timeout", type=float, default=1800.0)
    ap.add_argument("--server-log")  # (job_multi.sh passes it; unused)
    a = ap.parse_args(argv)
    prompts = json.load(open(a.prompts))
    recs, threads = [], []
    t0 = time.time()
    for i, p in enumerate(prompts):
        rec = {"id": p["id"], "P": len(p["tokens"]), "first_event": threading.Event()}
        recs.append(rec)
        th = threading.Thread(target=stream_one, args=(a.url, a.model, rec, p["tokens"], a.max_new, a.seed + 101 * i,
                                                       a.timeout), daemon=True)
        th.start()
        threads.append(th)
        if i + 1 < len(prompts):
            rec["first_event"].wait(a.timeout)
            time.sleep(a.gap_s)
    for th in threads:
        th.join(a.timeout)
    s = summarize(recs)
    for r in recs:
        r.pop("first_event", None)
        for k in ("sent", "first", "end"):
            if r.get(k) is not None:
                r[k] = round(r[k] - t0, 3)
        r["times"] = [round(x - t0, 4) for x in r.get("times") or []]
    ok = bool(recs) and all(r.get("finish") in ("stop", "length") and r.get("usage") and not r.get("error")
                            for r in recs)
    json.dump({"args": vars(a), "ok": ok, "summary": s, "streams": recs}, open(a.out, "w"), indent=1)
    print("n38 target client", "PASS" if ok else "FAIL", json.dumps(s), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
