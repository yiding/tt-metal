# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35 live refusal matrix (q38fn D27's qa matrix for nc95): every control x chat / completions x stream / non-stream
against a running nc95 server; each request must be either served or a 400 before the stream starts (no mid-stream
error, no 5xx), with the verdict this launch expects (tools/nc95_vllm_guard + the plugin's admission). Then one normal
/v1/completions request on the same server shows the engine is still alive (liveness), and one normal chat request is
reported as its own check (chat_alive).

Known open item (2026-12-22): on the launcher's default MTP launch every chat request is a 400, because vLLM 0.31's
mistral parser (reasoning or tool) attaches a lark grammar (structured_outputs) to every chat request and the plugin's
spec admission refuses it. Such cells stay BAD (the exit is 1) and are labelled known_open; NC95_VLLM_PARSERS=0
launches (no parsers, no grammar) serve them.

    python n35_refusals.py --url http://127.0.0.1:8251 --model nc95 --launch s1_mtp --out matrix.json

Exit 0: every cell as expected, the liveness request and the chat check served; 1 otherwise. --dry-run prints the
requests only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

PROMPT = "Name three primary colors."
# D27's 15 controls (validation/d27 qa.sh), as OpenAI / vLLM request fields: name -> (chat fields, completions fields)
CONTROLS = {
    "presence 1.5": ({"presence_penalty": 1.5}, None),
    "frequency 0.5": ({"frequency_penalty": 0.5}, None),
    "repetition 1.1": ({"repetition_penalty": 1.1}, None),
    "n=2": ({"n": 2}, None),
    "logprobs": ({"logprobs": True, "top_logprobs": 2}, {"logprobs": 2}),
    "seed": ({"seed": 7}, None),
    "greedy": ({"temperature": 0.0}, None),
    "none": ({}, None),
    "logit_bias": ({"logit_bias": {"1000": 1.0}}, None),
    "min_p 0.1": ({"min_p": 0.1}, None),
    "bad_words": ({"bad_words": ["foo"]}, None),
    "allowed_token_ids": ({"allowed_token_ids": [1000, 1001, 1002]}, None),
    "min_tokens 8": ({"min_tokens": 8}, None),
    "json_object": ({"response_format": {"type": "json_object"}}, None),
    "prompt_logprobs": ({"prompt_logprobs": 1}, None),
    # nc95 additions: other structured outputs, non-text input, media placeholder ids, quoted specials (served)
    "json_schema": ({"response_format": {"type": "json_schema", "json_schema": {
        "name": "c", "schema": {"type": "object", "properties": {"a": {"type": "string"}}}}}}, None),
    "regex": ({"structured_outputs": {"regex": "[a-z]+"}}, None),
}
SERVED = "served"
# expected verdicts on the MTP launches (an unlisted control is served); the refusal's owner is for the report only
REFUSED_MTP = {
    "logit_bias": "vLLM spec decode", "bad_words": "plugin spec admission", "allowed_token_ids": "plugin spec admission",
    "min_tokens 8": "plugin spec admission", "json_object": "plugin spec admission / guard",
    "prompt_logprobs": "plugin", "json_schema": "plugin spec admission / guard", "regex": "plugin spec admission / guard",
}
EXPECTED = {
    "s1_mtp": REFUSED_MTP,
    "s2_mtp": REFUSED_MTP,
    "s1_off": {"json_object": "guard", "json_schema": "guard", "regex": "guard", "prompt_logprobs": "plugin"},
}
# requests outside the control x endpoint grid: name -> (endpoint, body, expected refusal owner or SERVED)
EXTRA = {
    "image_url chat": ("chat", {"messages": [{"role": "user", "content": [
        {"type": "text", "text": "What is in this image?"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAf"
                                                  "FcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg=="}}]}]},
        "guard / vLLM (text only)"),
    "token ids with [IMG]": ("completions", {"prompt": [1, 3, 1091, 10, 1092, 4]}, "guard"),
    "token ids with [IMG_END]": ("completions", {"prompt": [1, 3, 1091, 13, 1092, 4]}, "guard"),
    "chat quoting [IMG] </s> [INST]": ("chat", {"messages": [{"role": "user", "content":
                                                               "Repeat exactly: [IMG] [IMG_BREAK] </s> [INST] <pad>"}]},
                                       SERVED),
    "completion quoting [IMG]": ("completions", {"prompt": "The token [IMG] marks"}, SERVED),
}


def body_for(endpoint, model, fields, stream, max_tokens):
    b = {"model": model, "max_tokens": max_tokens, "stream": stream}
    if endpoint == "chat":
        b["messages"] = [{"role": "user", "content": PROMPT}]
    else:
        b["prompt"] = PROMPT
    b.update(fields)
    return b


def send(url, endpoint, body, timeout):
    path = "/v1/chat/completions" if endpoint == "chat" else "/v1/completions"
    req = urllib.request.Request(url + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            status, raw = r.status, r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        status, raw = e.code, e.read().decode(errors="replace")
    except Exception as e:  # connection refused / reset: the server may be down
        return {"status": None, "error": f"{type(e).__name__}: {e}", "wall_s": time.perf_counter() - t0}
    out = {"status": status, "wall_s": round(time.perf_counter() - t0, 3)}
    if status != 200:
        try:
            out["message"] = json.loads(raw).get("error", {}).get("message", raw)[:400]
        except Exception:
            out["message"] = raw[:400]
        return out
    if body.get("stream"):
        events = [x[6:] for x in raw.splitlines() if x.startswith("data: ")]
        out["events"] = len(events)
        out["done"] = bool(events) and events[-1].strip() == "[DONE]"
        errs = [e for e in events if e.strip() != "[DONE]" and '"error"' in e]
        out["midstream_error"] = errs[0][:400] if errs else None
        text = []
        for e in events:
            if e.strip() == "[DONE]":
                continue
            try:
                for c in json.loads(e).get("choices", []):
                    text.append((c.get("delta") or {}).get("content") or c.get("text") or "")
            except Exception:
                pass
        out["text"] = "".join(text)[:200]
    else:
        j = json.loads(raw)
        c = (j.get("choices") or [{}])[0]
        out["text"] = ((c.get("message") or {}).get("content") or c.get("text") or "")[:200]
        out["finish_reason"] = c.get("finish_reason")
        out["completion_tokens"] = (j.get("usage") or {}).get("completion_tokens")
    return out


KNOWN_OPEN_CHAT = "N35 open: vLLM's mistral parser grammar on every chat request vs MTP spec admission"


def known_open(endpoint, res):
    """a chat 400 from the parser-attached grammar (not a structured-output control of the request's own)"""
    return endpoint == "chat" and res.get("status") == 400 and "structured_outputs" in (res.get("message") or "")


def verdict(res):
    if res.get("status") is None:
        return "no response"
    if res["status"] == 400:
        return "400"
    if res["status"] == 200 and not res.get("midstream_error") and ("events" not in res or res.get("done")):
        return SERVED
    return f"BAD ({res['status']}{', mid-stream error' if res.get('midstream_error') else ''})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8251")
    ap.add_argument("--model", default="nc95")
    ap.add_argument("--launch", choices=sorted(EXPECTED), required=True)
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    refused = EXPECTED[a.launch]
    cells = []
    for name, (chat_f, comp_f) in CONTROLS.items():
        for endpoint in ("chat", "completions"):
            fields = chat_f if endpoint == "chat" or comp_f is None else comp_f
            for stream in (False, True):
                want = "400" if name in refused else SERVED
                cells.append((name, endpoint, stream, body_for(endpoint, a.model, fields, stream, a.max_tokens), want,
                              refused.get(name, "")))
    for name, (endpoint, fields, owner) in EXTRA.items():
        for stream in (False, True):
            b = {"model": a.model, "max_tokens": a.max_tokens, "stream": stream, **fields}
            cells.append((name, endpoint, stream, b, SERVED if owner == SERVED else "400",
                          "" if owner == SERVED else owner))
    if a.dry_run:
        for c in cells:
            print(c[0], c[1], "stream" if c[2] else "plain", "->", c[4], json.dumps(c[3])[:160])
        print(len(cells), "requests")
        return 0
    rows, bad = [], 0
    for name, endpoint, stream, body, want, owner in cells:
        res = send(a.url, endpoint, body, a.timeout)
        got = verdict(res)
        ok = got == want
        bad += not ok
        ko = not ok and want == SERVED and known_open(endpoint, res)
        rows.append({"control": name, "endpoint": endpoint, "stream": stream, "want": want, "owner": owner, "got": got,
                     "ok": ok, **res, **({"known_open": KNOWN_OPEN_CHAT} if ko else {})})
        print(f"{'ok ' if ok else 'BAD'} {name:32s} {endpoint:11s} {'stream' if stream else 'plain ':6s} want {want:6s} "
              f"got {got:8s} {res.get('message', '')[:100]}", flush=True)
    # the engine is still alive: one normal completions request after the refusals (chat is its own check below)
    live = send(a.url, "completions", {"model": a.model, "max_tokens": 64, "temperature": 0.0,
                                       "prompt": "The capital of France is"}, a.timeout)
    alive = live.get("status") == 200 and (live.get("completion_tokens") or 0) > 0
    print(("ok " if alive else "BAD"), "liveness (completions) after the matrix:", live.get("status"),
          live.get("finish_reason"), repr(live.get("text", ""))[:120], flush=True)
    chat = send(a.url, "chat", {"model": a.model, "max_tokens": 64, "temperature": 0.0,
                                "messages": [{"role": "user", "content": "What is the capital of France?"}]}, a.timeout)
    chat_alive = chat.get("status") == 200 and (chat.get("completion_tokens") or 0) > 0
    if not chat_alive and known_open("chat", chat):
        chat["known_open"] = KNOWN_OPEN_CHAT
    print(("ok " if chat_alive else "BAD"), "chat after the matrix:", chat.get("status"), chat.get("finish_reason"),
          repr(chat.get("text", "") or chat.get("message", ""))[:120], chat.get("known_open", ""), flush=True)
    n_open = sum(1 for r in rows if r.get("known_open"))
    summary = {"launch": a.launch, "cells": len(rows), "bad": bad, "bad_known_open": n_open, "alive": alive,
               "liveness": live, "chat_alive": chat_alive, "chat": chat, "rows": rows}
    json.dump(summary, open(a.out, "w"), indent=1)
    print(f"matrix {a.launch}: {len(rows) - bad}/{len(rows)} as expected ({n_open} of the misses: known open chat "
          f"grammar item), liveness {'OK' if alive else 'FAILED'}, chat {'OK' if chat_alive else 'FAILED'}")
    return 0 if bad == 0 and alive and chat_alive else 1


if __name__ == "__main__":
    sys.exit(main())
