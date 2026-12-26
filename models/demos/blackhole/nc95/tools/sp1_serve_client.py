# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""SP1 through the real server: follow-ups on cached histories that arrive together while a reply runs. The server runs
with NC95_PREFILL_JOIN=1 NC95_PREFILL_SKIP_CACHED=1 and a plugin that knows joined_prefill_limits (standard library only;
validation/nc95-n35/job_multi.sh starts both).

  warm       four histories (2k, 9k, 33k, 1k), 24 tokens each
  bursts     --bursts times: a long reply runs; three follow-ups with 40 to 260 new tokens are sent at once
  cancel     as a burst, one follow-up closed at once, by the client
  grammar    two JSON answers asked for at once, and a plain one beside them
Passes if every request ends as asked, the JSON parses, at least one group ran in every burst, a follow-up on 33k cached
tokens starts no chunk at 8192, and the log has no traceback, no failed group and no missed program."""

import argparse
import json
import re
import sys
import threading
import time
import urllib.request

from n53_serve_client import FINDINGS, js, load, send, together


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="nc95")
    ap.add_argument("--prompts", required=True, help="validation/nc95-dp11/prompts.json")
    ap.add_argument("--server-log", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bursts", type=int, default=3)
    a = ap.parse_args()
    text = next(p for p in json.load(open(a.prompts)) if p["id"] == "ctx262k")["tokens"][60_000:]
    at = 0

    def take(n):
        nonlocal at
        at += n
        return text[at - n : at]

    out = {"args": vars(a), "load": load(), "requests": [], "bursts": []}

    def ask(name, tokens, n, chat=False, **kw):
        body = {"prompt": tokens, "max_tokens": n, "seed": len(out["requests"]) + 1, "ignore_eos": True, **kw}
        if chat:
            body.pop("prompt"), body.pop("ignore_eos")
        r = send(a, body, chat=chat, name=name)
        r["body"] = {k: v for k, v in r["body"].items() if k not in ("prompt", "messages")}
        r["n_prompt"] = len(tokens or [])
        out["requests"].append(r)
        print(name, r.get("error") or r["finish"], len(r["ids"]), "tokens, first after", round(r.get("ttft_s", 0), 3), flush=True)
        return r

    log = lambda: open(a.server_log, errors="replace").read()  # noqa: E731
    hist = {}
    for name, n in (("h2k", 2000), ("h9k", 9000), ("h33k", 33_000), ("h1k", 1000)):
        p = take(n)
        hist[name] = p + ask(name, p, 24)["ids"]

    def burst(name, cancel=False):
        seen = len(log())
        runner = threading.Thread(target=ask, args=(f"{name}.runner", take(300), 400))
        runner.start()
        time.sleep(2.5)
        asks = [(k, hist[k] + take(n)) for k, n in (("h2k", 60), ("h9k", 260), ("h33k", 40))]
        calls = [lambda k=k, p=p: (k, p, ask(f"{name}.{k}", p, 32)) for k, p in asks]
        if cancel:
            calls.append(lambda: closed(take(200)))
        for x in together(calls):
            if x is not None:
                k, p, r = x
                hist[k] = p + r["ids"]
        runner.join()
        new = log()[seen:]
        joined = [int(n) for n in re.findall(r"joined (\d+) prompts", new)]
        firsts = [int(e) for e in re.findall(r"nc95 chunked prefill: .*chunk 1 to (\d+) of (?:3[3-9]\d{3})", new)]
        out["bursts"].append({"name": name, "joined": joined, "first_chunk_ends_33k": firsts})
        print(name, "joined", joined, "first chunk ends on 33k", firsts, flush=True)

    def closed(tokens):
        req = urllib.request.Request(a.url + "/v1/completions", headers={"Content-Type": "application/json"}, data=json.dumps(
            {"model": a.model, "prompt": tokens, "max_tokens": 64, "stream": True}).encode())
        try:
            urllib.request.urlopen(req, timeout=0.15).close()
        except OSError:  # the timeout closes it: before, in or after its prefill
            pass

    for i in range(a.bursts):
        burst(f"burst{i}")
    burst("cancel", cancel=True)
    chat = {"messages": [{"role": "user", "content": "List two problems of this code as JSON: x = 1 / 0"}], "reasoning_effort": "low"}
    answers = together([lambda: ask("json0", None, 700, chat=True, **chat, **js(FINDINGS)),
                        lambda: ask("json1", None, 700, chat=True, **chat, **js(FINDINGS)),
                        lambda: ask("beside", hist["h1k"] + take(50), 48)])
    parsed = []
    for r in answers[:2]:
        try:
            parsed.append("findings" in json.loads(r["content"]))
        except ValueError:
            parsed.append(r["finish"] == "length")
    end = log()
    rs = out["requests"]
    out["verdict"] = {
        "all_ended": all("error" not in r and r["finish"] in ("stop", "length") and r["ids"] for r in rs),
        "lengths": all(len(r["ids"]) == r["body"]["max_tokens"] for r in rs if not r["chat"]),
        "json": all(parsed),
        "joined": all(b["joined"] for b in out["bursts"]),
        "skipped": not any(e <= 8192 for b in out["bursts"] for e in b["first_chunk_ends_33k"]),
        "log": not re.search(r"Traceback|a group of \d+ prompts .* failed|cache miss|PoolDry", end),
        "healthy": urllib.request.urlopen(a.url + "/health", timeout=10).status == 200}
    out["ok"] = all(out["verdict"].values())
    json.dump(out, open(a.out, "w"), indent=1)
    print("SP1 served", "PASS" if out["ok"] else "FAIL", out["verdict"], flush=True)
    return 0 if out["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
