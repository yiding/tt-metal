"""D33 serve client (from validation/d30/d30_client.py; stdlib; run by run-serve.sh: `python3 d33_client.py OUT PORT JOBS...`).

A JOB is PART[|PART...]: the parts' items interleaved into one queue served with --conc in flight. A PART is
SET:FIRST:COUNT:TOKENS[:SEEDBASE]. SET is thinking / instruct (validation/d20/workload.json) or code / json / long /
chat (validation/d33/workload33.json). chat items are conversations: the turn-1 prompt, then each follow-up appended
after the model's own reply (with <|im_end|> appended if the reply did not end with it), sequentially, TOKENS each.
All sampled at temperature 1.0, top_p 0.95, top_k 20, min_p 0 (the recommended settings), EOS stops, no logprobs (an
MTP launch speculates every request). Writes OUT/client.json (per request: ids, stamps, sent / done, perf_counter clock =
CLOCK_MONOTONIC, the server's perf_counter_ns clock) and prints a summary line per job.
"""

import argparse
import json
import os
import queue
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("port", type=int)
ap.add_argument("jobs", nargs="+")
ap.add_argument("--conc", type=int, default=1)
a = ap.parse_args()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
base = f"http://127.0.0.1:{a.port}"
W = json.load(open("/data/q38fn-ws/validation/d20/workload.json"))
W.update({k: v for k, v in json.load(open("/data/q38fn-ws/validation/d33/workload33.json")).items() if not k.startswith("_")})
SAMPLED = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
IM_END = 248046


def stream(prompt, tokens, seed):
    body = {"model": "q38fn", "prompt": prompt, "max_tokens": tokens, "ignore_eos": False, "return_token_ids": True,
            "stream": True, **SAMPLED, "seed": seed}
    entry = {"prompt_tokens": len(prompt), "ids": [], "stamps": [], "sent": time.perf_counter()}
    req = urllib.request.Request(base + "/v1/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=14400) as resp:
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                for ch in json.loads(line[6:]).get("choices", []):
                    if ch.get("finish_reason"):
                        entry["finish_reason"] = ch["finish_reason"]
                    new = ch.get("token_ids") or []
                    entry["ids"] += new
                    entry["stamps"] += [time.perf_counter()] * len(new)
    except urllib.error.HTTPError as e:
        entry.update(status=e.code, body=e.read().decode()[:2000])
    except Exception as e:  # noqa: BLE001
        entry.update(status=-1, body=repr(e)[:2000])
    entry["done"] = time.perf_counter()
    return entry


def run_item(item):
    prompt = json.loads(item["prompt"]) if isinstance(item["prompt"], str) else list(item["prompt"])
    turns = []
    for t, follow in enumerate([None] + list(item.get("follows", []))):
        if follow is not None:
            prev = turns[-1]
            reply = list(prev["ids"])
            if not reply or reply[-1] != IM_END:
                reply.append(IM_END)
            prompt = prompt + reply + follow
        entry = stream(prompt, item["tokens"], item["seed"] + 100 * t)
        entry.update(job=item["job"], set=item["set"], name=item["name"] + (f"/t{t}" if item.get("follows") else ""),
                     seed=item["seed"] + 100 * t, turn=t)
        turns.append(entry)
        if entry.get("status"):
            break
    return turns


def items_of(part, job):
    p = part.split(":")
    name, first, count, tokens = p[0], int(p[1]), int(p[2]), int(p[3])
    seed_base = int(p[4]) if len(p) > 4 else 1000
    return [{"job": job, "set": name, "name": src["name"], "prompt": src["prompt"], "follows": src.get("follows", []),
             "tokens": tokens, "seed": seed_base + first + k} for k, src in enumerate(W[name][first: first + count])]


report = {"load_at_start": os.getloadavg(), "jobs": a.jobs, "conc": a.conc, "requests": [], "summary": []}
for job in a.jobs:
    lists = [items_of(part, job) for part in job.split("|")]
    merged = [x for group in __import__("itertools").zip_longest(*lists) for x in group if x is not None]
    todo = queue.Queue()
    for item in merged:
        todo.put(item)
    results, lock = [], threading.Lock()

    def worker():
        while True:
            try:
                item = todo.get_nowait()
            except queue.Empty:
                return
            entries = run_item(item)
            with lock:
                results.extend(entries)

    started = time.perf_counter()
    threads = [threading.Thread(target=worker) for _ in range(a.conc)]
    for t in threads:
        t.start()
        time.sleep(0.2)
    for t in threads:
        t.join()
    wall = time.perf_counter() - started
    ok = [r for r in results if not r.get("status")]
    tokens = sum(len(r["ids"]) for r in ok)
    summary = {"job": job, "requests": len(results), "errors": len(results) - len(ok), "tokens": tokens,
               "wall_s": round(wall, 2), "agg_tok_s": round(tokens / wall, 2), "load": os.getloadavg()}
    report["summary"].append(summary)
    report["requests"] += sorted(results, key=lambda r: r["sent"])
    print(json.dumps(summary), flush=True)
    json.dump(report, open(out / "client.json", "w"))
report["load_at_end"] = os.getloadavg()
json.dump(report, open(out / "client.json", "w"))
