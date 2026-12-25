# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35 stage 4 client: drive a running `nc95_vllm_serve.sh serve` (stdlib only) and compare with tools/n23_bench.

  greedy   completions on token-id prompts (temperature 0, return_token_ids): token ids vs the bench's greedy gen;
  sampled  the same prompts at temperature 1.0 with the bench's seeds (seed_for(base, id, 0)): ids vs the bench's
           sampled gen (same draws: the device keys them by (seed, position)), streamed: decode tok/s per request;
  chat     sampled chat completions (reasoning_effort low / high), streamed: TTFT and inter-token gaps, reasoning split;
           --chat-parsers off (a NC95_VLLM_PARSERS=0 launch): no reasoning split, the thinking text is inside content
           (required: content, no reasoning_content). On the default MTP launch every chat request is a 400 (vLLM's
           mistral parser grammar vs the spec admission): FAIL, labelled known_open (N35 open item);
  ttft     ctx1k / ctx8k / ctx32k prompts, 2 output tokens, streamed: time to the first token (each twice);
  pairs    (--concurrency 2) the prompts two at a time: per-request ids (greedy) and aggregate tok/s (sampled), and
           "mixed_min_p": each pair's first request at the defaults, the second at min_p 0, concurrently, ids vs refs;
           strict (default; nc95 with N45 + N45b): every request, on either lane, must equal the prompt's
           reference, and the reference files' runs of a prompt (queue run, n35_refs --lane-swap on both lanes)
           must agree; --lane1-schedule-dependent (fallback, nc95 before N45, whose lane-1 draws follow the
           partner's timing: ref_gens) uses lane-0 references, compares only the lane-0 member of a pair (lanes from
           the --server-log prefill lines by seed) and requires the lane-1 member to complete.
  defaults the server log's "Default vLLM sampling parameters have been overridden" line (--server-log) carries exactly
           the view's generation_config.json: temperature 1.0, top_p 1.0, min_p 0.005;
  minp     per prompt: a request with no sampling fields (seed only) = the seeded reference at temperature 1.0 /
           top_p 1.0 / min_p 0.005; the same with min_p 0.005 sent explicitly is accepted (no 400 with MTP on) and
           gives the same ids; min_p 0 sent explicitly = the min_p 0 reference (--ref-min-p0) and differs from the
           default for some prompt (else the check reports it as inconclusive).

    python tools/n35_serve_gate.py --url http://127.0.0.1:8251 --prompts .../bench_prompts.json --out gate.json \
        [--ref ref_b1.json] [--concurrency 2]
"""

import argparse
import ast
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib

EOS = 2


def seed_for(base, pid, rep):  # tools/n23_bench.seed_for
    return (zlib.crc32(pid.encode()) ^ (base + rep * 0x9E3779B9)) & ((1 << 63) - 1)


def post(url, body, stream=False, timeout=1800, on_event=None):
    """on_event(seconds since the request, chunk): called per streamed chunk as it arrives (N54 s5c: a client starts
    its next request once this one has streamed N tokens)"""
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    try:
        r = urllib.request.urlopen(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        return {"error": e.code, "body": e.read().decode(errors="replace")[:2000], "t": time.perf_counter() - t0}
    if not stream:
        out = json.loads(r.read())
        out["_wall"] = time.perf_counter() - t0
        return out
    events = []  # (seconds since the request, chunk)
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        events.append((time.perf_counter() - t0, json.loads(data)))
        if on_event is not None:
            on_event(*events[-1])
    return {"events": events, "_wall": time.perf_counter() - t0, "_t0": t0}


def wait_health(url, timeout):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            if urllib.request.urlopen(url + "/health", timeout=5).status == 200:
                return time.time() - t0
        except Exception:
            pass
        time.sleep(5)
    raise SystemExit(f"server not healthy after {timeout} s")


def strip_eos(ids):
    ids = list(ids)
    return ids[: ids.index(EOS) + 1] if EOS in ids else ids


def chunk_tokens(c, key="completion"):
    """the tokens one streamed chunk carried (0: a chunk without tokens)"""
    ch = c["choices"][0] if c.get("choices") else None
    if ch is None:
        return 0
    ids = ch.get("token_ids") or []
    if key == "chat":
        d = ch.get("delta", {})
        return len(ids) if ids else int(bool(d.get("content") or d.get("reasoning_content") or d.get("reasoning")))
    return len(ids) if ids else int(bool(ch.get("text")))


def stream_stats(ev, key):
    """per chunk: arrival time and the tokens it carried"""
    arr = []
    for t, c in ev:
        ch = c["choices"][0] if c.get("choices") else None
        if ch is None:
            continue
        ids = ch.get("token_ids") or []
        if key == "chat":
            d = ch.get("delta", {})
            n = len(ids) if ids else int(bool(d.get("content") or d.get("reasoning_content") or d.get("reasoning")))
        else:
            n = len(ids) if ids else int(bool(ch.get("text")))
        if n:
            arr.append((t, n, ids))
    if not arr:
        return {"chunks": 0}
    toks = sum(n for _, n, _ in arr)
    gaps = sorted(b[0] - a[0] for a, b in zip(arr, arr[1:]))
    out = {"ttft_s": arr[0][0], "chunks": len(arr), "tokens": toks, "last_s": arr[-1][0],
           "ids": [i for _, _, ids in arr for i in ids]}
    if len(arr) > 1:
        out["decode_tok_s"] = (toks - arr[0][1]) / (arr[-1][0] - arr[0][0])
        out["gap_ms_p50"] = 1e3 * gaps[len(gaps) // 2]
        out["gap_ms_p90"] = 1e3 * gaps[int(len(gaps) * 0.9)]
        out["gap_ms_max"] = 1e3 * gaps[-1]
        out["tokens_per_chunk"] = toks / len(arr)
    return out


KNOWN_OPEN_CHAT = "N35 open: vLLM's mistral parser grammar on every chat request vs MTP spec admission"
DEFAULTS = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}  # the view's generation_config.json (model card)


def completion(url, model, p, max_new, temperature, seed=None, stream=False, fields=None, on_event=None,
               times=False):
    """temperature None: no sampling fields at all (the server's defaults apply); fields: extra request fields.
    Streamed: on_event(seconds since the request, chunk) per chunk as it arrives; times: the result also carries
    t_send (time.perf_counter() at the request) and arrivals [[seconds since the request, tokens], ...] per chunk
    with tokens (N54 s5c: the gaps of a decoding stream while another prompt loads)."""
    body = {"model": model, "prompt": p["tokens"], "max_tokens": max_new, "return_token_ids": True}
    if temperature is not None:
        body.update({"temperature": temperature, "top_p": 1.0})
    body.update(fields or {})
    if seed is not None:
        body["seed"] = seed
    if stream:
        body["stream"] = True
        r = post(url + "/v1/completions", body, stream=True, on_event=on_event)
        if "error" in r:
            return r
        s = stream_stats(r["events"], "completion")
        s["wall_s"] = r["_wall"]
        if times:
            s["t_send"] = r["_t0"]
            s["arrivals"] = [[round(t, 4), n] for t, n in ((t, chunk_tokens(c)) for t, c in r["events"]) if n]
        return s
    r = post(url + "/v1/completions", body)
    if "error" in r:
        return r
    ch = r["choices"][0]
    return {"ids": ch.get("token_ids"), "finish": ch.get("finish_reason"), "wall_s": r["_wall"],
            "usage": r.get("usage")}


def ref_gens(path, arm, greedy, min_p=None, lane_free=True):
    """{prompt id: {label: gen}} from an n23_bench / n35_refs JSON: B=1 items ({"b1": gen}); B=2 greedy: the seqs (any
    lane: argmax draws nothing); B=2 sampled: one reference per prompt ({"b2": gen}; fallback {"lane0": gen}).
    lane_free (default; nc95 with N45 + N45b: draws keyed per request, draft laws kept across decoder switches): every
    run of a prompt in the file -- the queue run on either lane and n35_refs --lane-swap's runs on both lanes -- must
    agree, else the file itself shows schedule-dependent draws (SystemExit).
    not lane_free (the fallback, nc95 before N45): lane 0 only (the queue run's lane-0 seqs and the swap's lane-0 runs,
    which must agree); a lane-1 request's draws followed the partner's timing.
    min_p: the run's must match."""
    if not path:
        return {}
    d = json.load(open(path))
    if bool(d["args"].get("greedy")) != greedy:
        raise SystemExit(f"{path}: greedy {d['args'].get('greedy')}, wanted {greedy}")
    if min_p is not None and abs(float(d["args"].get("min_p", 0.005)) - min_p) > 1e-12:
        raise SystemExit(f"{path}: min_p {d['args'].get('min_p')}, wanted {min_p}")
    if d.get("b1"):
        return {i["id"]: {"b1": i["gen"]} for i in d["b1"]["items"] if i["arm"] == arm and i["rep"] == 0}
    b2 = d["b2"][arm]
    if greedy:
        return {k: {f"lane{v['lane']}": v["gen"]} for k, v in b2["seqs"].items()}
    runs = {}  # prompt id -> [(where, gen)]
    for k, v in b2["seqs"].items():
        if lane_free or v["lane"] == 0:
            runs.setdefault(k, []).append((f"queue lane {v['lane']}", v["gen"]))
    for k, lanes in (b2.get("by_lane") or {}).items():
        for lane, gen in sorted(lanes.items()):
            if lane_free or lane == "0":
                runs.setdefault(k, []).append((f"swap lane {lane}", gen))
    out = {}
    for k, rr in runs.items():
        (w0, g0), rest = rr[0], rr[1:]
        for w, g in rest:
            if list(g) != list(g0):
                raise SystemExit(f"{path}: {k}: the {w0} and {w} runs differ (schedule-dependent draws)")
        out[k] = {"b2" if lane_free else "lane0": g0}
    return out


LANE_LINE = re.compile(r"nc95 prefill: lane (\d+) slot \d+, .*?, seed (\S+), ")


def log_lines(path):
    if not path:
        return []
    with open(path, errors="replace") as f:
        return f.readlines()


def hand_back_errors(path, since=0, settle_s=1.0):
    """the backend's contained prefix-cache errors in the server log after line `since`: caught hand-back failures
    (tools/nc95_vllm.py release: each drops the lane's prefix points) and cached prefills retried cold (N35:
    NC95DeviceBackend._retry_cold); the server survives both, the gates FAIL on any. Waits settle_s first (a request's
    release is logged just after its last token is streamed)"""
    if not path:
        return 0
    import time

    time.sleep(settle_s)
    return sum(1 for ln in log_lines(path)[since:]
               if "nc95 prefix cache: lane" in ln and ("hand-back failed" in ln or "prefill retried cold" in ln))


def server_lanes(path, since):
    """{seed: lane} from the server log's "nc95 prefill: lane L ... seed S" lines after line `since` (latest wins)"""
    out = {}
    for ln in log_lines(path)[since:]:
        m = LANE_LINE.search(ln)
        if m and m.group(2) != "None":
            out[int(m.group(2))] = int(m.group(1))
    return out


def match_ref(ids, cands, n):
    """(matched, label): the response's ids vs each reference's first n tokens (EOS stripped)"""
    got = strip_eos(ids)
    for label, gen in cands.items():
        if got == strip_eos(gen[:n]):
            return True, label
    return False, None


def run_parallel(fns):
    res = [None] * len(fns)

    def go(i, f):
        res[i] = f()

    th = [threading.Thread(target=go, args=(i, f)) for i, f in enumerate(fns)]
    t0 = time.perf_counter()
    for t in th:
        t.start()
    for t in th:
        t.join()
    return res, time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8251")
    ap.add_argument("--model", default="nc95")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ids", nargs="*", default=["capital", "math", "code", "long"])
    ap.add_argument("--ttft-ids", nargs="*", default=["ctx1k", "ctx8k", "ctx32k"])
    ap.add_argument("--max-new", type=int, default=0, help="0 = the prompt's max_new")
    ap.add_argument("--seed", type=int, default=20261219)
    ap.add_argument("--lane1-schedule-dependent", action="store_true",
                    help="fallback only (nc95 before N45 / N45b, or NC95_SHARED_LAWS=0): sampled references are the "
                         "lane-0 runs, and a pair's lane-1 member (its lane from --server-log) is not compared. "
                         "Default (strict): every run of a prompt in the reference files agrees, and every request, "
                         "either lane, alone or paired, MTP on, equals it")
    ap.add_argument("--ref-greedy", help="n23_bench --greedy JSON (same max_ctx / seg / prompts)")
    ap.add_argument("--ref-sampled", help="n23_bench sampled JSON (min_p 0.005)")
    ap.add_argument("--ref-min-p0", help="n35_refs sampled JSON at min_p 0")
    ap.add_argument("--server-log", help="the server's log (defaults check)")
    ap.add_argument("--arm", default="d2")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--health-timeout", type=int, default=3600)
    ap.add_argument("--chat-parsers", choices=["on", "off"], default="on",
                    help="the launch's parser flags (NC95_VLLM_PARSERS=0: off): off expects the thinking in content")
    ap.add_argument("--checks", nargs="*", default=["defaults", "greedy", "sampled", "minp", "chat", "ttft", "pairs"])
    a = ap.parse_args()
    P = {p["id"]: p for p in json.load(open(a.prompts))}
    out = {"args": vars(a), "health_s": wait_health(a.url, a.health_timeout), "checks": {}}
    print("healthy after", round(out["health_s"], 1), "s", flush=True)
    free = not a.lane1_schedule_dependent
    rg = ref_gens(a.ref_greedy, a.arm, True)
    rs = ref_gens(a.ref_sampled, a.arm, False, DEFAULTS["min_p"], lane_free=free)
    r0 = ref_gens(a.ref_min_p0, a.arm, False, 0.0, lane_free=free)
    n_of = {i: a.max_new or P[i]["max_new"] for i in P}
    ok_all = True
    since0 = len(log_lines(a.server_log))  # this client's window of the server log (hand-back failures)

    def save():
        out["ok"] = ok_all
        json.dump(out, open(a.out, "w"), indent=1)

    if "greedy" in a.checks:
        res = {}
        for i in a.ids:
            r = completion(a.url, a.model, P[i], n_of[i], 0.0)
            if "error" not in r and i in rg:
                r["ref_match"], r["ref_label"] = match_ref(r["ids"], rg[i], n_of[i])
                if not r["ref_match"]:
                    a_, b_ = strip_eos(r["ids"]), strip_eos(next(iter(rg[i].values()))[: n_of[i]])
                    r["first_diff"] = next((j for j, (x, y) in enumerate(zip(a_, b_)) if x != y), min(len(a_), len(b_)))
            res[i] = r
            ok_all &= "error" not in r and r.get("ref_match", True)
            print("greedy", i, {k: v for k, v in r.items() if k != "ids"}, flush=True)
        out["checks"]["greedy"] = res
        save()
    if "sampled" in a.checks:
        res = {}
        for i in a.ids:
            r = completion(a.url, a.model, P[i], n_of[i], 1.0, seed=seed_for(a.seed, i, 0), stream=True)
            if "error" not in r and i in rs:
                r["ref_match"], r["ref_label"] = match_ref(r["ids"], rs[i], n_of[i])
            res[i] = r
            ok_all &= "error" not in r and r.get("ref_match", True)
            print("sampled", i, {k: v for k, v in r.items() if k != "ids"}, flush=True)
        tok = sum(r.get("tokens", 0) - 1 for r in res.values() if "decode_tok_s" in r)
        sec = sum(r["last_s"] - r["ttft_s"] for r in res.values() if "decode_tok_s" in r)
        out["checks"]["sampled"] = {"items": res, "decode_tok_s": tok / sec if sec else None}
        print("sampled decode tok/s", out["checks"]["sampled"]["decode_tok_s"], flush=True)
        save()
    if "defaults" in a.checks:
        line = None
        if a.server_log:
            with open(a.server_log, errors="replace") as f:
                hits = [ln for ln in f if "sampling parameters have been overridden" in ln]
            line = hits[-1].strip() if hits else None
        got = None
        if line:
            m = re.search(r"`(\{[^`]*\})`", line)
            got = ast.literal_eval(m.group(1)) if m else None
        ok = got == DEFAULTS
        out["checks"]["defaults"] = {"ok": ok, "line": line, "values": got, "want": DEFAULTS}
        ok_all &= ok
        print("defaults", out["checks"]["defaults"], flush=True)
        save()
    if "minp" in a.checks:
        res, differs = {}, []
        for i in a.ids:
            sd = seed_for(a.seed, i, 0)
            dflt = completion(a.url, a.model, P[i], n_of[i], None, seed=sd)  # no sampling fields: the defaults
            expl = completion(a.url, a.model, P[i], n_of[i], 1.0, seed=sd, fields={"min_p": 0.005})
            zero = completion(a.url, a.model, P[i], n_of[i], 1.0, seed=sd, fields={"min_p": 0.0})
            r = {"default": {k: v for k, v in dflt.items() if k != "ids"},
                 "explicit_0.005": {k: v for k, v in expl.items() if k != "ids"},
                 "min_p_0": {k: v for k, v in zero.items() if k != "ids"}}
            ok = not any("error" in x for x in (dflt, expl, zero))
            if ok:
                no = (None, None)
                r["default_matches_ref"], r["default_ref_label"] = (match_ref(dflt["ids"], rs[i], n_of[i])
                                                                    if i in rs else no)
                r["explicit_matches_default"] = strip_eos(expl["ids"]) == strip_eos(dflt["ids"])
                r["min_p_0_matches_ref"], r["min_p_0_ref_label"] = (match_ref(zero["ids"], r0[i], n_of[i])
                                                                    if i in r0 else no)
                r["min_p_0_differs"] = strip_eos(zero["ids"]) != strip_eos(dflt["ids"])
                differs.append(r["min_p_0_differs"])
                ok = (r["default_matches_ref"] is not False and r["explicit_matches_default"]
                      and r["min_p_0_matches_ref"] is not False)
            r["ok"] = ok
            res[i] = r
            ok_all &= ok
            print("minp", i, r, flush=True)
        out["checks"]["minp"] = {"items": res, "min_p_0_differs_somewhere": any(differs),
                                 "verdict": "honoured" if any(differs) else "inconclusive (no prompt diverged)"}
        print("minp", out["checks"]["minp"]["verdict"], flush=True)
        save()
    if "chat" in a.checks:
        res = {}
        for effort in ("low", "high"):
            body = {"model": a.model, "messages": [{"role": "user", "content": "Explain in a few sentences why the sky "
                                                    "is blue, then give the answer to 17 * 23."}],
                    "max_tokens": 512, "temperature": 1.0, "top_p": 1.0, "reasoning_effort": effort, "stream": True,
                    "return_token_ids": True}
            r = post(a.url + "/v1/chat/completions", body, stream=True)
            if "error" in r:
                if r["error"] == 400 and "structured_outputs" in r.get("body", ""):
                    r["known_open"] = KNOWN_OPEN_CHAT
                res[effort] = r
                ok_all = False
                print("chat", effort, r, flush=True)
                continue
            s = stream_stats(r["events"], "chat")
            text = "".join((c["choices"][0].get("delta", {}).get("content") or "")
                           for _, c in r["events"] if c.get("choices"))
            reason = "".join((c["choices"][0].get("delta", {}).get("reasoning_content")
                              or c["choices"][0].get("delta", {}).get("reasoning") or "")
                             for _, c in r["events"] if c.get("choices"))
            s.update({"content": text[:600], "reasoning_chars": len(reason), "content_chars": len(text)})
            s.pop("ids", None)
            s["parsers"] = a.chat_parsers
            res[effort] = s
            ok_all &= s.get("tokens", 0) > 0
            if a.chat_parsers == "off":  # no reasoning parser: everything is content
                ok_all &= len(text) > 0 and len(reason) == 0
            print("chat", effort, s, flush=True)
        body = {"model": a.model, "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 64,
                "temperature": 1.0, "reasoning_effort": "low"}  # nc95 template: low / high / max
        r = post(a.url + "/v1/chat/completions", body)
        res["nonstream"] = {"error": r["error"], "body": r["body"],
                            **({"known_open": KNOWN_OPEN_CHAT} if r["error"] == 400 and "structured_outputs" in
                               r.get("body", "") else {})} if "error" in r else {
            "content": r["choices"][0]["message"].get("content"), "usage": r.get("usage"), "wall_s": r["_wall"]}
        ok_all &= "error" not in r
        print("chat nonstream", res["nonstream"], flush=True)
        out["checks"]["chat"] = res
        save()
    if "ttft" in a.checks:
        res = {}
        for i in a.ttft_ids:
            runs = []
            for _ in range(2):
                r = completion(a.url, a.model, P[i], 2, 1.0, seed=1, stream=True)
                runs.append({k: v for k, v in r.items() if k != "ids"})
                ok_all &= "error" not in r
            res[i] = {"prompt_len": len(P[i]["tokens"]), "runs": runs}
            print("ttft", i, res[i], flush=True)
        out["checks"]["ttft"] = res
        save()
    if "pairs" in a.checks and a.concurrency > 1:
        res = {}
        ids = a.ids
        pairs = [ids[j : j + 2] for j in range(0, len(ids), 2)]
        for kind, temp in (("greedy", 0.0), ("sampled", 1.0), ("mixed_min_p", None)):
            agg_tok = agg_s = 0.0
            items = {}
            for pr in pairs:
                if kind == "mixed_min_p":  # first: the defaults (no sampling fields); second: min_p 0
                    fns = [lambda i=i, j=j: completion(a.url, a.model, P[i], n_of[i], None if j == 0 else 1.0,
                                                       seed=seed_for(a.seed, i, 0), stream=True,
                                                       fields=None if j == 0 else {"min_p": 0.0})
                           for j, i in enumerate(pr)]
                else:
                    fns = [lambda i=i: completion(a.url, a.model, P[i], n_of[i], temp,
                                                  seed=None if temp == 0 else seed_for(a.seed, i, 0), stream=True)
                           for i in pr]
                since = len(log_lines(a.server_log))
                rr, wall = run_parallel(fns)
                lanes = server_lanes(a.server_log, since)
                sampled = kind != "greedy"
                matched = []
                for j, (i, r) in enumerate(zip(pr, rr)):
                    if kind == "mixed_min_p":
                        ref = (rs if j == 0 else r0).get(i)
                    else:
                        ref = (rg if temp == 0 else rs).get(i)
                    lane = lanes.get(seed_for(a.seed, i, 0)) if sampled else None
                    r["lane"] = lane
                    if "error" not in r and sampled and lane == 1 and a.lane1_schedule_dependent:
                        r["ref_match"] = None  # draws follow the partner's timing (ref_gens): completion only
                        r["compared"] = "no: lane 1 (schedule-dependent draws)"
                    elif "error" not in r and ref is not None:
                        r["ref_match"], r["ref_label"] = match_ref(r["ids"], ref, n_of[i])
                        matched.append(r["ref_match"])
                        if lane is None and sampled and a.lane1_schedule_dependent:  # judged per pair below
                            r["compared"] = "lane unknown"
                    ok_all &= "error" not in r
                    if r.get("compared") != "lane unknown":
                        ok_all &= r.get("ref_match") is not False
                    items[i] = {k: v for k, v in r.items() if k != "ids"}
                if sampled and a.lane1_schedule_dependent and any(rr_.get("compared") == "lane unknown" for rr_ in rr):
                    ok_all &= any(matched)  # without lanes: the pair's lane-0 member must match
                agg_tok += sum(r.get("tokens", 0) for r in rr)
                agg_s += wall
                print("pair", kind, pr, [items[i] for i in pr], round(wall, 2), flush=True)
            res[kind] = {"items": items, "agg_tok_s_wall": agg_tok / agg_s if agg_s else None}
        out["checks"]["pairs"] = res
        save()
    hbe = hand_back_errors(a.server_log, since0)
    out["hand_back_errors"] = hbe if a.server_log else None
    if hbe:
        ok_all = False
        print(f"hand-back failures in the server log during this gate: {hbe} (FAIL)", flush=True)
    save()
    print("N35 serve gate", "PASS" if ok_all else "FAIL", flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
