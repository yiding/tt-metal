# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N53 client for a running nc95 server with MTP (stdlib only). Records every request's prompt and output token ids and
chunk arrival times; tools/n53_replay.py then replays the ids through vLLM's own grammar.

  split    thinking, answer and tool calls come back in their own fields, streamed and not, no marker text left over;
  law      structured requests of every kind (JSON schemas, json_object, regex, choice, tools), greedy and sampled, with
           and without thinking; parsed here where the format allows it, replayed offline;
  cost     (--rows 1 or 2) the same long chats with vLLM's automatic chat grammar (chat endpoint) and without a grammar
           (completions endpoint, the chat's own prompt ids and seed), alternating; plus a third arm, completions with
           the same grammar text sent explicitly, which separates the mask from the chat parsers' cost;
  json     decode speed of JSON answers, alone or (--rows 2) two at once and beside a plain request;
  mixed    (2 rows) a plain request alone, then beside a structured one: its ids must not change.

    python3 n53_serve_client.py --url http://127.0.0.1:8251 --model nc95 --out law.json --phases split law cost
"""

import argparse
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

FINDINGS = {"type": "object", "additionalProperties": False, "required": ["file", "findings", "overall_risk"],
            "properties": {"file": {"type": "string"}, "overall_risk": {"type": "integer"},
                           "findings": {"type": "array", "minItems": 1, "maxItems": 6, "items": {
                               "type": "object", "additionalProperties": False,
                               "required": ["title", "severity", "line", "explanation"],
                               "properties": {"title": {"type": "string"}, "line": {"type": "integer"},
                                              "severity": {"type": "string", "enum": ["low", "medium", "high"]},
                                              "explanation": {"type": "string"}}}}}}
METRICS = {"type": "object", "additionalProperties": False, "required": ["language", "scores", "verdict"],
           "properties": {"language": {"type": "string", "enum": ["python", "bash", "c++"]},
                          "verdict": {"type": "string", "enum": ["accept", "revise", "reject"]},
                          "scores": {"type": "object", "additionalProperties": False,
                                     "required": ["readability", "complexity"],
                                     "properties": {"readability": {"type": "integer"},
                                                    "complexity": {"type": "integer"}}}}}
TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather of a city.",
                                           "parameters": {"type": "object", "required": ["city", "unit"], "properties": {
                                               "city": {"type": "string"},
                                               "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}}}}]
REGEX = r"(BUG|OK)-[0-9]{3}: [a-z ]{5,60}\."
CHOICE = ["needs a lock", "safe as written", "cannot tell"]
CODE = (Path(__file__).resolve().parents[1] / "tt" / "grammar.py").read_text()[:9000]


def js(schema):
    return {"response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": schema}}}


# kind -> (question, request fields, schema for the answer or None)
KINDS = {
    "findings": ("Review this code. Report problems as a JSON object with file, findings (title, severity low/medium/high, "
                 "line, explanation) and overall_risk.", js(FINDINGS), FINDINGS),
    "metrics": ("Score this code as a JSON object with language, verdict (accept/revise/reject) and scores "
                "(readability, complexity from 0 to 10).", js(METRICS), METRICS),
    "jobj": ("Summarize this code as a small JSON object with keys purpose and risks.",
             {"response_format": {"type": "json_object"}}, {"type": "object"}),
    "regex": ("Give one verdict line for this code, like 'BUG-012: missing lock in close.'",
              {"structured_outputs": {"regex": REGEX}}, None),
    "choice": ("Is the state in this code protected? Answer one of: " + ", ".join(CHOICE) + ".",
               {"structured_outputs": {"choice": CHOICE}}, None),
    "toolreq": ("What is the weather in Paris? Use celsius.", {"tools": TOOLS, "tool_choice": "required"}, None),
    "toolauto": ("What is the weather in Oslo in celsius? Call the tool.", {"tools": TOOLS}, None),
}
AFTER_THINKING = ("regex", "choice")  # vLLM starts these grammars after [/THINK]; the others hold from the first token
ESSAYS = ["Write a long essay about the history of the printing press.",
          "Explain in detail how a compiler turns source code into machine code.",
          "Tell a long story about a lighthouse keeper and a storm.",
          "Describe step by step how to plan a vegetable garden for a whole year."]
MARKERS = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]")


def load():
    return open("/proc/loadavg").read().split()[:3]


def send(a, body, chat=True, name=""):
    """one streamed request: ids, prompt ids, arrival times, and (chat) the parsed fields"""
    body = {"model": a.model, "return_token_ids": True, "stream": True, **body}
    req = urllib.request.Request(a.url + ("/v1/chat/completions" if chat else "/v1/completions"),
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    rec = {"name": name, "chat": chat, "body": body, "load": load(), "prompt_ids": None, "ids": [], "at": [], "n": [],
           "content": "", "reasoning": "", "tool_calls": {}, "finish": None}
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            for raw in r:
                line = raw.decode().strip()
                if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                    continue
                c = json.loads(line[5:])
                if "error" in c:
                    raise RuntimeError(str(c["error"])[:400])
                if not c.get("choices"):
                    continue
                ch = c["choices"][0]
                rec["prompt_ids"] = rec["prompt_ids"] or c.get("prompt_token_ids") or ch.get("prompt_token_ids")
                if ch.get("token_ids"):
                    rec["ids"] += ch["token_ids"]
                    rec["at"].append(time.perf_counter() - t0)
                    rec["n"].append(len(ch["token_ids"]))
                rec["finish"] = ch.get("finish_reason") or rec["finish"]
                d = ch.get("delta") or {"content": ch.get("text")}
                rec["content"] += d.get("content") or ""
                rec["reasoning"] += d.get("reasoning_content") or d.get("reasoning") or ""
                for t in d.get("tool_calls") or []:
                    f = rec["tool_calls"].setdefault(str(t.get("index", 0)), {"name": "", "arguments": ""})
                    f["name"] += (t.get("function") or {}).get("name") or ""
                    f["arguments"] += (t.get("function") or {}).get("arguments") or ""
    except urllib.error.HTTPError as e:
        rec["error"] = f"{e.code} {e.read().decode(errors='replace')[:400]}"
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
    if len(rec["at"]) > 1:
        rec["ttft_s"], span = rec["at"][0], rec["at"][-1] - rec["at"][0]
        rec["ms_pass"], rec["tok_pass"] = 1e3 * span / (len(rec["at"]) - 1), sum(rec["n"][1:]) / (len(rec["n"]) - 1)
        rec["tok_s"] = sum(rec["n"][1:]) / span if span else None
    return rec


def together(fns):
    res = [None] * len(fns)
    th = [threading.Thread(target=lambda i=i, f=f: res.__setitem__(i, f())) for i, f in enumerate(fns)]
    [t.start() for t in th]
    [t.join() for t in th]
    return res


def shape_ok(x, s):
    """a small JSON-schema check for the schemas above (stdlib only; the grammar replay is the full one)"""
    t = s.get("type")
    if t == "object":
        p = s.get("properties", {})
        return (isinstance(x, dict) and all(k in x for k in s.get("required", [])) and all(
            shape_ok(v, p[k]) if k in p else s.get("additionalProperties", True) for k, v in x.items()))
    if t == "array":
        return isinstance(x, list) and all(shape_ok(v, s["items"]) for v in x)
    ok = isinstance(x, {"string": str, "integer": int}[t]) and not isinstance(x, bool)
    return ok and x in s.get("enum", [x])


def judge(rec, kind):
    """(verdict, reason) of a finished structured response"""
    if "error" in rec:
        return "BAD", rec["error"]
    if any(m in rec["content"] or m in rec["reasoning"] for m in MARKERS):
        return "BAD", "marker text in the response"
    if rec["finish"] == "length":
        return "cut", "max_tokens"
    text, schema = rec["content"].strip(), KINDS[kind][2]
    try:
        if schema:
            return ("ok", "") if shape_ok(json.loads(text), schema) else ("BAD", "schema: " + text[:200])
        if kind == "regex":
            return ("ok", "") if re.fullmatch(REGEX, text) else ("BAD", "regex: " + text[:200])
        if kind == "choice":
            return ("ok", "") if text in CHOICE else ("BAD", "choice: " + text[:200])
        calls = list(rec["tool_calls"].values())
        if not calls and kind == "toolauto":
            return "ok", "no call (allowed)"
        ok = calls and all(c["name"] == "get_weather" and shape_ok(json.loads(c["arguments"]), TOOLS[0]["function"][
            "parameters"]) for c in calls)
        return ("ok", "") if ok else ("BAD", f"calls {calls} text {text[:200]}")
    except json.JSONDecodeError as e:
        return "BAD", f"not JSON ({e}): {text[:200]}"


def ask(kind, effort, seed, max_tokens, greedy=False):
    q, f, _ = KINDS[kind]
    code = CODE[:1500] if kind in AFTER_THINKING else CODE  # (short: the thinking has to end)
    text = q if kind.startswith("tool") else f"{q}\n\n```python\n{code}\n```"
    b = {"messages": [{"role": "user", "content": text}], "max_tokens": max_tokens, "reasoning_effort": effort,
         "seed": seed, **f}
    return {**b, "temperature": 0.0} if greedy else b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="nc95")
    ap.add_argument("--prompts")  # (job_multi.sh passes these two; unused)
    ap.add_argument("--server-log")
    ap.add_argument("--out", required=True)
    ap.add_argument("--phases", nargs="+", required=True)
    ap.add_argument("--rows", type=int, default=1)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--law-tokens", type=int, default=700)
    ap.add_argument("--think-tokens", type=int, default=4000)  # max_tokens of the kinds constrained after the thinking
    a = ap.parse_args()
    out = {"args": vars(a), "load_start": load(), "requests": [], "notes": [], "ok": True}

    def keep(phase, rec, verdict=("ok", ""), **kw):
        rec.update(phase=phase, verdict=verdict[0], why=verdict[1], **kw)
        out["ok"] &= verdict[0] != "BAD"
        out["requests"].append(rec)
        print(phase, rec["name"], *verdict, rec["finish"], len(rec["ids"]), "tok",
              {k: round(rec[k], 3) for k in ("ttft_s", "ms_pass", "tok_pass", "tok_s") if rec.get(k)}, flush=True)
        json.dump(out, open(a.out, "w"))

    def limit(kind):
        return a.think_tokens if kind in AFTER_THINKING else a.law_tokens

    def plain(rec):
        return ("BAD", rec["error"]) if "error" in rec else ("ok", "")

    if "split" in a.phases:
        for eff in ("low", "high"):
            b = {"messages": [{"role": "user", "content": "Why is the sky blue? Two sentences. Then give 17 * 23."}],
                 "max_tokens": 1024, "reasoning_effort": eff, "seed": 5}
            r = send(a, b, name=f"think-{eff}")
            v = plain(r)
            if v[0] == "ok" and r["finish"] == "stop" and (not r["content"] or any(m in r["content"] + r["reasoning"]
                                                                                   for m in MARKERS)):
                v = ("BAD", f"content {r['content'][:100]!r} reasoning {r['reasoning'][:100]!r}")
            keep("split", r, v)
            q = urllib.request.Request(a.url + "/v1/chat/completions", headers={"Content-Type": "application/json"},
                                       data=json.dumps({"model": a.model, **b}).encode())
            m = json.load(urllib.request.urlopen(q, timeout=900))["choices"][0]
            fin, m = m["finish_reason"], m["message"]
            txt, why = m.get("content") or "", m.get("reasoning_content") or m.get("reasoning") or ""
            ok = not any(x in txt + why for x in MARKERS) and (fin != "stop" or bool(txt.strip()))
            # (the same text as streamed only when the prefill was bitwise the same: noted, not required)
            out["notes"].append({"nonstream": eff, "ok": ok, "content": txt, "reasoning": why, "finish": fin,
                                 "same_as_stream": (txt.strip(), why.strip()) == (r["content"].strip(),
                                                                                  r["reasoning"].strip())})
            print("split non-stream", eff, "ok" if ok else "BAD", out["notes"][-1]["same_as_stream"], flush=True)
            out["ok"] &= ok
        if not any(r["reasoning"] for r in out["requests"]):
            out["ok"] = False
            print("BAD split: no request returned reasoning", flush=True)
    if "law" in a.phases:
        jobs = [(k, e, g) for g in (False, True) for k in KINDS for e in ("low", "high") if not (g and e == "high")]
        jobs = [(k, e, g, 100 + i) for i, (k, e, g) in enumerate(jobs)]
        for i in range(0, len(jobs), a.rows):
            grp = jobs[i:i + a.rows]
            for (k, e, g, s), r in zip(grp, together([lambda j=j: send(a, ask(j[0], j[1], j[3], limit(j[0]), j[2]),
                                                                      name=f"{j[0]}-{j[1]}{'-greedy' if j[2] else ''}")
                                                      for j in grp])):
                keep("law", r, judge(r, k), kind=k)
    if "cost" in a.phases:
        for i in range(0, len(ESSAYS), a.rows):
            grp = [(j, {"messages": [{"role": "user", "content": ESSAYS[j]}], "max_tokens": a.max_new, "seed": 40 + j,
                        "reasoning_effort": "low"}) for j in range(i, i + a.rows)]
            first = together([lambda b=b, j=j: send(a, b, name=f"auto-{j}") for j, b in grp])
            [keep("cost", r, plain(r), arm="auto") for r in first]
            if any("error" in r for r in first):
                break
            base = [{"prompt": r["prompt_ids"], "max_tokens": a.max_new, "seed": b["seed"]} for (j, b), r in zip(grp, first)]
            gram = {"structured_outputs": {"grammar": AUTO}}
            for arm, extra in (("none", {}), ("mask", gram), ("none", {}), ("auto", None)):
                rs = together([lambda b=(b if extra is None else {**c, **extra}), j=j: send(
                    a, b, chat=extra is None, name=f"{arm}-{j}") for (j, b), c in zip(grp, base)])
                [keep("cost", r, plain(r), arm=arm) for r in rs]
    if "json" in a.phases:
        for s in (70, 71):
            one = [lambda s=s + 10 * l: send(a, ask("findings", "low", s, a.max_new), name=f"findings-{s}")
                   for l in range(a.rows)]
            [keep("json", r, judge(r, "findings"), kind="findings") for r in together(one)]
    if "mixed" in a.phases:
        for j, k in enumerate(("findings", "toolreq", "metrics", "choice")):
            b = {"prompt": ESSAYS[j], "max_tokens": a.max_new, "seed": 60 + j, "ignore_eos": True,
                 **({"temperature": 0.0} if j == 2 else {})}
            alone = send(a, b, chat=False, name=f"alone-{j}")
            keep("mixed", alone, plain(alone), arm="alone")
            # (the structured one a little later: requests prefilled in one call with a structured one get their first
            # token from vLLM's host sampler, a different draw)
            pl, st = together([lambda: send(a, b, chat=False, name=f"beside-{j}"),
                               lambda: time.sleep(1.0) or send(a, ask(k, "low", 80 + j, a.think_tokens if k in AFTER_THINKING
                                                                      else a.max_new), name=f"{k}-beside")])
            v = plain(pl)
            keep("mixed", pl, v if v[0] == "BAD" or pl["ids"] == alone["ids"] else ("BAD", "ids differ from the run alone"),
                 arm="beside")
            keep("mixed", st, judge(st, k), kind=k)
    if "cost" in a.phases:
        arms = {}
        for r in out["requests"]:
            if r["phase"] == "cost" and r.get("ms_pass"):
                arms.setdefault(r["arm"], []).append(r)
        gaps = {k: sorted(1e3 * (y - x) for r in v for x, y in zip(r["at"], r["at"][1:])) for k, v in arms.items()}
        out["cost"] = {k: {"ms_pass_p50": gaps[k][len(gaps[k]) // 2], "ms_pass": 1e3 * sum(r["at"][-1] - r["at"][0] for r in v) / sum(len(r["at"]) - 1 for r in v),
                           "tok_pass": sum(sum(r["n"][1:]) for r in v) / sum(len(r["n"]) - 1 for r in v),
                           "requests": len(v)} for k, v in arms.items()}
        print("cost rows", a.rows, json.dumps(out["cost"]), flush=True)
    out["load_end"] = load()
    json.dump(out, open(a.out, "w"))
    print("ok", out["ok"], flush=True)
    raise SystemExit(0 if out["ok"] else 1)


# vLLM's automatic grammar of a chat with no tools and nothing requested (n53_replay.py --check-auto compares it)
AUTO = 'start: body\nbody: think? content\nfcalls: content? \n\ncontent: (/(.|\\n)+/)+\n\nthink: <[34]> content <[35]>\n\nSAFE_WS: /[ \\t\\r\\n]{1,8}/'

if __name__ == "__main__":
    main()
