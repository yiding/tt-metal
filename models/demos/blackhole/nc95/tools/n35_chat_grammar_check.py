# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35 (host, vLLM venv): does a chat request get vLLM's mistral tool grammar (structured_outputs) attached?

The 2026-12-22 O1/O2 runs refused every chat request on MTP launches with "Speculative decoding on tt cannot serve
this request's ['structured_outputs']". vLLM 0.31's mistral tool parser (vllm/parser/mistral.py adjust_request)
attaches a lark grammar to every chat request when auto tool choice is on and the tokenizer reports grammar support,
which it does with the launcher's compat shim. This tool runs the renderer's own decision
(vllm/renderers/online_renderer.py: ParserManager.get_parser, should_adjust_request, parser(...).adjust_request) with
the real parser classes and the model's real mistral tokenizer, once per launch configuration:
  tools  : --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice (the launcher default)
  notools: --reasoning-parser mistral only
  noreasoning: the tool flags only
  noparsers: neither (NC95_VLLM_PARSERS=0)
and prints, per configuration and request kind, whether structured_outputs was set. Exit 0 iff every request kind
gets none under --expect-clean (default noparsers) AND the plain chat request gets one under tools (the failure
reproduced). Result 2026-12-22 (vLLM 0.31.0, shim on): only noparsers is clean; the mistral reasoning parser alone
also attaches the grammar (it is the same MistralParser engine), so dropping the tool flags is not enough.

Run with the server's environment (the shim first on PYTHONPATH, as nc95_vllm_serve.sh puts it):
  PYTHONPATH=$TOOLS/vllm_compat:$PWD /data/venvs/vllm-q38fn/bin/python -m \
      models.demos.blackhole.nc95.tools.n35_chat_grammar_check --tokenizer <the launcher's view dir>
"""

from __future__ import annotations

import argparse
import json
import sys

CONFIGS = {
    "tools": dict(tool_parser_name="mistral", reasoning_parser_name="mistral", enable_auto_tools=True),
    "notools": dict(tool_parser_name=None, reasoning_parser_name="mistral", enable_auto_tools=False),
    "noreasoning": dict(tool_parser_name="mistral", reasoning_parser_name=None, enable_auto_tools=True),
    "noparsers": dict(tool_parser_name=None, reasoning_parser_name=None, enable_auto_tools=False),
}
MSG = [{"role": "user", "content": "What is the capital of France?"}]
REQUESTS = {
    "plain": dict(messages=MSG),
    "plain_effort_low": dict(messages=MSG, reasoning_effort="low"),
    "tool_choice_none": dict(messages=MSG, tool_choice="none"),
}


def renderer_adjust(parser_cls, tokenizer, request):
    """vllm/renderers/online_renderer.py (0.31.0), the block after the engine input: the same decision, same call"""
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.renderers import online_renderer as R  # its own is_mistral_tool_parser / is_mistral_tokenizer

    if parser_cls is None:
        return request, False
    tool_parser = parser_cls.tool_parser_cls
    tool_choice = getattr(request, "tool_choice", "none")
    eligible = (tool_parser is not None and R.is_mistral_tool_parser(tool_parser) and R.is_mistral_tokenizer(tokenizer)
                and tokenizer.supports_grammar)
    adjust = parser_cls.reasoning_parser_cls is not None or tool_choice != "none" or eligible
    if adjust:
        assert isinstance(request, ChatCompletionRequest)
        request = parser_cls(tokenizer, request.tools, model_config=None, chat_template_kwargs={}).adjust_request(
            request=request)
    return request, adjust


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tokenizer", required=True, help="the launcher's view dir (tokenizer_mode mistral)")
    ap.add_argument("--expect-clean", default="noparsers", choices=sorted(CONFIGS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    import vllm
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.parser.parser_manager import ParserManager
    from vllm.tokenizers import get_tokenizer

    tok = get_tokenizer(a.tokenizer, tokenizer_mode="mistral")
    res = {"vllm": vllm.__version__, "supports_grammar": bool(getattr(tok, "supports_grammar", False)), "rows": []}
    for cname, cfg in CONFIGS.items():
        pcls = ParserManager.get_parser(model_name="nc95", **cfg)
        for rname, kw in REQUESTS.items():
            req = ChatCompletionRequest(model="nc95", **kw)
            try:
                out, adjusted = renderer_adjust(pcls, tok, req)
                so = out.structured_outputs
                row = dict(config=cname, request=rname, adjusted=adjusted, structured_outputs=so is not None,
                           kinds=sorted(k for k, v in (so.__dict__ if so is not None else {}).items()
                                        if v is not None and k in ("grammar", "json", "regex", "choice",
                                                                   "json_object", "structural_tag")))
            except Exception as e:  # noqa: BLE001
                row = dict(config=cname, request=rname, error=f"{type(e).__name__}: {e}")
            res["rows"].append(row)
            print(json.dumps(row))
    rows = res["rows"]
    clean = {c: all(r.get("structured_outputs") is False for r in rows if r["config"] == c) for c in CONFIGS}
    repro = any(r["config"] == "tools" and r["request"] == "plain" and r.get("structured_outputs") for r in rows)
    res["clean"], res["pass"] = clean, clean[a.expect_clean] and repro
    print(f"supports_grammar {res['supports_grammar']}; no structured_outputs on every request: {clean}; "
          f"tools: plain chat gets a grammar {repro} -> {'PASS' if res['pass'] else 'FAIL'} ({a.expect_clean} clean)")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
