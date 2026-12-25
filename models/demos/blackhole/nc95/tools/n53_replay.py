# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N53 offline law check of tools/n53_serve_client.py's output (vLLM venv, no device): every token of every structured
response is replayed through a fresh matcher of the grammar vLLM built for that request; a token outside the allowed set
of its row fails. The grammar comes from vLLM's own request code (parser, to_sampling_params), so it is the served one;
it starts at the first token when the parser made it, after [/THINK] otherwise.

    PYTHONPATH=$PWD:$PWD/models/demos/blackhole/nc95/tools/vllm_compat python .../n53_replay.py VIEW law.json ...
"""

import json
import sys
from collections import Counter
from types import SimpleNamespace


def main():
    import nc95_mistral_compat

    nc95_mistral_compat.install()
    import torch
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.parser.parser_manager import ParserManager
    from vllm.tokenizers import get_tokenizer
    from vllm.v1.structured_output.backend_guidance import GuidanceBackend
    from vllm.v1.structured_output.request import get_structured_output_key

    from models.demos.blackhole.nc95.tools.n53_serve_client import AUTO

    tok = get_tokenizer(sys.argv[1], tokenizer_mode="mistral")
    parser = ParserManager.get_parser(tool_parser_name="mistral", reasoning_parser_name="mistral",
                                      enable_auto_tools=True, model_name="nc95")
    cfg = SimpleNamespace(structured_outputs_config=SimpleNamespace(disable_any_whitespace=False,
                                                                    disable_additional_properties=False))
    backend = GuidanceBackend(cfg, tokenizer=tok, vocab_size=262144)
    end_think = tok.mistral.instruct_tokenizer.tokenizer.get_special_token("[/THINK]")
    eos, total, bad = backend.ll_tokenizer.eos_token, Counter(), []

    def spec(body):
        """(StructuredOutputsParams, constrained from the first token) of a request body"""
        r = ChatCompletionRequest(**{k: v for k, v in body.items() if k != "return_token_ids"})
        r = parser(tok, r.tools, model_config=None, chat_template_kwargs={}).adjust_request(request=r)
        return r.to_sampling_params(4096, {}).structured_outputs, bool(r._grammar_from_parser)

    for path in sys.argv[2:]:
        for rec in json.load(open(path))["requests"]:
            if "error" in rec:
                continue
            if rec["chat"]:
                so, now = spec(rec["body"])
                if rec["phase"] == "cost" and so.grammar != AUTO:
                    bad.append((path, rec["name"], "the client's AUTO grammar is not vLLM's"))
            elif "structured_outputs" in rec["body"]:
                so, now = SimpleNamespace(grammar=rec["body"]["structured_outputs"]["grammar"]), True
            else:
                total["plain responses"] += 1
                continue
            key = (get_structured_output_key(so) if rec["chat"] else None)
            if key is None:
                from vllm.sampling_params import StructuredOutputsParams

                key = get_structured_output_key(StructuredOutputsParams(grammar=so.grammar))
            m = backend.compile_grammar(*key)
            ids = rec["ids"]
            start = 0 if now else (ids.index(end_think) + 1 if end_think in ids else len(ids))
            total["responses"] += 1
            total["free tokens (thinking before a regex / choice)"] += start
            mask = backend.allocate_token_bitmask(1)
            for i, t in enumerate(ids[start:]):
                if m.is_terminated():
                    total["tokens after the end"] += 1
                    bad.append((path, rec["name"], start + i, t, "token after the grammar ended"))
                    break
                m.fill_bitmask(mask, 0)
                words = mask[0].numpy().view("uint32")
                total["tokens"] += 1
                if not (int(words[t >> 5]) >> (t & 31)) & 1:
                    bad.append((path, rec["name"], start + i, t, "outside the allowed set"))
                    break
                total["constrained rows"] += bool((mask != -1).any())
                total["narrow rows (under half the vocabulary)"] += int(
                    torch.tensor([bin(w).count("1") for w in words[:: 64].tolist()]).sum()) < 64 * 32
                if not m.accept_tokens("r", [t]):
                    bad.append((path, rec["name"], start + i, t, "rejected"))
                    break
            else:
                if rec["finish"] in ("stop", "tool_calls") and start < len(ids) and ids[-1] != eos and not m.is_terminated():
                    total["stopped without EOS in the ids"] += 1
    print(json.dumps(dict(total)))
    for b in bad[:20]:
        print("BAD", *b)
    print("ok", not bad)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
