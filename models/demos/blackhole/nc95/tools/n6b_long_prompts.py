# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N6b: fixed long-context prompt set (8k-32k, mixed content) for MTP acceptance at long context (CPU only; run once).

- docqa_*: tt-metal tech_reports / docs markdown + a question asking for a long, detailed answer;
- code_*: tt-metal C++ / Python / kernel sources + a code-writing / review request;
- chat_*: a multi-turn chat (user asks about a file, the assistant turn is that file's text), then a final request.
Every prompt asks for a long answer so the depth-3 MTP run gets >= 300 steps; max_new 1024.

    /data/venvs/nc95-cpu/bin/python -I models/demos/blackhole/nc95/tools/n6b_long_prompts.py --out prompts.json
"""

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

from models.demos.blackhole.nc95.tools.common import tokenizer  # noqa: E402

TM = "/data/tt-metal"


def files(pats):
    return sorted(f for p in pats for f in glob.glob(os.path.join(TM, p), recursive=True))


SETS = [
    ("docqa_8k", 8192, ["tech_reports/TT-Fabric/**/*.md"], "doc",
     "Write a detailed technical explanation (at least 1200 words, with headings) of how routing, flow control and "
     "packet headers work in the system described above, citing the relevant sections."),
    ("docqa_16k", 16384, ["tech_reports/CNNs/**/*.md", "tech_reports/ViT-TTNN/**/*.md", "tech_reports/YoloV4-TTNN/**/*.md"], "doc",
     "Write a long tutorial (at least 1200 words) for a new engineer that explains every model bring-up and "
     "optimisation technique in the documents above, with a worked example for each."),
    ("docqa_32k", 32768, ["tech_reports/LLMs/**/*.md", "tech_reports/AdvancedPerformanceOptimizationsForModels/**/*.md"], "doc",
     "Based only on the documents above, write a step-by-step guide (at least 1500 words) for bringing up and optimising a "
     "new decoder-only LLM on this hardware, covering every stage in order."),
    ("code_8k", 8192, ["ttnn/cpp/ttnn/operations/transformer/sdpa/device/sdpa_program_factory.cpp",
                       "ttnn/cpp/ttnn/operations/transformer/sdpa/device/kernels/**/*.cpp"], "code",
     "Explain in detail what the code above does, function by function, and then rewrite the most complex function "
     "with clearer structure and comments. Be thorough."),
    ("code_16k", 16384, ["ttnn/ttnn/*.py"], "code",
     "Write a complete pytest test module for the code above that covers every public class and function, with "
     "fixtures and parametrisation. Output only the code."),
    ("code_24k", 24576, ["tt_metal/hw/inc/api/dataflow/*.h", "tt_metal/hw/inc/api/compute/*.h"], "code",
     "Review the code above as a senior engineer: list every potential bug, unclear API or performance problem you "
     "find, quoting the code and proposing a fix for each. Be exhaustive."),
    ("chat_12k", 12288, ["tech_reports/ttnn/**/*.md", "tech_reports/op_kernel_dev/**/*.md", "tech_reports/prog_examples/**/*.md"], "chat",
     "Thanks. Now combine everything we discussed into one long, well organised reference document (at least 1200 "
     "words) with a section per topic and code examples."),
    ("chat_28k", 28672, ["tech_reports/CCLs/**/*.md", "tech_reports/EthernetMultichip/**/*.md", "tech_reports/TT-Distributed/**/*.md",
                         "tech_reports/Programming_Mesh_of_Devices/**/*.md", "tech_reports/SubDevices/**/*.md"], "chat",
     "Great. Please now write a long FAQ (at least 30 questions with detailed answers) covering everything we talked "
     "about in this conversation."),
]


def main():
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-new", type=int, default=1024)
    a = ap.parse_args()
    T = tokenizer()
    tok = T.instruct_tokenizer.tokenizer
    enc = lambda msgs: T.encode_chat_completion(ChatCompletionRequest(messages=msgs)).tokens  # noqa: E731
    out = []
    for name, n, pats, kind, ask in SETS:
        fs = files(pats)
        assert fs, name
        if kind in ("doc", "code"):
            fence = "```\n" if kind == "code" else ""
            parts = [f"### {os.path.relpath(f, TM)}\n{fence}{open(f, errors='replace').read()}\n{fence}" for f in fs]
            body = "\n".join(parts)
            ids = tok.encode(body, bos=False, eos=False)
            lo, hi = 0, len(ids)
            fixed = len(enc([{"role": "user", "content": "x\n\n" + ask}]))
            assert len(ids) + fixed > n, (name, len(ids))
            t = enc([{"role": "user", "content": tok.decode(ids[: n - fixed - 8]) + "\n\n" + ask}])
        else:  # chat: user asks about a file, assistant turn = its text; then the final ask
            msgs, used = [], 0
            fixed = len(enc([{"role": "user", "content": ask}]))
            for f in fs:
                txt = open(f, errors="replace").read()
                q = {"role": "user", "content": f"Can you explain {os.path.basename(f)} to me?"}
                r = {"role": "assistant", "content": txt}
                if len(enc(msgs + [q, r, {"role": "user", "content": ask}])) > n:
                    room = n - len(enc(msgs + [q, {"role": "assistant", "content": "x"}, {"role": "user", "content": ask}])) - 8
                    if room > 256:
                        r["content"] = tok.decode(tok.encode(txt, bos=False, eos=False)[:room])
                        msgs += [q, r]
                    break
                msgs += [q, r]
            t = enc(msgs + [{"role": "user", "content": ask}])
            assert len(t) > n - 1024, (name, len(t))
        out.append({"id": name, "tokens": t, "max_new": a.max_new, "kind": kind, "source": [os.path.relpath(f, TM) for f in fs]})
        print(name, len(t), len(fs), "files", flush=True)
    json.dump(out, open(a.out, "w"))


if __name__ == "__main__":
    main()
