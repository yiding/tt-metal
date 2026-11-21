# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4 W1 (measurement only): long chat prompts with a needle, for decode ms/token vs position and prefill time.

Filler: the Vim reference manual (``/usr/share/vim/vim91/doc``: user manual first, then the reference files), so
the text is coherent English prose. Each prompt is one user turn: ``<document>`` with a needle sentence at a set
depth, then a question that asks for a JSON answer (the vault code from the needle and a list of topics), rendered
with the pinned chat template, thinking off. No device.

usage: python make_long_prompts.py OUT.json [LENGTH ...]   (LENGTH: total prompt tokens, e.g. 1024 32768 ...)
"""
import json
import sys
from pathlib import Path

from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_protocol as protocol

CHECKPOINT = Path("/data/models/Qwen3.8-Flash-Next")
DOC_DIR = Path("/usr/share/vim/vim91/doc")
CODES = ["7319-KESTREL", "4482-MARMOT", "9051-HERON", "2864-LYNX", "6137-OSPREY", "5520-BADGER", "8806-PLOVER"]
QUESTION = (
    "\n\n---\nAbove is a long excerpt from a software manual. Somewhere in it there is a sentence giving the access "
    "code for the blue vault. Reply with only a JSON object with two keys: \"vault_code\" (the access code for the "
    "blue vault, exactly as written) and \"topics\" (a list of 12 objects, each with \"title\" and a one-sentence "
    "\"summary\", describing 12 different topics covered in the excerpt)."
)


def corpus() -> str:
    files = sorted(DOC_DIR.glob("usr_*.txt")) + sorted(p for p in DOC_DIR.glob("*.txt") if not p.name.startswith("usr_"))
    return "\n\n".join(p.read_text(errors="replace") for p in files)


def main() -> None:
    out = Path(sys.argv[1])
    lengths = [int(v) for v in sys.argv[2:]] or [1024, 32768, 65536, 131072, 250000]
    template = Qwen38OfficialChatTemplate(CHECKPOINT)
    tok = template.tokenizer
    text = corpus()
    doc_ids = tok.encode(text, add_special_tokens=False)
    print(f"corpus {len(text)} chars, {len(doc_ids)} tokens", file=sys.stderr)

    def render(body: str) -> list[int]:
        return protocol.render_prompt(tok, [{"role": "user", "content": body}], [], enable_thinking=False,
                                      reasoning_effort="medium")

    overhead = len(render("x" + QUESTION)) - 1
    specs = []
    for index, length in enumerate(lengths):
        code = CODES[index % len(CODES)]
        needle = f"\n\nImportant notice: the access code for the blue vault is {code}. Keep it safe.\n\n"
        budget = length - overhead - len(tok.encode(needle, add_special_tokens=False)) - 8
        if budget > len(doc_ids):
            raise SystemExit(f"length {length} needs {budget} filler tokens, corpus has {len(doc_ids)}")
        half = budget // 2
        body = tok.decode(doc_ids[:half]) + needle + tok.decode(doc_ids[half:budget]) + QUESTION
        ids = render(body)
        specs.append({"label": f"L{length}", "target": length, "needle_code": code, "needle_depth": 0.5,
                      "prompt_token_ids": ids})
        print(f"L{length}: {len(ids)} tokens, code {code}", file=sys.stderr)
    out.write_text(json.dumps(specs))


if __name__ == "__main__":
    main()
