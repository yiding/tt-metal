# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Build the N1 teacher-forcing corpus from oracle greedy generations (generate.py outputs):
corpus.json = [{"id", "group", "prompt_len", "tokens" (prompt + oracle greedy continuation)}].

    python -I n1_corpus.py <out corpus.json> <prompts.json>:<gen.json> [...]
"""

import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../../../../..")))

from models.demos.blackhole.nc95.tools.common import chat_tokens  # noqa: E402


def main():
    out = []
    for spec in sys.argv[2:]:
        pf, gf = spec.split(":")
        prompts = {p["id"]: p for p in json.load(open(pf))}
        for it in json.load(open(gf))["items"]:
            p = prompts[it["id"]]
            ids = chat_tokens(p["user"], p.get("effort"), p.get("system"))
            assert len(ids) == it["prompt_len"], (it["id"], len(ids), it["prompt_len"])
            group = "long" if len(ids) > 2048 else f"effort_{p.get('effort') or 'high'}"
            out.append(
                {"id": it["id"], "group": group, "prompt_len": len(ids), "tokens": ids + it["gen"], "eos": it["eos"]}
            )
    json.dump(out, open(sys.argv[1], "w"))
    print(
        len(out),
        "sequences",
        sum(len(c["tokens"]) for c in out),
        "tokens",
        sum(len(c["tokens"]) - c["prompt_len"] for c in out),
        "generated",
    )


if __name__ == "__main__":
    main()
