# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Tokenizer / chat-template helpers for the nc95 CPU tools (mistral_common >= 2.0.0rc1, tekken v15).

Chat template (pinned in N0): `<s>[MODEL_SETTINGS]{"reasoning_effort": "<effort>"}[/MODEL_SETTINGS][INST]...[/INST]`;
the default effort is "high" (mistral_common fills it when the request has none); allowed: low | high | max.
The model answers with `[THINK]...[/THINK]` then the reply, ending with `</s>` (id 2).
"""

import os
import resource

TOKENIZER = "/data/models/NemoChonk-Nano-95B-A7B-Preview/tekken.json"
EOS = 2
THINK, END_THINK = 34, 35

_tok = None


def tokenizer():
    global _tok
    if _tok is None:
        from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

        _tok = MistralTokenizer.from_file(TOKENIZER)
    return _tok


def chat_tokens(user: str, effort: str | None = None, system: str | None = None) -> list[int]:
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    kw = {} if effort is None else {"reasoning_effort": effort}
    return tokenizer().encode_chat_completion(ChatCompletionRequest(messages=msgs, **kw)).tokens


def decode(ids, keep_special=True) -> str:
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

    pol = SpecialTokenPolicy.KEEP if keep_special else SpecialTokenPolicy.IGNORE
    return tokenizer().instruct_tokenizer.tokenizer.decode(list(ids), special_token_policy=pol)


def load_avg() -> str:
    return " ".join(open("/proc/loadavg").read().split()[:3])


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def cpu_seconds() -> float:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def env_threads(default=32) -> int:
    return int(os.environ.get("NC95_THREADS", default))


def serve_open(m, states, decoders=(), seg=None, out=None):
    """N32: the fixed-shape serving open (tt/serving.open_serving: warm every serving program, then forbid
    program-cache misses) when the fixed row forms are on (NC95_FIXED) and NC95_SERVE_OPEN != 0; else None (the
    dynamic A/B reference). out: a tool's result dict (gets "serving")."""
    from models.demos.blackhole.nc95.tt import model as M

    if not M.FIXED or os.environ.get("NC95_SERVE_OPEN", "1") == "0":
        return None
    from models.demos.blackhole.nc95.tt.serving import open_serving

    info = open_serving(m, states, [d for d in decoders if d is not None], seg=seg)
    if out is not None:
        out["serving"] = info
    return info
