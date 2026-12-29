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


def require_cached(m):
    """m's expert cache path, for a check that says something about it; None with the cache off. Ends the run if the cache is asked for but no loaded layer goes through it:
    with a block subset (--blocks) that depends on the number of slots (128 since 25 Dec: MoE number 6, block 10, is resident), and without a cached layer everything would be equal."""
    from models.demos.blackhole.nc95.tt import expert_cache as EC

    cp = m.cache_path
    if cp is None:
        if (os.environ.get(EC.PROBE_ENV) or "0").strip() == "1":
            raise SystemExit(f"{EC.PROBE_ENV}=1 without {EC.CACHE_ENV}=on: the expert cache is off")
    elif not cp.layers:
        blocks = EC.moe_blocks(m.d.blocks)
        raise SystemExit(f"the expert cache is on, but no loaded block has a cached layer: nothing would be checked. Cached with these settings: blocks {[blocks[o] for o in cp.order]} "
                         f"({EC.RESIDENT_ENV}=none: all)")
    return cp


def env_threads(default=32) -> int:
    return int(os.environ.get("NC95_THREADS", default))


def serve_open(m, states, decoders=(), seg=None, out=None, rollback=False):
    """N32: the fixed-shape serving open (tt/serving.open_serving: warm every serving program, then forbid
    program-cache misses) unless NC95_SERVE_OPEN=0 (then None). out: a tool's result dict (gets "serving").
    rollback: a prefix cache (DeviceOps.rollback) will run: warm its program too (tt/serving.warm_rollback)."""
    if os.environ.get("NC95_SERVE_OPEN", "1") == "0":
        return None
    from models.demos.blackhole.nc95.tt.serving import open_serving

    info = open_serving(m, states, [d for d in decoders if d is not None], seg=seg, rollback=rollback)
    if out is not None:
        out["serving"] = info
    return info


def banked_experts(w1, w2):
    """experts' weights [n, E, 768, 2048] and [n, E, 2048, 768], a card's half of the hidden columns, in the layout that experts_idx and moe_grouped read"""
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    return XL.Banked(*XL.relayout(w1, 1, 1, 0)), XL.Banked(*XL.relayout(w2, 1, 2, 0))
