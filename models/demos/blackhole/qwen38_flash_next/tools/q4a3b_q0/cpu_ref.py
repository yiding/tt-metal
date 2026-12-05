# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The ``tt/`` CPU oracle on any checkpoint a manifest pins (``manifests.py``; CPU only).

The checkpoint's own config.json selects its manifest (``Qwen38Config.from_checkpoint``), so the oracle runs through
the real config and checkpoint path: no runtime patches (the Q0 version of this harness relaxed the pins at runtime).

Routed-expert precision (``--experts``): ``bf16`` (checkpoint), ``bf8`` / ``bf4``: every routed expert matrix replaced
by its exact Bfp8_b / Bfp4_b value as the device stores it (``W^T`` in TILE layout: a 16-element face row = 16
consecutive output features at one input index share one exponent; ``bfp8_round`` / ``bfp4_round`` from the q38fn
tools, which E1 verified against the device packer). ``--dense fp32`` runs the whole oracle in fp32
(``qwen38_numerics.install_fp32_oracle``), as the q38fn E1 oracle did.

Subcommands:
  ``smoke``  greedy generation for a few chat prompts, prints the text and the CPU time per decoded token.
  ``tf``     teacher-forced logits over prompt + continuation for several expert precisions; KL / top-1 vs the first.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("QWEN38_TP", "1")

import torch

PKG = "models.demos.blackhole.qwen38_flash_next"
DEFAULT_CKPT = Path("/data/models/Qwen4-35B-A3B")


# ------------------------------------------------------------------ expert precision

EXPERT_MODE = {"mode": "bf16"}


def install_expert_precision() -> None:
    """``Qwen38MoE.expert`` returns the weights at ``EXPERT_MODE['mode']`` (bf16 / bf8 / bf4), cached per mode."""

    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_numerics import bfp8_round
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_reference_corpus import bfp4_round
    from models.demos.blackhole.qwen38_flash_next.tt import moe as tt_moe

    rounders = {"bf8": bfp8_round, "bf4": bfp4_round}

    def expert(self, expert_index):
        base = self.weights.expert(expert_index)
        mode = EXPERT_MODE["mode"]
        if mode == "bf16":
            return base
        caches = self.__dict__.setdefault("_q0_caches", {})
        cache = caches.setdefault(mode, {})
        hit = cache.get(expert_index)
        if hit is None:
            r = rounders[mode]
            # gate_up rows: gate [0, I) then up [I, 2I); I % 16 == 0 so no 16-row exponent block straddles them.
            hit = tt_moe.Qwen38ExpertWeights(
                r(base.gate_up).to(torch.bfloat16), r(base.down).to(torch.bfloat16), base.intermediate_size
            )
            cache[expert_index] = hit
        return hit

    tt_moe.Qwen38MoE.expert = expert


def drop_expert_caches(oracle, keep_base: bool = True) -> None:
    for layer in oracle._layers.values():
        layer.mlp.__dict__.pop("_q0_caches", None)
        if not keep_base:
            layer.mlp.weights._expert_cache.clear()


# ------------------------------------------------------------------ model


class Q0Oracle:
    def __init__(self, root: Path, *, dense: str = "bf16", threads: int = 16):
        from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
        from models.demos.blackhole.qwen38_flash_next.config import Qwen38Placement
        from models.demos.blackhole.qwen38_flash_next.tt.model import Qwen38TextModelOracle

        torch.set_num_threads(threads)
        install_expert_precision()
        self.checkpoint = Qwen38Checkpoint(root)
        self.config = self.checkpoint.config
        placement = Qwen38Placement(self.config, mesh_shape=(1, 1), physical_ids=(0,))
        self.oracle = Qwen38TextModelOracle(self.checkpoint, placement)
        t0 = time.time()
        for index in range(self.config.num_hidden_layers):
            self.oracle.layer(index)
        self.load_s = time.time() - t0
        io = self.oracle.model_io
        self.head_weight = io.lm_head_weight_shard(0).float()
        self.dense = dense
        if dense == "fp32":
            from models.demos.blackhole.qwen38_flash_next.tools.qwen38_numerics import install_fp32_oracle

            install_fp32_oracle()
            embed = io.embed
            io.embed = lambda ids: embed(ids).float()

    def forward(self, ids, state=None):
        with torch.no_grad():
            out = self.oracle.forward(torch.tensor([ids], dtype=torch.long), state=state, return_logits=False)
        return out.hidden_states, out.state

    def logits(self, hidden, rows: int = 256):
        flat = hidden.reshape(-1, hidden.shape[-1]).float()
        return torch.cat([flat[i : i + rows] @ self.head_weight.T for i in range(0, flat.shape[0], rows)])

    def greedy(self, ids, max_new: int, stop: set[int]):
        t0 = time.time()
        hidden, state = self.forward(ids)
        prefill_s = time.time() - t0
        token = int(self.logits(hidden[:, -1:]).argmax(-1))
        out, step_s = [token], []
        while len(out) < max_new and token not in stop:
            t1 = time.time()
            hidden, state = self.forward([token], state)
            token = int(self.logits(hidden[:, -1:]).argmax(-1))
            step_s.append(time.time() - t1)
            out.append(token)
        return out, prefill_s, step_s


def tokenizer(root: Path):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(root / "tokenizer-compat"))


def chat_ids(tok, text: str, effort: str = "off") -> list[int]:
    rendered = tok.apply_chat_template(
        [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, reasoning_effort=effort
    )
    return tok.encode(rendered, add_special_tokens=False)


def kl_rows(p_logits: torch.Tensor, q_logits: torch.Tensor) -> torch.Tensor:
    """KL(p || q) per row (nats), fp64."""

    lp = torch.log_softmax(p_logits.double(), -1)
    lq = torch.log_softmax(q_logits.double(), -1)
    return (lp.exp() * (lp - lq)).sum(-1)


SMOKE_PROMPTS = [
    "What is the capital of France? Answer in one sentence.",
    "Write a Python function that returns the n-th Fibonacci number.",
    "Explain in two sentences why the sky is blue.",
]


def cmd_smoke(args) -> None:
    root = Path(args.checkpoint)
    tok = tokenizer(root)
    model = Q0Oracle(root, dense=args.dense, threads=args.threads)
    EXPERT_MODE["mode"] = args.experts
    stop = {248046, 248044}
    rows = []
    for prompt in SMOKE_PROMPTS[: args.prompts]:
        ids = chat_ids(tok, prompt, args.effort)
        out, prefill_s, step_s = model.greedy(ids, args.max_new, stop)
        steady = step_s[2:] or step_s
        row = {
            "prompt": prompt,
            "prompt_tokens": len(ids),
            "new_tokens": len(out),
            "prefill_s": round(prefill_s, 2),
            "decode_s_per_token_median": round(sorted(steady)[len(steady) // 2], 3) if steady else None,
            "decode_s_per_token_mean": round(sum(steady) / len(steady), 3) if steady else None,
            "text": tok.decode(out),
            "prompt_ids": ids,
            "ids": out,
        }
        print(json.dumps(row, ensure_ascii=False), flush=True)
        rows.append(row)
    meta = {"load_s": round(model.load_s, 1), "dense": args.dense, "experts": args.experts, "threads": args.threads,
            "loadavg": os.getloadavg(), "affinity": sorted(os.sched_getaffinity(0))}
    print(json.dumps(meta))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"rows": rows, "meta": meta}, indent=1, ensure_ascii=False))


def cmd_tf(args) -> None:
    """Teacher-forced: greedy continuation from the first precision (``--gen`` tokens) becomes the forced sequence;
    every precision then scores prompt + continuation in one forward; KL / top-1 on the continuation positions."""

    root = Path(args.checkpoint)
    tok = tokenizer(root)
    model = Q0Oracle(root, dense=args.dense, threads=args.threads)
    modes = args.modes.split(",")
    prompts = [json.loads(l)["prompt"] for l in open(args.prompts_file)] if args.prompts_file else SMOKE_PROMPTS
    prompts = prompts[: args.prompts]
    results = []
    for prompt in prompts:
        ids = chat_ids(tok, prompt, args.effort)
        EXPERT_MODE["mode"] = modes[0]
        # stop at EOS: positions after <|im_end|> are off-distribution and inflate KL (Q0 smoke prompt 1 ran without)
        cont, _, _ = model.greedy(ids, args.gen, {248046, 248044})
        seq = ids + cont[:-1]
        n_prompt = len(ids)
        logits = {}
        for mode in modes:
            EXPERT_MODE["mode"] = mode
            t0 = time.time()
            hidden, _ = model.forward(seq)
            logits[mode] = model.logits(hidden[0, n_prompt - 1 :])
            print(f"  {mode}: {len(seq)} tokens in {time.time() - t0:.1f} s", file=sys.stderr, flush=True)
        ref = logits[modes[0]]
        row = {"prompt": prompt[:60], "prompt_tokens": n_prompt, "scored": int(ref.shape[0])}
        for mode in modes[1:]:
            kl = kl_rows(ref, logits[mode])
            top1 = (ref.argmax(-1) == logits[mode].argmax(-1)).float()
            row[mode] = {
                "kl_mean": float(kl.mean()),
                "kl_median": float(kl.median()),
                "kl_max": float(kl.max()),
                "top1_agree": float(top1.mean()),
            }
        print(json.dumps(row), flush=True)
        results.append(row)
        drop_expert_caches(model.oracle)
    meta = {"dense": args.dense, "modes": modes, "threads": args.threads, "loadavg": os.getloadavg()}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps({"rows": results, "meta": meta}, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default=str(DEFAULT_CKPT))
    p.add_argument("--dense", choices=("bf16", "fp32"), default="bf16")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--effort", default="off")
    p.add_argument("--out")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--experts", choices=("bf16", "bf8", "bf4"), default="bf16")
    s.add_argument("--prompts", type=int, default=3)
    s.add_argument("--max-new", type=int, default=48)
    t = sub.add_parser("tf")
    t.add_argument("--modes", default="bf16,bf8,bf4")
    t.add_argument("--prompts", type=int, default=3)
    t.add_argument("--prompts-file")
    t.add_argument("--gen", type=int, default=64)
    args = p.parse_args()
    {"smoke": cmd_smoke, "tf": cmd_tf}[args.cmd](args)


if __name__ == "__main__":
    main()
