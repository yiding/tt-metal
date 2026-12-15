# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Numerics harness for the hybrid model: where the device-vs-oracle error comes from.

Subcommands (see the lab note ``2026-11-18 - q38fn numerics``, section "Harness"):

``oracle``   (CPU, ``QWEN38_TP`` unset or 4) the ``tt/`` oracle teacher-forced over an acceptance prompt plus N tokens of
             its record continuation, in ONE batched forward, at ``--precision bf16`` (the oracle as T7 runs it: bf16
             activations, bf16 dense weights, the CPU BF4 kernel for the routed experts) or ``fp32`` (the same weights,
             fp32 activations and fp32 math everywhere; the reference the bf16 oracle is measured against). Writes
             ``logits.pt`` (fp32 ``[positions, V]``) + ``meta.json``; ``--capture`` also writes the per-layer /
             per-component tensors at every position (``capture.pt``, see ``ComponentCapture``).
``logits``   compare two logits sets position by position: PCC, KL(a || b), top-1, a's top-2 margin; a set is a
             ``logits.pt`` of this tool, a T7 oracle directory (``oracle-prompt-logits.pt`` + ``oracle-step-logits.pt``)
             or a device directory of ``qwen38_hybrid_validate.py device`` (``device-logits.pt``).
``device``   (hardware, ``QWEN38_TP`` = 1 or 2) the chat chain's eager decode teacher-forced over the same tokens with
             hooks reading back every layer's component inputs / outputs (``capture.pt``) and the full logits.
``replay``   (CPU) the per-layer / per-component error table of a device capture: every component's local error (the
             oracle component run on the device's own inputs, fp32, against the device's output) and the accumulated
             error (the device's tensor against the oracle run's), per layer and per component.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import types
from pathlib import Path
from typing import Any, Callable

import torch

PACKAGE = "models.demos.blackhole.qwen38_flash_next"
CHECKPOINT = Path(os.environ.get("QWEN38_CHECKPOINT", "/data/models/Qwen3.8-Flash-Next"))
CACHE_ROOT = Path(os.environ.get("QWEN38_CACHE_ROOT", "/data/models/qwen38-cache"))
ACCEPTANCE = Path(__file__).resolve().parent / "acceptance" / "greedy-prompts.jsonl"
NUM_LAYERS = 48


def _log(event: str, **values: Any) -> None:
    print(json.dumps({"t": round(time.time(), 3), "event": event, **values}, default=str), flush=True)


def acceptance_record(name: str) -> dict[str, Any]:
    for line in ACCEPTANCE.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["prompt"] == name:
            return record
    raise SystemExit(f"no acceptance record {name!r} in {ACCEPTANCE}")


LONG_PROMPT_TAIL = "json"
LONG_PROMPT_FILLER = ("document", "refactor", "story", "code", "summary", "chat", "prose", "math", "list", "fact")


def long_prompt_ids(length: int) -> list[int]:
    """``long<N>``: an N-token prompt for long-context measurements (U8): complete turns of the acceptance records
    (prompt ids + generated ids, ``LONG_PROMPT_FILLER`` cycled) cut to ``N - len(tail)`` tokens, then the
    ``LONG_PROMPT_TAIL`` record's prompt; its generated ids are the continuation."""

    tail = [int(t) for t in acceptance_record(LONG_PROMPT_TAIL)["prompt_token_ids"]]
    turns = []
    for name in LONG_PROMPT_FILLER:
        record = acceptance_record(name)
        turns.append([int(t) for t in record["prompt_token_ids"]] + [int(t) for t in record["generated_token_ids"]])
    if length <= len(tail):
        raise SystemExit(f"long{length}: shorter than the {LONG_PROMPT_TAIL} tail ({len(tail)} tokens)")
    filler: list[int] = []
    while len(filler) < length - len(tail):
        for turn in turns:
            filler.extend(turn)
    return filler[: length - len(tail)] + tail


def forced_tokens(prompt: str, continuation: int) -> tuple[list[int], int]:
    """The teacher-forced sequence: the record's prompt ids then ``continuation`` tokens of its generated ids (the
    oracle's own greedy stream for ``json``); returns (tokens, prompt length). ``long<N>``: :func:`long_prompt_ids`
    with the tail record's generated ids."""

    if prompt.startswith("long") and prompt[4:].isdigit():
        ids = long_prompt_ids(int(prompt[4:]))
        record = acceptance_record(LONG_PROMPT_TAIL)
        return ids + [int(t) for t in record["generated_token_ids"][:continuation]], len(ids)
    record = acceptance_record(prompt)
    ids = [int(t) for t in record["prompt_token_ids"]]
    return ids + [int(t) for t in record["generated_token_ids"][:continuation]], len(ids)


def group_cache_root() -> Path:
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import BF4GroupCacheIdentity, Qwen38BF4GroupCache

    return Qwen38BF4GroupCache(CACHE_ROOT / "caches", BF4GroupCacheIdentity.for_ring(8)).root


# ---------------------------------------------------------------- metrics


def rel_err(actual: torch.Tensor, reference: torch.Tensor) -> float:
    """||actual - reference|| / ||reference|| over all elements (fp64)."""

    a = actual.double().flatten()
    r = reference.double().flatten()
    denominator = float(r.norm())
    return float((a - r).norm()) / denominator if denominator else float("nan")


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.double().flatten()
    b = b.double().flatten()
    a = a - a.mean()
    b = b - b.mean()
    denominator = float(a.norm() * b.norm())
    return float(a @ b) / denominator if denominator else float("nan")


def kl(p_logits: torch.Tensor, q_logits: torch.Tensor) -> float:
    """KL(p || q) of the softmax distributions of two logit rows (fp64)."""

    log_p = torch.log_softmax(p_logits.double(), dim=-1)
    log_q = torch.log_softmax(q_logits.double(), dim=-1)
    return float((log_p.exp() * (log_p - log_q)).sum())


# ---------------------------------------------------------------- precision-generic oracle


def bfp8_round(weight: torch.Tensor) -> torch.Tensor:
    """The Bfp8_b value of every element of a linear weight ``[out, in]`` (the device's TILE layout of ``W^T``: a face
    row is 16 consecutive output features at one input index): blocks of 16 output rows share the block's largest
    exponent, each element keeps a sign and 7 mantissa bits (round to nearest even, clamped), as ``bfp4_round`` does
    with 3. Returns the input dtype (bf16 holds every Bfp8_b value exactly)."""

    out_features = weight.shape[0]
    if out_features % 16:
        pad = 16 - out_features % 16
        padded = torch.cat([weight, weight.new_zeros(pad, *weight.shape[1:])])
        return bfp8_round(padded)[:out_features]
    x = weight.detach().float().reshape(out_features // 16, 16, -1)
    magnitude = x.abs()
    _, exponent = torch.frexp(magnitude)
    exponent = torch.where(magnitude > 0, exponent - 1, torch.full_like(exponent, -200))
    shared = exponent.amax(dim=1, keepdim=True)
    scale = torch.exp2((shared - 6).float())
    q = torch.round(magnitude / scale).clamp_(max=127.0)
    return (torch.sign(x) * q * scale).reshape(weight.shape).to(weight.dtype)


class _TorchFP32(types.ModuleType):
    """``torch`` as an fp32 oracle function sees it: ``torch.bfloat16`` names float32, so the ``tt/`` oracle's BF16
    activation guards and casts admit / keep fp32 activations. Everything else is torch."""

    def __init__(self) -> None:
        super().__init__("torch_fp32_view")

    def __getattr__(self, name: str):
        if name == "bfloat16":
            return torch.float32
        return getattr(torch, name)


class _FunctionalFP32(types.ModuleType):
    """``torch.nn.functional`` with every linear / conv computed in fp32 (weights and inputs widened exactly)."""

    def __init__(self) -> None:
        super().__init__("functional_fp32_view")

    def __getattr__(self, name: str):
        import torch.nn.functional as F

        return getattr(F, name)

    @staticmethod
    def linear(x, weight, bias=None):
        import torch.nn.functional as F

        return F.linear(x.float(), weight.float(), None if bias is None else bias.float())

    @staticmethod
    def conv1d(x, weight, *args, **kwargs):
        import torch.nn.functional as F

        return F.conv1d(x.float(), weight.float(), *args, **kwargs)


def _rebind(function: Callable, overrides: dict[str, Any]) -> Callable:
    """``function`` with its module globals overridden (the same code object, a private globals dict)."""

    rebound = types.FunctionType(
        function.__code__,
        {**function.__globals__, **overrides},
        function.__name__,
        function.__defaults__,
        function.__closure__,
    )
    rebound.__kwdefaults__ = function.__kwdefaults__
    rebound.__qualname__ = function.__qualname__
    rebound.__doc__ = function.__doc__
    return rebound


def install_fp32_oracle() -> None:
    """Rebind the ``tt/`` oracle's forward functions so the whole model runs in fp32 (activations, matmuls, convs,
    norms, RoPE, the GDN recurrence, the QSA softmax and the indexer). Load-time weight checks are unchanged (the
    weights stay the checkpoint's bf16 values, widened exactly at use)."""

    from models.demos.blackhole.qwen38_flash_next import reference
    from models.demos.blackhole.qwen38_flash_next.tt import gdn, gr, layer, model, moe, ple, qsa

    torch_fp32 = _TorchFP32()
    functional = _FunctionalFP32()
    original_conv = reference.causal_depthwise_conv1d

    def conv(hidden_states, weight, initial_state=None, **kwargs):
        if initial_state is not None:
            initial_state = initial_state.float()
        return original_conv(hidden_states.float(), weight.float(), initial_state, **kwargs)

    read = _rebind(reference.gated_residual_read, {"F": functional})
    common = {"torch": torch_fp32, "F": functional, "causal_depthwise_conv1d": conv, "gated_residual_read": read}
    gdn.Qwen38GDN.forward = _rebind(gdn.Qwen38GDN.forward, common)
    qsa.Qwen38QSA.forward = _rebind(qsa.Qwen38QSA.forward, common)
    ple.Qwen38PLE.forward = _rebind(ple.Qwen38PLE.forward, common)
    gr.Qwen38GatedResidual.read = _rebind(gr.Qwen38GatedResidual.read, common)
    moe.Qwen38MoE.route = _rebind(moe.Qwen38MoE.route, common)
    moe.Qwen38MoE._shared = _rebind(moe.Qwen38MoE._shared, common)
    layer.Qwen38DecoderLayer.forward = _rebind(layer.Qwen38DecoderLayer.forward, common)
    model.Qwen38FinalMixer.__call__ = _rebind(model.Qwen38FinalMixer.__call__, common)
    text_rope = _rebind(model.text_rope, common)
    model.Qwen38TextModelOracle.forward = _rebind(
        model.Qwen38TextModelOracle.forward, {**common, "text_rope": text_rope}
    )
    # QSA state validation (bf16 K / V) runs on fp32 K / V
    for name, value in vars(qsa).items():
        if isinstance(value, type) and value.__module__ == qsa.__name__:
            for attribute, member in list(vars(value).items()):
                if isinstance(member, types.FunctionType) and "bfloat16" in member.__code__.co_names:
                    if attribute != "from_checkpoint":
                        setattr(value, attribute, _rebind(member, common))


def install_cpu_routed(cpu, *, keep_fp32: bool) -> None:
    """The oracle's routed experts from the CPU BF4 kernel (exact BF4 values, fp32 math): T7's oracle. In bf16 mode the
    routed sum is rounded to bf16 as T7's oracle does; in fp32 mode it stays fp32."""

    from models.demos.blackhole.qwen38_flash_next.tt import moe as tt_moe

    original = tt_moe.Qwen38MoE._routed

    def routed(self, flat, routing, *, owner=None):
        if owner is not None or not self.weights.prefix.startswith("model.language_model.layers."):
            return original(self, flat, routing, owner=owner)
        layer = int(self.weights.prefix.split(".")[3])
        parts = [
            cpu.routed(
                layer,
                flat[start : start + 32].contiguous(),
                routing.indices[start : start + 32].contiguous(),
                routing.scores[start : start + 32].to(torch.float32).contiguous(),
            )
            for start in range(0, flat.shape[0], 32)
        ]
        out = torch.cat(parts)
        return out if keep_fp32 else out.to(flat.dtype)

    tt_moe.Qwen38MoE._routed = routed


class Oracle:
    """``Qwen38TextModelOracle`` (TP4-shaped placement, dummy ids) with the CPU BF4 routed experts, at bf16 (T7's
    oracle) or fp32; fp32 LM head as ``OracleRunner``."""

    def __init__(self, precision: str, *, threads: int, cpu_threads: int):
        from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
        from models.demos.blackhole.qwen38_flash_next.config import Qwen38Placement
        from models.demos.blackhole.qwen38_flash_next.cpu import Qwen38CpuMoE
        from models.demos.blackhole.qwen38_flash_next.tt.model import Qwen38TextModelOracle

        if os.environ.get("QWEN38_TP", "4") != "4":
            raise SystemExit("the oracle is TP4-shaped: run it with QWEN38_TP unset or 4")
        if precision not in ("bf16", "fp32"):
            raise ValueError(f"precision must be bf16 or fp32, got {precision!r}")
        torch.set_num_threads(threads)
        self.precision = precision
        checkpoint = Qwen38Checkpoint(CHECKPOINT)
        placement = Qwen38Placement(checkpoint.config, mesh_shape=(1, 4), physical_ids=(0, 1, 2, 3))
        self.oracle = Qwen38TextModelOracle(checkpoint, placement)
        self.config = checkpoint.config
        for index in range(self.config.num_hidden_layers):  # load-time checks with the real torch
            self.oracle.layer(index)
        io = self.oracle.model_io
        self.head_weight = torch.cat([io.lm_head_weight_shard(device) for device in range(4)]).float()
        self.cpu = Qwen38CpuMoE(group_cache_root(), layers=range(NUM_LAYERS), threads=cpu_threads)
        install_cpu_routed(self.cpu, keep_fp32=precision == "fp32")
        if precision == "fp32":
            install_fp32_oracle()
            embed = io.embed
            io.embed = lambda ids: embed(ids).float()  # exact: the table's bf16 values

    def round_weights(self, modules: list[str]) -> dict[str, int]:
        """Replace the dense matmul weights the device holds as BFP8 (``QWEN38_DENSE_WEIGHT_DTYPE`` bf8: GDN
        qkvz/a/b/out, QSA qg/k/v/out/index_qk, the shared expert, the LM head, the final mixer's down / up) by their
        emulated BFP8 values (``bfp8_round``), per module; returns the tensors rounded per module."""

        from models.demos.blackhole.qwen38_flash_next.tt.gdn import Qwen38GDN

        counts: dict[str, int] = {}

        def replace(owner, name: str, module: str) -> None:
            value = getattr(owner, name)
            rounded = bfp8_round(value)
            if name in getattr(owner, "__dict__", {}) and not hasattr(type(owner), "__dataclass_fields__"):
                owner.__dict__[name] = rounded
            else:
                object.__setattr__(owner, name, rounded)
            counts[module] = counts.get(module, 0) + 1

        for index in range(self.config.num_hidden_layers):
            layer = self.oracle.layer(index)
            if isinstance(layer.attention, Qwen38GDN):
                if "gdn" in modules:
                    for name in ("qkv", "a", "b", "z", "out"):
                        replace(layer.attention.weights, name, "gdn")
            elif "qsa" in modules:
                for name in ("qg", "k", "v", "out", "index_qk"):
                    replace(layer.attention.weights, name, "qsa")
            if "shared" in modules:
                weights = layer.mlp.weights
                for name in ("shared_gate_proj", "shared_up_proj", "shared_down_proj", "shared_scalar_gate"):
                    getattr(weights, name)  # load the cached property into __dict__
                    weights.__dict__[name] = bfp8_round(weights.__dict__[name])
                    counts["shared"] = counts.get("shared", 0) + 1
        if "lm_head" in modules:
            self.head_weight = bfp8_round(self.head_weight).float()
            counts["lm_head"] = 1
        if "final_mixer" in modules:
            for name in ("down", "up"):
                replace(self.oracle.final_mixer.weights, name, "final_mixer")
        return counts

    def forward(self, ids: list[int], state=None, *, layer_observer=None):
        with torch.no_grad():
            output = self.oracle.forward(
                torch.tensor([ids], dtype=torch.long), state=state, return_logits=False, layer_observer=layer_observer
            )
        return output.hidden_states, output.state

    def logits(self, hidden: torch.Tensor, rows: int = 512) -> torch.Tensor:
        flat = hidden.reshape(-1, hidden.shape[-1]).float()
        return torch.cat([flat[i : i + rows] @ self.head_weight.T for i in range(0, flat.shape[0], rows)])


def run_oracle(args: argparse.Namespace) -> None:
    if args.prompts or args.sequences:
        run_oracle_set(args)
        return
    tokens, prompt_len = forced_tokens(args.prompt, args.continuation)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    oracle = Oracle(args.precision, threads=args.threads, cpu_threads=args.cpu_threads)
    if args.round_weights:
        _log("rounded_weights", **oracle.round_weights(args.round_weights))
    capture = ComponentCapture(oracle.config, positions=None) if args.capture else None
    if capture is not None:
        capture.install_oracle(oracle.oracle)
    _log("oracle_start", prompt=args.prompt, tokens=len(tokens), precision=args.precision)
    hidden_parts = []
    state = None
    for start in range(0, len(tokens), args.chunk):
        hidden, state = oracle.forward(tokens[start : start + args.chunk], state)
        hidden_parts.append(hidden)
        _log("oracle_chunk", start=start, seconds=round(time.monotonic() - started, 1))
    logits = oracle.logits(torch.cat(hidden_parts, dim=1))
    torch.save(logits.float(), out / "logits.pt")
    if capture is not None:
        capture.put("final.hidden", torch.cat(hidden_parts, dim=1))
        capture.save(
            out / "capture.pt",
            meta={
                "source": f"oracle-{args.precision}",
                "tokens": tokens,
                "prompt_tokens": prompt_len,
                "positions": list(range(len(tokens))),
            },
        )
    (out / "meta.json").write_text(
        json.dumps(
            {
                "kind": "oracle",
                "precision": args.precision,
                "prompt": args.prompt,
                "prompt_tokens": prompt_len,
                "tokens": tokens,
                "chunk": args.chunk,
                "routed_experts": "cpu.Qwen38CpuMoE (exact BF4 values, fp32 math)",
                "seconds": round(time.monotonic() - started, 1),
            },
            indent=1,
        )
    )
    _log("oracle_done", seconds=round(time.monotonic() - started, 1))


def oracle_sequence(
    oracle: Oracle, tokens: list[int], first: int, out: Path, *, chunk: int, routing: bool, meta: dict[str, Any]
) -> int:
    """``tokens`` through the oracle: ``<out>/logits.pt`` (position -> fp32 row) from ``first`` on, ``meta.json``,
    and with ``routing`` the oracle's routing at those positions (``routing.pt``, ``OracleRoutingCapture``)."""

    started = time.monotonic()
    out.mkdir(parents=True, exist_ok=True)
    capture = OracleRoutingCapture(oracle.oracle, oracle.config.num_hidden_layers, first) if routing else None
    rows: dict[int, torch.Tensor] = {}
    state = None
    try:
        for start in range(0, len(tokens), chunk):
            if capture is not None:
                capture.start = start
            hidden, state = oracle.forward(tokens[start : start + chunk], state)
            end = start + hidden.shape[1]
            if end > first:
                keep = hidden[:, max(first, start) - start :]
                for offset, row in enumerate(oracle.logits(keep)):
                    rows[max(first, start) + offset] = row.float()
    finally:
        if capture is not None:
            capture.uninstall()
    torch.save(rows, out / "logits.pt")
    meta = {
        "kind": "oracle",
        "precision": oracle.precision,
        "tokens": tokens,
        "first_position": first,
        **meta,
        "seconds": round(time.monotonic() - started, 1),
    }
    if capture is not None:
        capture.save(out / "routing.pt", meta=meta)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    return len(rows)


def run_oracle_set(args: argparse.Namespace) -> None:
    """An evaluation set: per prompt ``<out>/<prompt>/logits.pt`` (position -> fp32 row) from the last prompt position
    on (``--from-prompt-end``, the device's first decode step after a chunked prefill) or from 0; ``--capture-routing``
    adds the oracle's routing there (``routing.pt``). ``--sequences``: the token sequences of a device run's greedy
    generations (``<dir>/<fix set>/greedy/<prompt>/greedy.pt``) instead, mirrored under ``<out>``."""

    oracle = Oracle(args.precision, threads=args.threads, cpu_threads=args.cpu_threads)
    if args.round_weights:
        _log("rounded_weights", **oracle.round_weights(args.round_weights))
    jobs: list[tuple[Path, list[int], int, dict[str, Any]]] = []
    if args.sequences:
        root = Path(args.sequences)
        for path in sorted(root.glob("**/greedy.pt")):
            record = torch.load(path)
            relative = path.parent.relative_to(root)
            jobs.append(
                (
                    Path(args.out) / relative,
                    [int(t) for t in record["tokens"]],
                    int(record["prompt_tokens"]) - 1,
                    {"prompt": record["prompt"], "prompt_tokens": int(record["prompt_tokens"]), "source": str(path)},
                )
            )
    else:
        for prompt in args.prompts:
            tokens, prompt_len = forced_tokens(prompt, args.continuation)
            first = prompt_len - 1 if args.from_prompt_end else 0
            jobs.append((Path(args.out) / prompt, tokens, first, {"prompt": prompt, "prompt_tokens": prompt_len}))
    for out, tokens, first, meta in jobs:
        started = time.monotonic()
        positions = oracle_sequence(
            oracle, tokens, first, out, chunk=args.chunk, routing=args.capture_routing, meta=meta
        )
        _log("oracle_prompt", out=str(out), positions=positions, seconds=round(time.monotonic() - started, 1))


# ---------------------------------------------------------------- logits sets


def is_logit_set(path: str | Path) -> bool:
    p = Path(path)
    return p.is_dir() and not (p / "logits.pt").exists() and any((d / "logits.pt").exists() for d in p.iterdir())


def load_logit_set(path: str) -> dict[tuple[str, int], torch.Tensor]:
    """(prompt, position) -> fp32 logits row: a set directory (``<prompt>/logits.pt``) or one logits source."""

    p = Path(path)
    if is_logit_set(p):
        out = {}
        for d in sorted(p.iterdir()):
            if (d / "logits.pt").exists():
                out.update({(d.name, k): v for k, v in load_logits(str(d)).items()})
        return out
    return {("", k): v for k, v in load_logits(path).items()}


def load_logits(path: str) -> dict[int, torch.Tensor]:
    """position -> fp32 logits row, from this tool's ``logits.pt`` (directory or file), a T7 oracle directory or a
    ``qwen38_hybrid_validate.py device`` directory."""

    p = Path(path)
    if p.is_dir() and (p / "logits.pt").exists():
        p = p / "logits.pt"
    if p.is_file():
        value = torch.load(p)
        if isinstance(value, dict):
            return {int(k): v.float() for k, v in value.items()}
        return {i: row.float() for i, row in enumerate(value)}
    if (p / "device-logits.pt").exists():
        return {int(k): v.float() for k, v in torch.load(p / "device-logits.pt").items()}
    if (p / "oracle-prompt-logits.pt").exists():
        rows = torch.load(p / "oracle-prompt-logits.pt").float()
        if (p / "oracle-step-logits.pt").exists():
            rows = torch.cat([rows, torch.load(p / "oracle-step-logits.pt").float()])
        return {i: row for i, row in enumerate(rows)}
    raise SystemExit(f"no logits under {path}")


def compare_logits(
    a: dict[int, torch.Tensor], b: dict[int, torch.Tensor], positions: list[int] | None = None
) -> list[dict[str, Any]]:
    common = sorted(set(a) & set(b)) if positions is None else positions
    rows = []
    for position in common:
        ra, rb = a[position], b[position]
        width = min(ra.shape[0], rb.shape[0])
        ra, rb = ra[:width], rb[:width]
        top = torch.topk(ra, 2)
        rows.append(
            {
                "position": position,
                "pcc": pcc(ra, rb),
                "kl": kl(ra, rb),
                "top1_agree": int(ra.argmax()) == int(rb.argmax()),
                "a_margin": float(top.values[0] - top.values[1]),
            }
        )
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    pccs = sorted(row["pcc"] for row in rows)
    kls = sorted(row["kl"] for row in rows)
    return {
        "positions": len(rows),
        "pcc_mean": sum(pccs) / len(pccs),
        "pcc_min": pccs[0],
        "pcc_p10": pccs[len(pccs) // 10],
        "kl_mean": sum(kls) / len(kls),
        "kl_max": kls[-1],
        "kl_p90": kls[(9 * len(kls)) // 10],
        "top1": sum(row["top1_agree"] for row in rows) / len(rows),
        "worst_pcc_positions": [row["position"] for row in sorted(rows, key=lambda r: r["pcc"])[:5]],
        "worst_kl_positions": [row["position"] for row in sorted(rows, key=lambda r: -r["kl"])[:5]],
    }


def run_logits(args: argparse.Namespace) -> dict[str, Any]:
    if is_logit_set(args.a) or is_logit_set(args.b) or args.base:
        return run_logit_sets(args)
    a, b = load_logits(args.a), load_logits(args.b)
    rows = compare_logits(a, b)
    report: dict[str, Any] = {"a": args.a, "b": args.b, "all": summarize(rows)}
    if args.split is not None:
        report["prompt"] = summarize([r for r in rows if r["position"] < args.split])
        report["generated"] = summarize([r for r in rows if r["position"] >= args.split])
    if args.rows:
        report["rows"] = rows
    print(json.dumps(report, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    return report


def run_logit_sets(args: argparse.Namespace) -> dict[str, Any]:
    """Sets (or single sources) compared on their common (prompt, position) keys: per prompt KL / top-1 and the first
    position's KL (the prompt end for ``--from-prompt-end`` sets), totals, and with ``--base`` the paired statistics of
    b against base (the fraction of positions with lower KL, the geometric-mean KL ratio): the mean KL of a few hundred
    positions is dominated by a handful of near-flat distributions, so judge a change by the paired numbers."""

    a, b = load_logit_set(args.a), load_logit_set(args.b)
    base = load_logit_set(args.base) if args.base else None
    keys = sorted(set(a) & set(b) & (set(base) if base is not None else set(b)))

    def stats(run):
        kls = torch.tensor([kl(a[k], run[k][: a[k].shape[0]]) for k in keys], dtype=torch.float64)
        top1 = torch.tensor([int(a[k].argmax()) == int(run[k].argmax()) for k in keys])
        return kls, top1

    kls, top1 = stats(b)
    report: dict[str, Any] = {"a": args.a, "b": args.b, "positions": len(keys), "prompts": {}}
    for prompt in sorted({k[0] for k in keys}):
        index = [i for i, k in enumerate(keys) if k[0] == prompt]
        first = min(keys[i][1] for i in index)
        first_index = next(i for i in index if keys[i][1] == first)
        report["prompts"][prompt or "-"] = {
            "positions": len(index),
            "kl_mean": float(kls[index].mean()),
            "kl_first": float(kls[first_index]),
            "top1": float(top1[index].float().mean()),
            "top1_first": bool(top1[first_index]),
        }
    ordered = torch.sort(kls).values
    report["all"] = {
        "kl_mean": float(kls.mean()),
        "kl_median": float(ordered[len(ordered) // 2]),
        "kl_p90": float(ordered[int(0.9 * len(ordered))]),
        "kl_max": float(ordered[-1]),
        "kl_geomean": float(torch.exp(torch.log(kls.clamp_min(1e-12)).mean())),
        "top1": float(top1.float().mean()),
        "top5_share_of_kl": float(ordered[-5:].sum() / kls.sum()),
    }
    if base is not None:
        base_kls, base_top1 = stats(base)
        report["vs_base"] = {
            "base": args.base,
            "base_kl_mean": float(base_kls.mean()),
            "base_top1": float(base_top1.float().mean()),
            "fraction_lower_kl": float((kls < base_kls).double().mean()),
            "geomean_kl_ratio": float(torch.exp(torch.log(kls.clamp_min(1e-12) / base_kls.clamp_min(1e-12)).mean())),
        }
    print(json.dumps(report, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1))
    return report


# ---------------------------------------------------------------- component capture

# Per layer, the component boundaries of one decoder layer (full width, positions along dim 0):
#   res_pre   [10240] layer input residual (layers 0 and the PLE layer only: equals res_out of the layer before)
#   res_in    [10240] attention GR read input (after the PLE injection on the PLE layer)
#   attn_in   [2560]  attention GR read output = GDN / QSA input;   inj_attn [4] its injection coefficients
#   attn_out  [2560]  GDN / QSA output (attention GR write input)
#   res_mid   [10240] attention GR write output = MLP GR read input
#   mlp_in    [2560]  MLP GR read output = MoE input;                inj_mlp [4]
#   router_idx [10] / router_scores [10]  top-10 experts and normalized scores
#   shared    [2560]  gated shared expert (summed over the TP devices' partials)
#   routed    [2560]  routed experts' weighted sum (device: summed local partials, or the host's CPU sum)
#   mlp_out   [2560]  MoE output (MLP GR write input)
#   res_out   [10240] layer output residual
# plus ``final.hidden`` [2560] (final mixer output) and ``final.logits`` [V] (device runs).
LAYER_FIELDS = (
    "res_pre", "res_in", "attn_in", "inj_attn", "attn_out", "res_mid", "mlp_in", "inj_mlp",
    "router_idx", "router_scores", "shared", "routed", "mlp_out", "res_out",
)  # fmt: skip


# The routing capture's fields: the MoE input (the GR read's block output), the selected experts and their weights.
ROUTING_FIELDS = frozenset({"mlp_in", "router_idx", "router_scores"})


class ComponentCapture:
    """Collects ``[rows, width]`` tensors per ``"<layer>.<field>"`` key, in position order; ``save`` stacks them.
    ``fields``: record only these fields (``ROUTING_FIELDS``: the routing capture; the device reads back nothing else).
    """

    def __init__(self, config, positions=None, fields: frozenset[str] | None = None):
        self.config = config
        self.fields = fields
        self.parts: dict[str, list[torch.Tensor]] = {}
        self.active = True
        self.positions: list[int] = []  # device: the position of each recorded decode step
        self._restore: list[Callable[[], None]] = []

    def want(self, key: str) -> bool:
        return self.active and (self.fields is None or key.split(".", 1)[-1] in self.fields)

    def reset(self) -> None:
        """Drop what was recorded (the next prompt of a set)."""

        self.parts.clear()
        self.positions.clear()

    def put(self, key: str, tensor: torch.Tensor, dtype=torch.float32) -> None:
        if not self.want(key):
            return
        tensor = tensor.detach()
        rows = tensor.reshape(-1, tensor.shape[-1]) if tensor.ndim != 1 else tensor.reshape(1, -1)
        self.parts.setdefault(key, []).append(rows.to(dtype).clone())

    def tensors(self) -> dict[str, torch.Tensor]:
        return {key: torch.cat(parts) for key, parts in self.parts.items()}

    def save(self, path: Path, *, meta: dict[str, Any]) -> None:
        torch.save(
            {"meta": {**meta, "positions": meta.get("positions", self.positions)}, "tensors": self.tensors()}, path
        )

    def install_session(self, session) -> None:
        """Record only inside the session's forced decode steps (one row each), tagged with their position."""

        forced = session._forced_step
        self.active = False

        def step(token_id, next_token_id=None):
            self.positions.append(len(session.committed))
            self.active = True
            try:
                return forced(token_id, next_token_id)
            finally:
                self.active = False

        self._patch(session, "_forced_step", step)

    def uninstall(self) -> None:
        for restore in reversed(self._restore):
            restore()
        self._restore.clear()

    def _patch(self, owner, name: str, wrapper) -> None:
        had = name in vars(owner) if isinstance(owner, type) else name in owner.__dict__
        original = getattr(owner, name) if not isinstance(owner, type) else vars(owner)[name]

        def restore() -> None:
            if had:
                setattr(owner, name, original)
            else:
                delattr(owner, name)

        setattr(owner, name, wrapper)
        self._restore.append(restore)

    # ------------------------------------------------------------ the CPU oracle (batched rows: [1, S, W])

    def install_oracle(self, oracle_model=None) -> None:
        """Instance-level wrappers on the oracle's 48 layers (``Oracle.oracle``; call after the layers exist)."""

        if oracle_model is None:
            raise ValueError("install_oracle needs the Qwen38TextModelOracle")
        ple_layer = self.config.ple_checkpoint_layer
        for index in range(self.config.num_hidden_layers):
            layer = oracle_model.layer(index)
            self._wrap_oracle_layer(index, layer, ple_layer)

    def _wrap_oracle_layer(self, index: int, layer, ple_layer: int) -> None:
        put = self.put
        forward = layer.forward

        def layer_forward(hidden_states, **kwargs):
            if index in (0, ple_layer):
                put(f"{index}.res_pre", hidden_states)
            output = forward(hidden_states, **kwargs)
            put(f"{index}.res_out", output[0])
            return output

        self._patch(layer, "forward", layer_forward)
        for prefix, gr in (("attn", layer.attention_gr), ("mlp", layer.mlp_gr)):
            read, write = gr.read, gr.write

            def gr_read(residual, _read=read, _prefix=prefix):
                block, state = _read(residual)
                put(f"{index}.{'res_in' if _prefix == 'attn' else 'res_mid'}", residual)
                put(f"{index}.{_prefix}_in", block)
                put(f"{index}.inj_{_prefix}", state.injection)
                return block, state

            def gr_write(block_output, state, _write=write, _prefix=prefix):
                put(f"{index}.{_prefix}_out", block_output)
                return _write(block_output, state)

            self._patch(gr, "read", gr_read)
            self._patch(gr, "write", gr_write)
        mlp = layer.mlp
        route, shared, routed = mlp.route, mlp._shared, mlp._routed

        def mlp_route(hidden):
            routing = route(hidden)
            put(f"{index}.router_idx", routing.indices, torch.int64)
            put(f"{index}.router_scores", routing.scores)
            return routing

        def mlp_shared(flat):
            out = shared(flat)
            put(f"{index}.shared", out)
            return out

        def mlp_routed(flat, routing, **kwargs):
            out = routed(flat, routing, **kwargs)
            put(f"{index}.routed", out)
            return out

        self._patch(mlp, "route", mlp_route)
        self._patch(mlp, "_shared", mlp_shared)
        self._patch(mlp, "_routed", mlp_routed)

    # ------------------------------------------------------------ the device (eager decode, one row per call)

    def install_device(self, model) -> None:
        """Class-level wrappers dispatched by instance (the device modules may define __slots__): every decode step's
        component tensors are read back (``ttnn.to_torch`` per device) and recorded full width."""

        import ttnn

        from models.demos.blackhole.qwen38_flash_next.ttnn.final_mixer import Qwen38TTNNFinalMixer
        from models.demos.blackhole.qwen38_flash_next.ttnn.gr import Qwen38TTNNGatedResidual
        from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNDecoderLayer
        from models.demos.blackhole.qwen38_flash_next.ttnn.moe import Qwen38TTNNMoE

        put, want = self.put, self.want
        on = lambda: self.active  # noqa: E731  (readbacks only inside a recorded decode step)
        layer_of: dict[int, int] = {}
        gr_of: dict[int, tuple[int, str]] = {}
        moe_of: dict[int, int] = {}
        for index, layer in enumerate(model.layers):
            layer_of[id(layer)] = index
            gr_of[id(layer.attention_gr)] = (index, "attn")
            gr_of[id(layer.mlp_gr)] = (index, "mlp")
            moe_of[id(layer.mlp)] = index
        ple_layer = self.config.ple_checkpoint_layer

        def shards(tensor) -> list[torch.Tensor]:
            return [ttnn.to_torch(part).float() for part in ttnn.get_device_tensors(tensor)]

        def hidden(tensor) -> torch.Tensor:  # hidden-sharded on dim 3 -> [rows, full]
            parts = shards(tensor)
            full = torch.cat(parts, dim=-1)
            if full.shape[1] == self.config.residual_branches and full.ndim == 4:  # [1, 4, rows, 2560] residual
                return full.permute(0, 2, 1, 3).reshape(-1, full.shape[1] * full.shape[-1])
            return full.reshape(-1, full.shape[-1])

        def replicated(tensor) -> torch.Tensor:
            part = ttnn.to_torch(ttnn.get_device_tensors(tensor)[0])
            return part.reshape(-1, part.shape[-1])

        def partial_sum(tensor) -> torch.Tensor:
            parts = shards(tensor)
            return sum(parts).reshape(-1, parts[0].shape[-1])

        decode = Qwen38TTNNDecoderLayer.forward_decode_generic

        def layer_decode(self_, residual_sharded, state, **kwargs):
            index = layer_of.get(id(self_))
            if on() and index in (0, ple_layer) and want(f"{index}.res_pre"):
                put(f"{index}.res_pre", hidden(residual_sharded))
            output = decode(self_, residual_sharded, state, **kwargs)
            if on() and index is not None and want(f"{index}.res_out"):
                put(f"{index}.res_out", hidden(output))
            return output

        self._patch(Qwen38TTNNDecoderLayer, "forward_decode_generic", layer_decode)

        gr_read, gr_write = Qwen38TTNNGatedResidual.read, Qwen38TTNNGatedResidual.write

        def read(self_, residual):
            key = gr_of.get(id(self_)) if on() else None
            if key is not None:
                residual_key = f"{key[0]}.{'res_in' if key[1] == 'attn' else 'res_mid'}"
                if want(residual_key):
                    put(residual_key, hidden(residual))
            block, state = gr_read(self_, residual)
            if key is not None:
                if want(f"{key[0]}.{key[1]}_in"):
                    put(f"{key[0]}.{key[1]}_in", hidden(block))
                if want(f"{key[0]}.inj_{key[1]}"):
                    put(f"{key[0]}.inj_{key[1]}", replicated(state.injection).float())
            return block, state

        def write(self_, block_output, state):
            key = gr_of.get(id(self_)) if on() else None
            if key is not None and want(f"{key[0]}.{key[1]}_out"):
                put(f"{key[0]}.{key[1]}_out", hidden(block_output))
            return gr_write(self_, block_output, state)

        self._patch(Qwen38TTNNGatedResidual, "read", read)
        self._patch(Qwen38TTNNGatedResidual, "write", write)

        route, shared_partial = Qwen38TTNNMoE._route, Qwen38TTNNMoE._shared_partial
        routed_partial, host_sum = Qwen38TTNNMoE._routed_partial, Qwen38TTNNMoE._host_routed_sum

        def moe_route(self_, full_hidden, **kwargs):
            routing = route(self_, full_hidden, **kwargs)
            index = moe_of.get(id(self_)) if on() else None
            if index is not None and want(f"{index}.router_idx"):
                put(f"{index}.router_idx", replicated(routing.indices).to(torch.int64) & 0xFFFF, torch.int64)
                put(f"{index}.router_scores", replicated(routing.scores).float())
            return routing

        def moe_shared(self_, hidden_sharded, full_hidden, hidden_tiles=None):
            out = shared_partial(self_, hidden_sharded, full_hidden, hidden_tiles)
            index = moe_of.get(id(self_)) if on() else None
            if index is not None and want(f"{index}.shared"):
                if hasattr(out, "partial"):  # fused shared expert (TP4): partial x sigmoid
                    put(f"{index}.shared", partial_sum(out.partial) * replicated(out.sigmoid).float()[..., :1])
                else:
                    put(f"{index}.shared", partial_sum(out))
            return out

        def moe_routed(self_, full_hidden, routing, packed_w0_w1, packed_w2, **kwargs):
            out = routed_partial(self_, full_hidden, routing, packed_w0_w1, packed_w2, **kwargs)
            index = moe_of.get(id(self_)) if on() else None
            if index is not None and want(f"{index}.routed"):
                put(f"{index}.routed", partial_sum(out))
            return out

        def moe_host_sum(self_, readback, experts):
            out = host_sum(self_, readback, experts)
            index = moe_of.get(id(self_)) if on() else None
            if index is not None and want(f"{index}.routed"):
                put(f"{index}.routed", torch.as_tensor(out).float())
            return out

        self._patch(Qwen38TTNNMoE, "_route", moe_route)
        self._patch(Qwen38TTNNMoE, "_shared_partial", moe_shared)
        self._patch(Qwen38TTNNMoE, "_routed_partial", moe_routed)
        self._patch(Qwen38TTNNMoE, "_host_routed_sum", moe_host_sum)

        mixer_call = Qwen38TTNNFinalMixer.__call__

        def mixer(self_, residual):
            out = mixer_call(self_, residual)
            if on() and want("final.hidden"):
                put("final.hidden", hidden(out))
            return out

        self._patch(Qwen38TTNNFinalMixer, "__call__", mixer)


class OracleRoutingCapture:
    """The oracle's routing at the positions from ``first`` on: per layer the MoE input (``mlp_in``), the full router
    logits (``router_logits``, fp32), the selected experts and their weights. ``start`` is the absolute position of the
    next forward's first row (the oracle runs in chunks)."""

    def __init__(self, oracle_model, layers: int, first: int):
        self.first = first
        self.start = 0
        self.parts: dict[str, list[torch.Tensor]] = {}
        self.positions: list[int] = []
        self._restore: list[Callable[[], None]] = []
        for index in range(layers):
            mlp = oracle_model.layer(index).mlp
            route = mlp.route

            def mlp_route(hidden, _route=route, _index=index):
                routing = _route(hidden)
                flat = hidden.reshape(-1, hidden.shape[-1])
                skip = max(0, self.first - self.start)
                if skip < flat.shape[0]:
                    if _index == 0:
                        self.positions.extend(range(self.start + skip, self.start + flat.shape[0]))
                    for field, value, dtype in (
                        ("mlp_in", flat, torch.float32),
                        ("router_logits", routing.logits, torch.float32),
                        ("router_idx", routing.indices, torch.int64),
                        ("router_scores", routing.scores, torch.float32),
                    ):
                        rows = value.reshape(flat.shape[0], -1)[skip:]
                        self.parts.setdefault(f"{_index}.{field}", []).append(rows.detach().to(dtype).clone())
                return routing

            mlp.route = mlp_route
            self._restore.append(lambda _mlp=mlp: _mlp.__dict__.pop("route", None))

    def uninstall(self) -> None:
        for restore in self._restore:
            restore()
        self._restore.clear()

    def save(self, path: Path, *, meta: dict[str, Any]) -> None:
        tensors = {key: torch.cat(parts) for key, parts in self.parts.items()}
        torch.save({"meta": {**meta, "positions": self.positions}, "tensors": tensors}, path)


def load_capture(path: str | Path) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    p = Path(path)
    if p.is_dir():
        p = p / "capture.pt"
    value = torch.load(p)
    return value["meta"], value["tensors"]


# ---------------------------------------------------------------- device (hardware)


FIX_SETS = {
    # the numerics fixes' runtime gates (module constants read at every call), for A/B passes on one chain
    "main": {"ple": False},
    "ple": {"ple": True},
    # the streamed prefill's padded remainder pass (U8) off / on: the chain's prefill runner's pass costs
    "pad-off": {"ple": True, "pad": False},
    "pad-on": {"ple": True, "pad": True},
}


# id(runner) -> (runner, its pass costs at the first fix set): the entry holds its runner (``is`` on lookup), so a
# later runner at a freed runner's id never gets the old one's costs.
_DEFAULT_PASS_COSTS: dict[int, tuple[Any, Any]] = {}


def apply_fix_set(name: str, chain=None) -> None:
    """Set this process's numerics-fix gates (``ple.PER_BRANCH_NORM_GAMMA``): ``main`` = the behavior before the
    fixes; ``pad-off`` / ``pad-on`` turn the streamed prefill's padded remainder pass off / on (the chain's prefill
    runner's ``pass_costs``). A measurement knob of this tool, not a serving option."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import ple

    gates = FIX_SETS[name]
    ple.PER_BRANCH_NORM_GAMMA = gates["ple"]
    pad = gates.get("pad")
    runner = getattr(chain, "prefill_runner", None)
    if pad is not None:
        if runner is None or not hasattr(runner, "pass_costs"):
            raise SystemExit(f"fix set {name} needs the streamed prefill (--streamed)")
        entry = _DEFAULT_PASS_COSTS.get(id(runner))
        if entry is None or entry[0] is not runner:
            entry = _DEFAULT_PASS_COSTS[id(runner)] = (runner, runner.pass_costs)
        default = entry[1]
        if pad and default is None:
            raise SystemExit("the chain's streamed prefill has no pass costs (padding disabled at open)")
        runner.pass_costs = default if pad else None
    _log("fix_set", name=name, **gates)


def device_greedy(session, prompt: str, max_tokens: int) -> dict[str, Any]:
    """Greedy generation on the chain: the prompt prefilled (chunked, as the server does), then the device's own argmax
    fed back one forced step at a time until an EOS or ``max_tokens``. Per generated position the device's top-5 logits
    (its margin at a divergence from the oracle). The forced steps are the routing capture's steps."""

    from models.demos.blackhole.qwen38_flash_next.chat import EOS_TOKEN_IDS
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import RESIDUE_CLASSES

    prompt_ids, _ = forced_tokens(prompt, 0)
    last = len(prompt_ids) - 1
    started = time.monotonic()
    rows = session.teacher_force(prompt_ids, positions=[last], prefill_mode="chunked", full_logits=True)
    prefill_seconds = time.monotonic() - started
    token = int(rows.rows[last][0])
    top = {last: torch.topk(rows.full_logits[last].float().reshape(-1), 5)}
    generated = [token]
    decode_started = time.monotonic()
    with session.chain.loop_guard():
        while len(generated) < max_tokens and token not in EOS_TOKEN_IDS:
            session._forced_step(token)
            position = len(session.committed) - 1
            token = int(session.chain.read_token_row())
            top[position] = torch.topk(
                session.sampling.read_full_logits(position % RESIDUE_CLASSES).float().reshape(-1), 5
            )
            generated.append(token)
    decode_seconds = time.monotonic() - decode_started
    session.row_unconsumed = True
    session.row_token = None
    return {
        "prompt": prompt,
        "prompt_tokens": len(prompt_ids),
        "tokens": prompt_ids + generated,
        "generated": generated,
        "top5_values": {p: v.values for p, v in top.items()},
        "top5_ids": {p: v.indices for p, v in top.items()},
        "prefill_seconds": round(prefill_seconds, 2),
        "decode_seconds": round(decode_seconds, 2),
    }


def run_device(args: argparse.Namespace) -> None:
    """The chat chain as ``qwen38_hybrid_validate.py device`` opens it (eager decode, CPU-offloaded layers), then the
    forced tokens teacher-forced one decode step each with the component capture on: ``capture.pt`` + ``logits.pt``
    (position -> fp32 logits) + ``meta.json``. ``--from-prompt-end``: the prompt prefilled first (chunked: the streamed
    slab path with ``--streamed``), only the last prompt token and the continuation captured."""

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint
    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate
    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
    from models.demos.blackhole.qwen38_flash_next.tools.live_decode_construction import prepare_live_decode
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import (
        Qwen38ChatSession,
        construct_chain,
        hybrid_slab_rows,
        open_partition_b_mesh,
        resolve_route,
        streamed_prefill_wanted,
    )
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

    if TP_SIZE == 4:
        raise SystemExit("the device capture runs the hybrid TP1 / TP2 chain: set QWEN38_TP=1 or 2")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tokens, prompt_len = forced_tokens(args.prompt, args.continuation)
    started = time.monotonic()
    profile_name = f"p150-x2-tp{TP_SIZE}"
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    identity = runtime_admission.checkout_identity()
    caches = CACHE_ROOT / "caches" / f"c{args.allocated_context}-{profile_name}"
    for path in (caches / "components", caches / "model-io", CACHE_ROOT / "caches" / "bf4-experts"):
        path.mkdir(parents=True, exist_ok=True)
    prepared = prepare_live_decode(
        checkpoint_root=CHECKPOINT,
        component_cache_root=caches / "components",
        routed_bf4_scratch_root=CACHE_ROOT / "caches" / "bf4-experts",
        model_io_cache_root=caches / "model-io",
        tt_metal_sha=identity["tt_metal_sha"],
        runtime_extension=Path(identity["extension"]),
        runtime_sha256=identity["extension_sha256"],
        allocated_context=args.allocated_context,
        physical_ids=profile.route,
        marker=lambda phase: _log("phase", phase=phase),
    )
    template = Qwen38OfficialChatTemplate(CHECKPOINT)
    streamed = args.streamed and streamed_prefill_wanted()
    mesh, _topology = open_partition_b_mesh(lambda phase: None, profile, command_queues=2 if streamed else 1)
    chain = None
    try:
        chain = construct_chain(
            prepared,
            mesh,
            marker=lambda phase: _log("phase", phase=phase),
            chunked_prefill=True,
            sampling=True,
            long_chunks=streamed,
            slab_rows=(hybrid_slab_rows() or None) if streamed else None,
            streamed_prefill_cq=1 if streamed else None,
        )
        _log("chain_open", seconds=round(time.monotonic() - started, 1), residency=chain.expert_residency)
        session = Qwen38ChatSession(chain, template, prefill_mode="chunked")
        config = Qwen38Checkpoint(CHECKPOINT).config
        set_mode = bool(args.prompts or args.greedy_prompts or args.prefill_timing)
        if set_mode:
            fields = ROUTING_FIELDS if args.capture_routing else None
            capture = ComponentCapture(config, fields=fields) if args.capture_routing else None
        else:
            capture = ComponentCapture(config) if not args.no_capture else None
        if capture is not None:
            capture.install_device(chain.built_target.model)
            capture.install_session(session)

        def save_routing(path: Path, meta: dict[str, Any]) -> None:
            if capture is not None:
                capture.save(path, meta=meta)
                capture.reset()

        if set_mode:  # an evaluation set: logits only, one directory per prompt (per fix set)
            for fixes in args.fix_sets or [None]:
                set_out = out if fixes is None else out / fixes
                if fixes is not None:
                    apply_fix_set(fixes, chain)
                for prompt in args.prompts or []:
                    set_tokens, set_prompt_len = forced_tokens(prompt, args.continuation)
                    set_first = set_prompt_len - 1 if args.from_prompt_end else 0
                    prompt_started = time.monotonic()
                    if capture is not None:
                        capture.reset()
                    rows = session.teacher_force(
                        set_tokens,
                        positions=list(range(set_first, len(set_tokens))),
                        prefill_mode="chunked" if args.from_prompt_end else "teacher_forced",
                        full_logits=True,
                    )
                    (set_out / prompt).mkdir(parents=True, exist_ok=True)
                    torch.save(
                        {int(p): row.float() for p, row in rows.full_logits.items()}, set_out / prompt / "logits.pt"
                    )
                    save_routing(set_out / prompt / "routing.pt", {"prompt": prompt, "tokens": set_tokens})
                    stats = getattr(chain.prefill_runner, "last_stats", None)
                    _log(
                        "prompt_done",
                        fixes=fixes,
                        prompt=prompt,
                        plan=None if stats is None else stats.summary().get("pass_rows"),
                        positions=len(rows.full_logits),
                        seconds=round(time.monotonic() - prompt_started, 1),
                    )
                for prompt in args.greedy_prompts or []:
                    greedy_out = set_out / "greedy" / prompt
                    greedy_out.mkdir(parents=True, exist_ok=True)
                    if capture is not None:
                        capture.reset()
                    record = device_greedy(session, prompt, args.greedy_tokens)
                    torch.save(record, greedy_out / "greedy.pt")
                    save_routing(greedy_out / "routing.pt", {"prompt": prompt, "tokens": record["tokens"]})
                    _log(
                        "greedy_done",
                        fixes=fixes,
                        prompt=prompt,
                        generated=len(record["generated"]),
                        prefill_seconds=record["prefill_seconds"],
                        decode_seconds=record["decode_seconds"],
                    )
                timings = []
                for prompt in args.prefill_timing or []:
                    tokens_t, prompt_len_t = forced_tokens(prompt, 0)
                    saved_fields = None if capture is None else capture.fields
                    if capture is not None:
                        capture.fields = frozenset()  # no readbacks inside the timed prefill
                    try:
                        for repeat in range(args.prefill_repeats):
                            timed_started = time.monotonic()
                            session.teacher_force(
                                tokens_t, positions=[prompt_len_t - 1], prefill_mode="chunked", full_logits=False
                            )
                            seconds = round(time.monotonic() - timed_started, 2)
                            timings.append(
                                {"prompt": prompt, "tokens": prompt_len_t, "repeat": repeat, "seconds": seconds}
                            )
                            _log("prefill_timing", fixes=fixes, prompt=prompt, tokens=prompt_len_t, seconds=seconds)
                    finally:
                        if capture is not None:
                            capture.fields = saved_fields
                            capture.reset()
                if timings:
                    set_out.mkdir(parents=True, exist_ok=True)
                    (set_out / "prefill.json").write_text(json.dumps(timings, indent=1))
            meta = {
                "kind": "device-set",
                "tp": TP_SIZE,
                "prompts": args.prompts,
                "greedy_prompts": args.greedy_prompts,
                "greedy_tokens": args.greedy_tokens,
                "continuation": args.continuation,
                "from_prompt_end": args.from_prompt_end,
                "streamed": streamed,
                "residency": chain.expert_residency,
                "env": {k: v for k, v in os.environ.items() if k.startswith("QWEN38_")},
            }
            (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
            return
        first = prompt_len - 1 if args.from_prompt_end else 0
        tf_started = time.monotonic()
        try:
            rows = session.teacher_force(
                tokens,
                positions=list(range(first, len(tokens))),
                prefill_mode="chunked" if args.from_prompt_end else "teacher_forced",
                full_logits=True,
            )
        finally:
            if capture is not None:
                capture.uninstall()
        seconds = round(time.monotonic() - tf_started, 1)
        _log("teacher_forced_done", seconds=seconds, positions=len(rows.full_logits))
        torch.save({int(p): row.float() for p, row in rows.full_logits.items()}, out / "logits.pt")
        meta = {
            "kind": "device",
            "tp": TP_SIZE,
            "prompt": args.prompt,
            "prompt_tokens": prompt_len,
            "tokens": tokens,
            "from_prompt_end": args.from_prompt_end,
            "streamed": streamed,
            "residency": chain.expert_residency,
            "env": {k: v for k, v in os.environ.items() if k.startswith("QWEN38_")},
            "teacher_forced_seconds": seconds,
        }
        if capture is not None:
            capture.save(out / "capture.pt", meta=meta)
            meta["positions"] = capture.positions
        (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    finally:
        if chain is not None:
            try:
                chain.close()
            except BaseException as error:  # noqa: BLE001
                _log("chain_close_failed", error=repr(error))
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    _log("device_done", seconds=round(time.monotonic() - started, 1))


# ---------------------------------------------------------------- replay (CPU): local errors and attribution


COMPONENTS = (
    "gr_attn_read", "attn", "gr_attn_write", "gr_mlp_read", "router", "shared", "routed",
    "moe", "gr_mlp_write", "ple",
)  # fmt: skip


class Replay:
    """The fp32 oracle's components run on a device capture's own inputs (``local`` errors), and the oracle run with
    those local errors added back one component at a time (``inject``: the logits KL each component costs)."""

    def __init__(self, capture_path: str, *, threads: int, cpu_threads: int):
        from models.demos.blackhole.qwen38_flash_next.tt.moe import Qwen38MoERouting

        self.meta, self.dev = load_capture(capture_path)
        self.tokens = self.meta["tokens"]
        self.positions = list(self.meta["positions"])
        self.full_sequence = self.positions == list(range(len(self.positions)))
        self.oracle = Oracle("fp32", threads=threads, cpu_threads=cpu_threads)
        self.config = self.oracle.config
        self.Routing = Qwen38MoERouting
        self.residency = self.meta.get("residency") or {}
        n = len(self.positions)
        self.input_ids = torch.tensor([self.tokens[: n if self.full_sequence else len(self.tokens)]], dtype=torch.long)

    def d(self, layer, field) -> torch.Tensor:
        return self.dev[f"{layer}.{field}"].float()

    def _rope_and_mask(self, length: int):
        config = self.config
        width = config.qsa_rope_dim
        inverse = 1.0 / (config.rope_theta ** (torch.arange(0, width, 2, dtype=torch.float32) / width))
        frequencies = torch.outer(torch.arange(length, dtype=torch.float32), inverse)
        embedding = torch.cat((frequencies, frequencies), dim=-1).unsqueeze(0)
        visible = torch.arange(length).view(1, length) <= torch.arange(length).view(length, 1)
        mask = torch.where(visible, 0.0, torch.finfo(torch.float32).min).view(1, 1, length, length)
        return (embedding.cos(), embedding.sin()), mask

    def attention(self, layer_index: int, block_rows: torch.Tensor) -> torch.Tensor:
        """The fp32 oracle's GDN / QSA over a whole sequence of block inputs ``[S, 2560]`` from position 0."""

        from models.demos.blackhole.qwen38_flash_next.tt.gdn import Qwen38GDN

        layer = self.oracle.oracle.layer(layer_index)
        with torch.no_grad():
            if isinstance(layer.attention, Qwen38GDN):
                return layer.attention.forward(block_rows[None], None)[0][0]
            rope, mask = self._rope_and_mask(block_rows.shape[0])
            return layer.attention.forward(block_rows[None], rope, mask, state=None)[0][0]

    def routed(self, layer_index: int, hidden: torch.Tensor, indices: torch.Tensor, scores: torch.Tensor):
        layer = self.oracle.oracle.layer(layer_index)
        routing = self.Routing(None, scores.float(), indices.long())
        return layer.mlp._routed(hidden.float(), routing)

    def local_errors(self, layer_index: int) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        """Per component: the fp32 oracle on the device's input vs the device's output. Errors of residual writes are
        relative to the update (the residual change), not the residual. Returns (metrics, additive error tensors)."""

        from models.demos.blackhole.qwen38_flash_next.tt.gr import Qwen38GatedResidual, Qwen38GatedResidualState

        layer = self.oracle.oracle.layer(layer_index)
        d = lambda field: self.d(layer_index, field)  # noqa: E731
        metrics: dict[str, Any] = {}
        errors: dict[str, torch.Tensor] = {}

        def record(name: str, actual: torch.Tensor, reference: torch.Tensor, base: torch.Tensor | None = None):
            delta = actual - reference
            denominator = reference - base if base is not None else reference
            per_row = delta.double().norm(dim=-1) / denominator.double().norm(dim=-1).clamp_min(1e-30)
            metrics[name] = {
                "rel": float(delta.double().norm() / denominator.double().norm().clamp_min(1e-30)),
                "rel_max": float(per_row.max()),
                "worst_position": self.positions[int(per_row.argmax())],
            }
            errors[name] = delta

        with torch.no_grad():
            if layer_index == self.config.ple_checkpoint_layer and self.full_sequence:
                ple_delta, _ = layer.ple.forward(d("res_pre")[None], self.input_ids, None)
                record("ple", d("res_in") - d("res_pre"), ple_delta[0])
            block, state = layer.attention_gr.read(d("res_in")[None])
            record("gr_attn_read", d("attn_in"), block[0])
            if self.full_sequence:
                record("attn", d("attn_out"), self.attention(layer_index, d("attn_in")))
            mid = Qwen38GatedResidual.write(
                d("attn_out")[None], Qwen38GatedResidualState(d("res_in")[None], state.injection.float())
            )[0]
            record("gr_attn_write", d("res_mid"), mid, base=d("res_in"))
            block, state = layer.mlp_gr.read(d("res_mid")[None])
            record("gr_mlp_read", d("mlp_in"), block[0])
            hidden = d("mlp_in")
            routing = layer.mlp.route(hidden)
            device_idx = self.dev[f"{layer_index}.router_idx"].long()
            same = [set(a.tolist()) == set(b.tolist()) for a, b in zip(device_idx, routing.indices)]
            swaps = [len(set(a.tolist()) - set(b.tolist())) for a, b in zip(device_idx, routing.indices)]
            routed_device_routing = self.routed(layer_index, hidden, device_idx, d("router_scores"))
            routed_oracle_routing = self.routed(layer_index, hidden, routing.indices, routing.scores)
            # the routed sum's change from the device's own top-k choice (the router's local error, as an output error)
            record("router", routed_device_routing, routed_oracle_routing)
            metrics["router"].update(
                {
                    "rows_differing": sum(not s for s in same),
                    "experts_swapped": sum(swaps),
                    "rows": len(same),
                    "positions_differing": [p for p, s in zip(self.positions, same) if not s][:12],
                }
            )
            # score precision where the expert sets agree: device bf16 scores vs fp32 oracle scores, aligned by expert
            score_err = []
            for row, ok in enumerate(same):
                if ok:
                    order_d = torch.argsort(device_idx[row])
                    order_o = torch.argsort(routing.indices[row])
                    score_err.append(
                        float((d("router_scores")[row][order_d] - routing.scores[row].float()[order_o]).abs().max())
                    )
            metrics["router"]["score_abs_err_max"] = max(score_err) if score_err else None
            shared = layer.mlp._shared(hidden)
            record("shared", d("shared"), shared)
            record("routed", d("routed"), routed_device_routing)
            record("moe", d("mlp_out"), routed_oracle_routing + shared)
            out = Qwen38GatedResidual.write(
                d("mlp_out")[None], Qwen38GatedResidualState(d("res_mid")[None], state.injection.float())
            )[0]
            record("gr_mlp_write", d("res_out"), out, base=d("res_mid"))
            metrics["norms"] = {
                "res_out": float(d("res_out").double().norm(dim=-1).mean()),
                "attn_out": float(d("attn_out").double().norm(dim=-1).mean()),
                "mlp_out": float(d("mlp_out").double().norm(dim=-1).mean()),
                "routed": float(d("routed").double().norm(dim=-1).mean()),
                "shared": float(d("shared").double().norm(dim=-1).mean()),
            }
        return metrics, errors

    def final_errors(self) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
        metrics: dict[str, Any] = {}
        errors: dict[str, torch.Tensor] = {}
        with torch.no_grad():
            last = self.d(self.config.num_hidden_layers - 1, "res_out")
            hidden = self.oracle.oracle.final_mixer(last[None])[0]
            device_hidden = self.dev["final.hidden"].float()
            delta = device_hidden - hidden
            metrics["final_mixer"] = {"rel": rel_err(device_hidden, hidden)}
            errors["final_mixer"] = delta
            logits_path = self.meta.get("logits_path")
            if logits_path and Path(logits_path).exists():
                device_logits = load_logits(logits_path)
                ref = self.oracle.logits(device_hidden)
                actual = torch.stack([device_logits[p] for p in self.positions])[:, : ref.shape[-1]]
                metrics["lm_head"] = {
                    "rel": rel_err(actual, ref),
                    "kl_mean": sum(kl(r, a) for r, a in zip(ref, actual)) / len(self.positions),
                }
                errors["lm_head"] = actual - ref
        return metrics, errors

    def inject(self, errors: dict[tuple[int, str], torch.Tensor], final: dict[str, torch.Tensor]) -> torch.Tensor:
        """The fp32 oracle over the forced tokens with the given additive errors at their component outputs; returns
        the logits ``[S, V]``."""

        oracle = self.oracle
        restore: list[Callable[[], None]] = []

        def patch(owner, name, wrapper):
            had = name in owner.__dict__
            original = owner.__dict__.get(name)
            setattr(owner, name, wrapper)
            restore.append(lambda: setattr(owner, name, original) if had else delattr(owner, name))

        def add(value, key):
            error = errors.get(key)
            if error is None:
                return value
            return value + error.reshape(value.shape).to(value.dtype)

        for index in range(self.config.num_hidden_layers):
            layer = oracle.oracle.layer(index)
            for prefix, gr in (("attn", layer.attention_gr), ("mlp", layer.mlp_gr)):
                read, write = gr.read, gr.write

                def gr_read(residual, _read=read, _key=(index, f"gr_{prefix}_read")):
                    block, state = _read(residual)
                    return add(block, _key), state

                def gr_write(block_output, state, _write=write, _key=(index, f"gr_{prefix}_write")):
                    return add(_write(block_output, state), _key)

                patch(gr, "read", gr_read)
                patch(gr, "write", gr_write)
            attention_forward = layer.attention.forward

            def attention(*a, _f=attention_forward, _key=(index, "attn"), **k):
                result = _f(*a, **k)
                return (add(result[0], _key), *result[1:])

            patch(layer.attention, "forward", attention)
            mlp = layer.mlp
            shared, routed = mlp._shared, mlp._routed

            def mlp_shared(flat, _f=shared, _key=(index, "shared")):
                return add(_f(flat), _key)

            def mlp_routed(flat, routing, _f=routed, _index=index, **k):
                return add(add(_f(flat, routing, **k), (_index, "routed")), (_index, "router"))

            patch(mlp, "_shared", mlp_shared)
            patch(mlp, "_routed", mlp_routed)
            if layer.ple is not None:
                ple_forward = layer.ple.forward

                def ple(*a, _f=ple_forward, _key=(index, "ple"), **k):
                    output, state = _f(*a, **k)
                    return add(output, _key), state

                patch(layer.ple, "forward", ple)
        mixer = oracle.oracle.final_mixer

        def final_mixer(residual):
            value = mixer(residual)
            return value + final["final_mixer"].reshape(value.shape) if "final_mixer" in final else value

        patch(oracle.oracle, "final_mixer", final_mixer)
        try:
            hidden, _ = oracle.forward(self.tokens[: len(self.positions)])
            logits = oracle.logits(hidden)
            if "lm_head" in final:
                logits = logits + final["lm_head"][:, : logits.shape[-1]]
            return logits
        finally:
            for undo in reversed(restore):
                undo()


ATTRIBUTION_GROUPS = {
    "gr_read": ("gr_attn_read", "gr_mlp_read"),
    "gr_write": ("gr_attn_write", "gr_mlp_write"),
    "gdn": ("attn@gdn",),
    "qsa": ("attn@qsa",),
    "ple": ("ple",),
    "router": ("router",),
    "shared": ("shared",),
    "routed@resident": ("routed@resident",),
    "routed@offloaded": ("routed@offloaded",),
    "final_mixer": ("final_mixer",),
    "lm_head": ("lm_head",),
}


def run_replay(args: argparse.Namespace) -> dict[str, Any]:
    meta_path = Path(args.device)
    replay = Replay(args.device, threads=args.threads, cpu_threads=args.cpu_threads)
    replay.meta["logits_path"] = str(meta_path / "logits.pt") if meta_path.is_dir() else None
    config = replay.config
    resident = set(replay.residency.get("resident", []))
    report: dict[str, Any] = {"meta": {k: v for k, v in replay.meta.items() if k not in ("tokens",)}, "layers": {}}
    all_errors: dict[tuple[int, str], torch.Tensor] = {}
    oracle_tensors = load_capture(args.oracle_capture)[1] if args.oracle_capture else None
    for index in range(config.num_hidden_layers):
        metrics, errors = replay.local_errors(index)
        kind = "qsa" if config.layer_types[index] == "full_attention" else "gdn"
        metrics["kind"] = kind
        metrics["experts"] = "resident" if index in resident else "offloaded"
        if oracle_tensors is not None:
            rows = [replay.positions.index(p) for p in replay.positions]
            accumulated = {}
            for field in ("res_in", "attn_in", "attn_out", "mlp_in", "mlp_out", "res_out"):
                ref = oracle_tensors[f"{index}.{field}"].float()[replay.positions]
                accumulated[field] = rel_err(replay.d(index, field)[rows], ref)
            metrics["accumulated"] = accumulated
        report["layers"][index] = metrics
        for name, error in errors.items():
            all_errors[(index, name)] = error
        line = " ".join(
            f"{name}={metrics[name]['rel']:.2e}" for name in COMPONENTS if name in metrics and "rel" in metrics[name]
        )
        _log(
            "layer",
            layer=index,
            kind=kind,
            experts=metrics["experts"],
            router=metrics["router"]["rows_differing"],
            errors=line,
            accumulated=metrics.get("accumulated", {}).get("res_out"),
        )
    final_metrics, final_errors = replay.final_errors()
    report["final"] = final_metrics
    _log("final", **final_metrics)
    if args.inject and replay.full_sequence:
        clean = replay.inject({}, {})
        device_logits = load_logits(replay.meta["logits_path"]) if replay.meta.get("logits_path") else None
        attribution = {}

        def kl_against_clean(logits):
            return sum(kl(c, l) for c, l in zip(clean, logits)) / clean.shape[0]

        if device_logits is not None:
            actual = torch.stack([device_logits[p] for p in replay.positions])[:, : clean.shape[-1]]
            attribution["device (measured)"] = kl_against_clean(actual)
        for group, members in ATTRIBUTION_GROUPS.items():
            selected: dict[tuple[int, str], torch.Tensor] = {}
            for (index, name), error in all_errors.items():
                tags = {name}
                if name == "attn":
                    tags.add(f"attn@{report['layers'][index]['kind']}")
                if name == "routed":
                    tags.add(f"routed@{report['layers'][index]['experts']}")
                if tags & set(members):
                    selected[(index, name)] = error
            final = {k: v for k, v in final_errors.items() if k in members}
            if not selected and not final:
                continue
            attribution[group] = kl_against_clean(replay.inject(selected, final))
            _log("attribution", group=group, kl_mean=attribution[group])
        layer_components = {(i, n): e for (i, n), e in all_errors.items() if n not in ("moe",)}
        attribution["all (sum of local errors)"] = kl_against_clean(replay.inject(layer_components, final_errors))
        report["attribution_kl_mean"] = attribution
        _log("attribution", group="all", kl_mean=attribution["all (sum of local errors)"])
    print_table(report)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=1, default=str))
    return report


def print_table(report: dict[str, Any]) -> None:
    columns = ("gr_attn_read", "attn", "gr_attn_write", "gr_mlp_read", "shared", "routed", "router", "moe",
               "gr_mlp_write")  # fmt: skip
    header = (
        f"{'L':>2} {'kind':4} {'exp':4} " + " ".join(f"{c[:11]:>11}" for c in columns) + f" {'swap':>4} {'acc_res':>8}"
    )
    print(header)
    sums: dict[tuple[str, str], list[float]] = {}
    for index, metrics in sorted(report["layers"].items(), key=lambda kv: int(kv[0])):
        cells = []
        for column in columns:
            value = metrics.get(column, {}).get("rel")
            cells.append(f"{value:11.2e}" if value is not None else f"{'-':>11}")
            if value is not None:
                sums.setdefault((column, metrics["kind"]), []).append(value)
                sums.setdefault((column, metrics["experts"]), []).append(value)
        accumulated = metrics.get("accumulated", {}).get("res_out")
        print(
            f"{int(index):>2} {metrics['kind']:4} {metrics['experts'][:4]:4} "
            + " ".join(cells)
            + f" {metrics['router']['experts_swapped']:>4} "
            + (f"{accumulated:8.2e}" if accumulated is not None else f"{'-':>8}")
        )
    print("mean local relative error by layer kind / expert placement:")
    for (column, group), values in sorted(sums.items()):
        print(f"  {column:14} {group:10} {sum(values) / len(values):.3e} (n={len(values)})")
    if "final" in report:
        print("final:", json.dumps(report["final"]))
    if "attribution_kl_mean" in report:
        print("logits KL(oracle fp32 || oracle fp32 + local errors of one component group), mean over positions:")
        for group, value in report["attribution_kl_mean"].items():
            print(f"  {group:28} {value:.5f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    oracle = sub.add_parser("oracle")
    oracle.add_argument("--prompt", default="json")
    oracle.add_argument("--continuation", type=int, default=96, help="record tokens forced after the prompt")
    oracle.add_argument("--precision", choices=("bf16", "fp32"), default="fp32")
    oracle.add_argument("--chunk", type=int, default=4096, help="tokens per oracle forward (default: one forward)")
    oracle.add_argument("--capture", action="store_true", help="also save the per-layer component tensors")
    oracle.add_argument("--prompts", nargs="*", default=None, help="an evaluation set: <out>/<prompt>/logits.pt")
    oracle.add_argument("--from-prompt-end", action="store_true", help="(sets) logits from the last prompt position")
    oracle.add_argument("--capture-routing", action="store_true", help="(sets) also the routing: routing.pt")
    oracle.add_argument("--sequences", default=None, help="(sets) a device run's greedy generations, teacher-forced")
    oracle.add_argument(
        "--round-weights",
        nargs="*",
        choices=("gdn", "qsa", "shared", "lm_head", "final_mixer"),
        default=None,
        help="emulate the device's BFP8 dense weights of these modules",
    )
    oracle.add_argument("--out", required=True)
    oracle.add_argument("--threads", type=int, default=16, help="torch threads")
    oracle.add_argument("--cpu-threads", type=int, default=16, help="CPU BF4 kernel workers")
    logits = sub.add_parser("logits")
    logits.add_argument("--a", required=True, help="the reference set")
    logits.add_argument("--b", required=True)
    logits.add_argument("--split", type=int, default=None, help="first generated position (prompt length)")
    logits.add_argument("--rows", action="store_true")
    logits.add_argument("--base", default=None, help="paired statistics of b against this run")
    logits.add_argument("--out", default=None)
    device = sub.add_parser("device")
    device.add_argument("--prompt", default="json")
    device.add_argument("--continuation", type=int, default=96)
    device.add_argument("--out", required=True)
    device.add_argument("--from-prompt-end", action="store_true")
    device.add_argument("--streamed", action="store_true", help="the server's chain: streamed prefill + slab forms")
    device.add_argument("--no-capture", action="store_true", help="logits only")
    device.add_argument("--prompts", nargs="*", default=None, help="an evaluation set (logits only, one chain)")
    device.add_argument("--capture-routing", action="store_true", help="(sets) the routing capture: routing.pt")
    device.add_argument("--greedy-prompts", nargs="*", default=None, help="(sets) greedy generations of these prompts")
    device.add_argument("--greedy-tokens", type=int, default=128)
    device.add_argument("--prefill-timing", nargs="*", default=None, help="(sets) time these prompts' prefills")
    device.add_argument("--prefill-repeats", type=int, default=2)
    device.add_argument(
        "--fix-sets", nargs="*", choices=tuple(FIX_SETS), default=None, help="(sets) A/B passes: <out>/<fix set>/..."
    )
    device.add_argument("--allocated-context", type=int, default=32768)
    replay = sub.add_parser("replay")
    replay.add_argument("--device", required=True, help="a device capture directory")
    replay.add_argument("--oracle-capture", default=None, help="an oracle --capture run (accumulated errors)")
    replay.add_argument("--inject", action="store_true", help="logits KL attribution per component group")
    replay.add_argument("--out", default=None)
    replay.add_argument("--threads", type=int, default=16)
    replay.add_argument("--cpu-threads", type=int, default=16)
    args = parser.parse_args(argv)
    if args.command == "oracle":
        run_oracle(args)
    elif args.command == "logits":
        run_logits(args)
    elif args.command == "device":
        run_device(args)
    elif args.command == "replay":
        run_replay(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
