# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""A fixed sequence of requests on one session of the server's chain (U18): token streams to compare across builds.

Opens the chain the TP1 / TP2 server opens (``--sampling``, ``--mtp K`` with the split verify and the early PLE rows,
the streamed prefill on the second queue, the default slab forms, the 128-row chunks) and runs, back to back on one
``Qwen38ChatSession`` without resets except where named, requests that cross every per-request transition of the MTP
pass loop: a fresh prompt, multi-turn extensions (the prefix reused), a regenerate (the prompt-end snapshot
restored), the 1-row loop (``speculative=False``) between drafted requests, seeded sampled requests (twice, with the
same seed), an explicit reset, a natural stop, a streamed prompt. Each request's token ids, finish reason, prefix
reuse, position, timing and MTP counters go to ``sequence.json`` under ``--out``; ``compare A B`` checks two runs'
streams for equality (exit 1 on a difference).

Run under ``/data/tools/tt-hw`` with ``QWEN38_TP=1|2`` (``run-device.sh``'s environment).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

CHECKPOINT = Path(os.environ.get("QWEN38_CHECKPOINT", "/data/models/Qwen3.8-Flash-Next"))
CACHE_ROOT = Path(os.environ.get("QWEN38_CACHE_ROOT", "/data/models/qwen38-cache"))
ACCEPTANCE = Path(__file__).resolve().parent / "acceptance" / "greedy-prompts.jsonl"
# The comparison keys: what a build change must not move.
STREAM_KEYS = ("token_ids", "finish_reason", "prefix_reused", "reset", "restored", "position")


def _log(event: str, **values: Any) -> None:
    print(json.dumps({"t": round(time.time(), 3), "event": event, **values}, default=str), flush=True)


def acceptance_records() -> dict[str, dict[str, Any]]:
    return {
        record["prompt"]: record
        for record in (json.loads(line) for line in ACCEPTANCE.read_text(encoding="utf-8").splitlines() if line)
    }


def run(args: argparse.Namespace) -> None:
    from models.demos.blackhole.qwen38_flash_next.chat import EOS_TOKEN_IDS, Qwen38OfficialChatTemplate
    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
    from models.demos.blackhole.qwen38_flash_next.tools.live_decode_construction import prepare_live_decode
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import (
        Qwen38ChatSession,
        construct_chain,
        hybrid_slab_rows,
        open_partition_b_mesh,
        resolve_route,
    )
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_sampling import Qwen38SamplingRequest
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
    from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import Qwen38SamplingParameters

    if TP_SIZE == 4:
        raise SystemExit("the session sequence runs the TP1 / TP2 chain: set QWEN38_TP=1 or 2")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "tp": TP_SIZE,
        "k": args.mtp,
        "load_at_start": os.getloadavg(),
        "env": {k: v for k, v in os.environ.items() if k.startswith(("QWEN38_", "TT_METAL_"))},
        "requests": [],
    }

    def save() -> None:
        (out / "sequence.json").write_text(json.dumps(report, indent=1, default=str))

    started = time.monotonic()
    profile_name = f"p150-x2-tp{TP_SIZE}"
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    identity = runtime_admission.checkout_identity()
    caches = CACHE_ROOT / "caches" / f"c{args.allocated_context}-{profile_name}"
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
    mesh, _topology = open_partition_b_mesh(lambda phase: None, profile, command_queues=2)
    chain = None
    records = acceptance_records()
    try:
        mtp = args.mtp or None
        chain = construct_chain(
            prepared,
            mesh,
            marker=lambda phase: _log("phase", phase=phase),
            chunked_prefill=True,
            sampling=True,
            long_chunks=True,
            slab_rows=hybrid_slab_rows() or None,
            mtp=mtp,
            device_sampler=mtp is None,
            mtp_sampled=mtp is not None,
            mtp_ple_early=mtp is not None,
            streamed_prefill_cq=1,
        )
        report["startup_seconds"] = round(time.monotonic() - started, 1)
        report["residency"] = {
            key: (chain.expert_residency or {}).get(key) for key in ("resident", "offloaded", "decode_segments")
        }
        save()
        session = Qwen38ChatSession(chain, template, prefill_mode="chunked")

        def prompt_of(name: str) -> list[int]:
            return [int(token) for token in records[name]["prompt_token_ids"]]

        def turn(text: str) -> list[int]:
            # a follow-up user turn after the assistant's reply: the template's tokens of the turn alone
            text = f"<|im_end|>\n<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"
            return [int(t) for t in template.tokenizer.encode(text, add_special_tokens=False)]

        def request(label: str, tokens: list[int], max_tokens: int, **kwargs) -> list[int]:
            stop_ids = kwargs.pop("stop_ids", ())
            sampling = kwargs.pop("sampling", None)
            load = os.getloadavg()
            wall = time.perf_counter_ns()
            completion = session.complete(tokens, max_tokens, stop_ids=stop_ids, sampling=sampling, **kwargs)
            wall_ms = (time.perf_counter_ns() - wall) / 1e6
            entry = {
                "label": label,
                "prompt_tokens": len(tokens),
                "token_ids": list(completion.token_ids),
                "finish_reason": completion.finish_reason,
                "prefix_reused": completion.prefix_reused,
                "reset": completion.reset,
                "restored": completion.restored,
                "position": completion.position,
                "ttft_ms": round(completion.ttft_seconds * 1e3, 2),
                "wall_ms": round(wall_ms, 2),
                "ms_per_token": (
                    None if not completion.tokens_per_second else round(1000 / completion.tokens_per_second, 3)
                ),
                "mtp": completion.mtp,
                "load": load,
            }
            report["requests"].append(entry)
            _log(
                "request",
                **{k: entry[k] for k in ("label", "prompt_tokens", "finish_reason", "prefix_reused", "position")},
                tokens=len(entry["token_ids"]),
                wall_ms=entry["wall_ms"],
                text=template.tokenizer.decode(entry["token_ids"])[:80],
            )
            save()
            return tokens + list(completion.token_ids)

        def sampled(seed: int) -> Any:
            return Qwen38SamplingRequest(
                Qwen38SamplingParameters(temperature=0.7, top_p=0.95, top_k=20, presence_penalty=0.0, seed=seed)
            )

        eos = EOS_TOKEN_IDS  # a natural stop
        session.reset()
        history = request("json fresh", prompt_of("json"), 96)
        history = request("json turn 2", history + turn("Now give the same as YAML."), 64)
        before_regenerate = history
        regenerate = before_regenerate[: -len(report["requests"][-1]["token_ids"])]
        request("json turn 2 regenerate (snapshot)", regenerate, 64)
        history = request("json turn 3 one-row", before_regenerate + turn("Shorter, please."), 40, speculative=False)
        history = request("json turn 4 drafted", history + turn("And as a bullet list?"), 48)
        history = request("json turn 5 stop", history + turn("Thanks. Reply with one word."), 96, stop_ids=eos)
        history = request(
            "json turn 6 sampled", history + turn("Write one sentence about it."), 40, sampling=sampled(7)
        )
        session.reset()
        request("chat after reset", prompt_of("chat"), 96)
        request("code fresh (reset by mismatch)", prompt_of("code"), 64)
        request("story sampled a", prompt_of("story"), 48, sampling=sampled(1234))
        request("story sampled b (same seed, prefix regenerate)", prompt_of("story"), 48, sampling=sampled(1234))
        request("math one-row", prompt_of("math"), 32, speculative=False)
        request("math drafted (regenerate)", prompt_of("math"), 32)
        document = prompt_of("document")
        long_prompt = (document * (args.long_rows // len(document) + 1))[: args.long_rows]
        history = request("long streamed", long_prompt, 48)
        request("long turn 2", history + turn("Summarize it in one line."), 48)
        report["seconds"] = round(time.monotonic() - started, 1)
        report["load_at_end"] = os.getloadavg()
        save()
    finally:
        if chain is not None:
            chain.close()
        import ttnn

        ttnn.close_mesh_device(mesh)


def compare(a: Path, b: Path) -> int:
    first = json.loads((a / "sequence.json").read_text())["requests"]
    second = json.loads((b / "sequence.json").read_text())["requests"]
    differences = []
    if len(first) != len(second):
        differences.append(f"{len(first)} vs {len(second)} requests")
    for x, y in zip(first, second):
        for key in STREAM_KEYS:
            if x.get(key) != y.get(key):
                differences.append(f"{x['label']}: {key} differs")
    for x, y in zip(first, second):
        print(
            f"{x['label']:<48} tokens {len(x['token_ids']):>3} {x['finish_reason']:<7} "
            f"wall {x['wall_ms']:>8.1f} vs {y['wall_ms']:>8.1f} ms  ttft {x['ttft_ms']:>7.1f} vs {y['ttft_ms']:>7.1f}"
        )
    print("identical" if not differences else "\n".join(differences))
    return 1 if differences else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    device = sub.add_parser("device")
    device.add_argument("--out", required=True)
    device.add_argument("--mtp", type=int, default=4, help="0: the non-MTP server chain; K: --mtp K")
    device.add_argument("--long-rows", type=int, default=1000)
    device.add_argument("--allocated-context", type=int, default=32768)
    compare_parser = sub.add_parser("compare")
    compare_parser.add_argument("a")
    compare_parser.add_argument("b")
    args = parser.parse_args(argv)
    if args.command == "compare":
        return compare(Path(args.a), Path(args.b))
    run(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
