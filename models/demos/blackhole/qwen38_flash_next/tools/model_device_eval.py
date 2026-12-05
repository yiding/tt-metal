# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Bring-up and evaluation of the chat chain for the active model (``QWEN38_MODEL``) on the ``1 x QWEN38_TP`` cards.

One process opens the chain (the live construction, chunked prefill, the candidate row for full logits) and then runs
any of:

``--tf ORACLE_DIR``   teacher-forced full logits at the oracle's positions: for each ``ORACLE_DIR/<item>.pt`` (a CPU
                      oracle's ``{"positions", "targets", "logp"}``, e.g. the P1 harness's ``runs/<arm>/tf``) the token
                      sequence is the corpus item's ids then the targets, and the device's logits at those positions
                      are saved as ``tf/<item>.pt`` (bf16 ``[positions, V]``) for ``compare``.
``--greedy N``        greedy generation on the corpus prompts (chunked prefill, then the device argmax fed back one
                      decode step at a time) for at most N tokens or EOS: ``greedy.jsonl``.
``--prefill LENGTHS`` chunked prefill timings on prompts cut from the corpus' longest text item.
``--decode-steps N``  decode speed: N forced steps after a short prefill, timed.
``--tf-split name:N`` (with ``--tf``) the item's first N tokens prefilled as one stretch, then its oracle positions >= N
                      forced (``tf-split/<name>@<N>.pt``): the long prefill path against the oracle.
``--streamed``        the server's TP2 chain (layer-major streamed prefill, slab forms, 128-row chunks).

Every phase of the open and every run logs the mesh allocator's DRAM view (``memory.jsonl``): bytes allocated per bank
at each chain-open marker, and the free / largest-contiguous bytes.

    QWEN38_MODEL=<key> QWEN38_TP=2 python -m models.demos.blackhole.qwen38_flash_next.tools.model_device_eval \\
        --out DIR --corpus corpus.json [--tf runs/fp32-bf4/tf] [--greedy 256] [--prefill 512,2048,4096]

``compare`` (CPU) scores a run's ``tf`` logits against the oracle: per item and pooled KL(oracle || device), top-1
agreement and the teacher token's log-prob delta.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch

PACKAGE = "models.demos.blackhole.qwen38_flash_next"


def _log(stream, event: str, **values: Any) -> None:
    record = {"t": round(time.time(), 3), "event": event, **values}
    line = json.dumps(record, default=str)
    print(line, flush=True)
    if stream is not None:
        stream.write(line + "\n")
        stream.flush()


def _corpus(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(Path(path).read_text())
    items = data["items"] if isinstance(data, dict) else data
    return {item["id"]: item for item in items}


def forced_sequence(item: dict[str, Any], oracle: dict[str, Any]) -> tuple[list[int], list[int]]:
    """The token sequence whose logits at ``oracle["positions"]`` predict ``oracle["targets"]``: the item's ids, then
    each target that lies past them (the teacher continuation)."""

    ids = [int(t) for t in item["ids"]]
    positions = [int(p) for p in oracle["positions"]]
    targets = [int(t) for t in oracle["targets"]]
    tokens = list(ids)
    for position, target in zip(positions, targets):
        if position + 1 < len(tokens):
            if tokens[position + 1] != target:
                raise ValueError(
                    f"{item['id']}: target at {position + 1} is {target}, the sequence has {tokens[position + 1]}"
                )
        elif position + 1 == len(tokens):
            tokens.append(target)
        else:
            raise ValueError(f"{item['id']}: position {position} skips past the sequence ({len(tokens)})")
    return tokens[: positions[-1] + 1], positions


# ---------------------------------------------------------------- device


def run_device(args: argparse.Namespace) -> int:
    import ttnn

    from models.demos.blackhole.qwen38_flash_next.chat import EOS_TOKEN_IDS
    from models.demos.blackhole.qwen38_flash_next.config import DIMS
    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
    from models.demos.blackhole.qwen38_flash_next.tools.live_decode_construction import prepare_live_decode
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_build import cache_layout
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import (
        RESIDUE_CLASSES,
        Qwen38ChatSession,
        construct_chain,
        open_partition_b_mesh,
        resolve_route,
    )
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "events.jsonl", "a")
    memory = open(out / "memory.jsonl", "a")
    started = time.monotonic()
    checkpoint = Path(args.checkpoint or os.environ["QWEN38_CHECKPOINT"])
    corpus = _corpus(args.corpus) if args.corpus else {}
    profile_name = f"p150-x2-tp{TP_SIZE}"
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    identity = runtime_admission.checkout_identity()
    layout = cache_layout(Path(args.cache_root), f"c{args.allocated_context}-{profile_name}")
    for path in layout.values():
        path.mkdir(parents=True, exist_ok=True)
    _log(
        log,
        "start",
        model=DIMS.manifest.key,
        tp=TP_SIZE,
        argv=sys.argv[1:],
        load=os.getloadavg(),
        env={k: v for k, v in os.environ.items() if k.startswith("QWEN38_")},
        layout=layout,
    )
    mesh_box: dict[str, Any] = {}

    def view(phase: str) -> None:
        mesh = mesh_box.get("mesh")
        record: dict[str, Any] = {"phase": phase, "s": round(time.monotonic() - started, 1)}
        if mesh is not None:
            dram = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
            record.update(
                banks=int(dram.num_banks),
                allocated_per_bank=int(dram.total_bytes_allocated_per_bank),
                free_per_bank=int(dram.total_bytes_free_per_bank),
                largest_free_per_bank=int(dram.largest_contiguous_bytes_free_per_bank),
            )
        memory.write(json.dumps(record) + "\n")
        memory.flush()
        print(json.dumps({"event": "phase", **record}), flush=True)

    prepared = prepare_live_decode(
        checkpoint_root=checkpoint,
        component_cache_root=layout["component_cache_root"],
        routed_bf4_scratch_root=layout["routed_bf4_scratch_root"],
        model_io_cache_root=layout["model_io_cache_root"],
        tt_metal_sha=identity["tt_metal_sha"],
        runtime_extension=Path(identity["extension"]),
        runtime_sha256=identity["extension_sha256"],
        allocated_context=args.allocated_context,
        physical_ids=profile.route,
        marker=view,
    )
    # --streamed: the server's TP2 prefill (the layer-major streamed prefill on a second queue, the default slab forms,
    # the 128-row chunks); default: the 32-row chunk traces only
    mesh, _topology = open_partition_b_mesh(lambda phase: None, profile, command_queues=2 if args.streamed else 1)
    mesh_box["mesh"] = mesh
    view("mesh-open")
    chain = None
    try:
        if args.streamed:
            from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import hybrid_slab_rows

            chain = construct_chain(
                prepared,
                mesh,
                marker=view,
                chunked_prefill=True,
                sampling=True,
                long_chunks=True,
                slab_rows=hybrid_slab_rows() or None,
                streamed_prefill_cq=1,
                mtp=args.mtp,
            )
        else:
            chain = construct_chain(prepared, mesh, marker=view, chunked_prefill=True, sampling=True, mtp=args.mtp)
        view("chain-open")
        _log(log, "chain_open", seconds=round(time.monotonic() - started, 1), residency=chain.expert_residency)
        (out / "residency.json").write_text(json.dumps(chain.expert_residency, indent=1, default=str))
        session = Qwen38ChatSession(chain, None, prefill_mode="chunked", allocated_context=args.allocated_context)

        if args.tf:
            tf_out = out / "tf"
            tf_out.mkdir(exist_ok=True)
            names = args.items.split(",") if args.items else sorted(p.stem for p in Path(args.tf).glob("*.pt"))
            for name in names:
                if (tf_out / f"{name}.pt").exists():
                    continue
                oracle = torch.load(Path(args.tf) / f"{name}.pt", weights_only=False, map_location="cpu")
                tokens, positions = forced_sequence(corpus[name], oracle)
                del oracle
                item_started = time.monotonic()
                rows = session.teacher_force(tokens, positions=positions, prefill_mode="chunked", full_logits=True)
                logits = torch.stack([rows.full_logits[p].float().reshape(-1) for p in positions]).to(torch.bfloat16)
                argmax = [int(rows.rows[p][0]) for p in positions]
                torch.save({"positions": positions, "logits": logits, "argmax": argmax}, tf_out / f"{name}.pt")
                _log(
                    log,
                    "tf_done",
                    item=name,
                    tokens=len(tokens),
                    positions=len(positions),
                    chunks=rows.chunks,
                    forced=rows.forced_tokens,
                    seconds=round(time.monotonic() - item_started, 1),
                    gather_seconds=round(rows.full_logits_seconds, 1),
                    load=os.getloadavg(),
                )
            view("after-tf")

        if args.tf and args.tf_split:
            # name:N -- the item's first N tokens prefilled as one stretch (the streamed prefill from its cutoff), then
            # the oracle positions >= N teacher-forced; saved as <name>@<N>.pt with those positions only
            split_out = out / "tf-split"
            split_out.mkdir(exist_ok=True)
            for spec in args.tf_split.split(","):
                name, cut = spec.rsplit(":", 1)
                cut = int(cut)
                target = split_out / f"{name}@{cut}.pt"
                if target.exists():
                    continue
                oracle = torch.load(Path(args.tf) / f"{name}.pt", weights_only=False, map_location="cpu")
                tokens, positions = forced_sequence(corpus[name], oracle)
                del oracle
                kept = [p for p in positions if p >= cut]
                item_started = time.monotonic()
                rows = session.teacher_force(tokens, positions=kept, prefill_mode="chunked", full_logits=True)
                logits = torch.stack([rows.full_logits[p].float().reshape(-1) for p in kept]).to(torch.bfloat16)
                argmax = [int(rows.rows[p][0]) for p in kept]
                torch.save({"positions": kept, "logits": logits, "argmax": argmax}, target)
                stats = getattr(getattr(chain, "prefill_runner", None), "last_stats", None)
                _log(
                    log,
                    "tf_split_done",
                    item=name,
                    cut=cut,
                    positions=len(kept),
                    chunks=rows.chunks,
                    forced=rows.forced_tokens,
                    streamed=None if stats is None else stats.summary(),
                    seconds=round(time.monotonic() - item_started, 1),
                    load=os.getloadavg(),
                )
            view("after-tf-split")

        if args.long_split:
            long_out = out / "long-split"
            long_out.mkdir(exist_ok=True)
            for spec in args.long_split.split(","):
                path, cut, count = spec.rsplit(":", 2)
                cut, count = int(cut), int(count)
                target = long_out / f"{Path(path).stem}@{cut}.pt"
                if target.exists():
                    continue
                ids = [int(t) for t in json.loads(Path(path).read_text())][: cut + count]
                kept = list(range(cut, len(ids)))
                item_started = time.monotonic()
                rows = session.teacher_force(ids, positions=kept, prefill_mode="chunked", full_logits=True)
                logits = torch.stack([rows.full_logits[p].float().reshape(-1) for p in kept]).to(torch.bfloat16)
                argmax = [int(rows.rows[p][0]) for p in kept]
                torch.save({"positions": kept, "logits": logits, "argmax": argmax}, target)
                stats = getattr(getattr(chain, "prefill_runner", None), "last_stats", None)
                _log(
                    log,
                    "long_split_done",
                    doc=str(path),
                    cut=cut,
                    positions=len(kept),
                    chunks=rows.chunks,
                    forced=rows.forced_tokens,
                    streamed=None if stats is None else stats.summary(),
                    seconds=round(time.monotonic() - item_started, 1),
                    load=os.getloadavg(),
                )
            view("after-long-split")

        if args.greedy:
            done = set()
            greedy_path = out / "greedy.jsonl"
            if greedy_path.exists():
                done = {json.loads(line)["id"] for line in greedy_path.read_text().splitlines() if line.strip()}
            names = (
                args.greedy_items.split(",")
                if args.greedy_items
                else [key for key, item in corpus.items() if item.get("kind") == "prompt"]
            )
            for name in names:
                if name in done:
                    continue
                ids = [int(t) for t in corpus[name]["ids"]]
                last = len(ids) - 1
                item_started = time.monotonic()
                rows = session.teacher_force(ids, positions=[last], prefill_mode="chunked")
                prefill_seconds = time.monotonic() - item_started
                token = int(rows.rows[last][0])
                generated = [token]
                decode_started = time.monotonic()
                with session.chain.loop_guard():
                    while len(generated) < args.greedy and token not in EOS_TOKEN_IDS:
                        session._forced_step(token)
                        token = int(session.chain.read_token_row())
                        generated.append(token)
                decode_seconds = time.monotonic() - decode_started
                session.row_unconsumed = True
                session.row_token = None
                record = {
                    "id": name,
                    "n_prompt": len(ids),
                    "tokens": generated,
                    "prefill_seconds": round(prefill_seconds, 3),
                    "decode_seconds": round(decode_seconds, 3),
                    "decode_ms_per_token": round(1e3 * decode_seconds / max(1, len(generated) - 1), 2),
                    "load": os.getloadavg(),
                }
                with open(greedy_path, "a") as stream:
                    stream.write(json.dumps(record) + "\n")
                _log(log, "greedy_done", **{k: v for k, v in record.items() if k != "tokens"}, generated=len(generated))
            view("after-greedy")

        if args.complete:
            done = set()
            complete_path = out / "complete.jsonl"
            if complete_path.exists():
                done = {json.loads(line)["id"] for line in complete_path.read_text().splitlines() if line.strip()}
            names = (
                args.complete_items.split(",")
                if args.complete_items
                else [key for key, item in corpus.items() if item.get("part") == "acceptance"]
            )
            for name in names:
                if name in done:
                    continue
                ids = [int(t) for t in corpus[name]["ids"]]
                completion = session.complete(ids, args.complete, prefill_mode="chunked")
                record = {
                    "id": name,
                    "n_prompt": len(ids),
                    "tokens": list(completion.token_ids),
                    "finish": completion.finish_reason,
                    "prefill_seconds": round(completion.prefill_seconds, 3),
                    "decode_seconds": round(completion.decode_seconds, 3),
                    "tokens_per_second": completion.tokens_per_second,
                    "reset": completion.reset,
                    "prefix_reused": completion.prefix_reused,
                    "mtp": completion.mtp,
                    "load": os.getloadavg(),
                }
                with open(complete_path, "a") as stream:
                    stream.write(json.dumps(record, default=str) + "\n")
                _log(log, "complete_done", **{k: v for k, v in record.items() if k not in ("tokens", "mtp")})
            view("after-complete")

        if args.prefill:
            source = max((item for item in corpus.values()), key=lambda item: len(item["ids"]))
            ids = [int(t) for t in source["ids"]]
            for length in (int(v) for v in args.prefill.split(",")):
                if length > len(ids):
                    _log(log, "prefill_skipped", length=length, available=len(ids))
                    continue
                for repeat in range(args.repeats):
                    timed = time.monotonic()
                    rows = session.teacher_force(ids[:length], positions=[length - 1], prefill_mode="chunked")
                    seconds = time.monotonic() - timed
                    _log(
                        log,
                        "prefill",
                        source=source["id"],
                        length=length,
                        repeat=repeat,
                        seconds=round(seconds, 3),
                        tokens_per_second=round(length / seconds, 1),
                        chunks=rows.chunks,
                        forced=rows.forced_tokens,
                        load=os.getloadavg(),
                    )
            view("after-prefill")

        if args.decode_steps:
            source = max((item for item in corpus.values()), key=lambda item: len(item["ids"]))
            ids = [int(t) for t in source["ids"]][: args.decode_prompt]
            for repeat in range(args.repeats):
                session.teacher_force(ids, positions=[len(ids) - 1], prefill_mode="chunked")
                token = int(session.chain.read_token_row())
                with session.chain.loop_guard():
                    session._forced_step(token)
                    token = int(session.chain.read_token_row())
                    timed = time.monotonic()
                    for _ in range(args.decode_steps):
                        session._forced_step(token)
                        token = int(session.chain.read_token_row())
                    seconds = time.monotonic() - timed
                session.row_unconsumed = True
                session.row_token = None
                _log(
                    log,
                    "decode",
                    prompt=len(ids),
                    steps=args.decode_steps,
                    repeat=repeat,
                    ms_per_token=round(1e3 * seconds / args.decode_steps, 2),
                    tokens_per_second=round(args.decode_steps / seconds, 2),
                    load=os.getloadavg(),
                )
            view("after-decode")
        _ = RESIDUE_CLASSES
    finally:
        if chain is not None:
            try:
                chain.close()
            except BaseException as error:  # noqa: BLE001
                _log(log, "chain_close_failed", error=repr(error))
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    _log(log, "done", seconds=round(time.monotonic() - started, 1))
    return 0


# ---------------------------------------------------------------- compare (CPU)


def run_compare(args: argparse.Namespace) -> int:
    device_dir, oracle_dir = Path(args.device), Path(args.oracle)
    rows, pooled = [], {"kl": [], "top1": [], "dlogp": []}
    for path in sorted(device_dir.glob("*.pt")):
        device = torch.load(path, weights_only=False)
        oracle = torch.load(oracle_dir / (path.stem.split("@")[0] + ".pt"), weights_only=False)
        oracle_positions = [int(p) for p in oracle["positions"]]
        # a split item (<name>@<N>) holds a subset of the oracle positions
        index_of = {p: i for i, p in enumerate(oracle_positions)}
        if any(int(p) not in index_of for p in device["positions"]):
            raise SystemExit(f"{path.stem}: positions differ")
        keep = torch.tensor([index_of[int(p)] for p in device["positions"]])
        targets = torch.tensor([int(t) for t in oracle["targets"]])[keep]
        lp_oracle = oracle["logp"].float()[keep]
        lp_device = torch.log_softmax(device["logits"].float(), dim=-1)
        kl = (lp_oracle.exp() * (lp_oracle - lp_device)).sum(-1)
        top1 = (lp_oracle.argmax(-1) == lp_device.argmax(-1)).float()
        index = torch.arange(len(targets))
        dlogp = lp_device[index, targets] - lp_oracle[index, targets]
        rows.append(
            {
                "item": path.stem,
                "positions": len(targets),
                "kl_mean": float(kl.mean()),
                "kl_median": float(kl.median()),
                "kl_p99": float(kl.quantile(0.99)),
                "kl_max": float(kl.max()),
                "top1": float(top1.mean()),
                "dlogp_mean": float(dlogp.mean()),
            }
        )
        pooled["kl"].append(kl)
        pooled["top1"].append(top1)
        pooled["dlogp"].append(dlogp)
    kl = torch.cat(pooled["kl"])
    summary = {
        "items": len(rows),
        "positions": int(kl.numel()),
        "kl_mean": float(kl.mean()),
        "kl_median": float(kl.median()),
        "kl_geomean": float(kl.clamp_min(1e-12).log().mean().exp()),
        "kl_p99": float(kl.quantile(0.99)),
        "kl_max": float(kl.max()),
        "top1": float(torch.cat(pooled["top1"]).mean()),
        "dlogp_mean": float(torch.cat(pooled["dlogp"]).mean()),
    }
    result = {"summary": summary, "items": rows}
    text = json.dumps(result, indent=1)
    if args.output:
        Path(args.output).write_text(text)
    print(json.dumps(summary, indent=1))
    for row in rows:
        print(
            f"{row['item']:40s} n={row['positions']:5d} KL mean {row['kl_mean']:.4f} med {row['kl_median']:.5f} "
            f"p99 {row['kl_p99']:.3f} max {row['kl_max']:.3f} top1 {row['top1']:.3f} dlogp {row['dlogp_mean']:+.4f}"
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    device = sub.add_parser("device")
    device.add_argument("--out", required=True)
    device.add_argument("--checkpoint", default=None)
    device.add_argument("--cache-root", default=os.environ.get("QWEN38_CACHE_ROOT", "/data/models/qwen38-cache"))
    device.add_argument("--allocated-context", type=int, default=32768)
    device.add_argument("--corpus", default=None)
    device.add_argument("--tf", default=None, help="oracle directory of <item>.pt teacher-forced logprobs")
    device.add_argument("--items", default="", help="comma list of corpus items for --tf (default: every oracle file)")
    device.add_argument("--tf-split", default="", help="name:N,... items prefilled through N, then forced (--tf)")
    device.add_argument(
        "--long-split",
        default="",
        help="DOC.json:CUT:N,...: a JSON token-id list prefilled through CUT, then N positions forced; logits saved "
        "under long-split/ (no oracle: for device-vs-device checks of prompts longer than the corpus)",
    )
    device.add_argument("--streamed", action="store_true", help="the server's TP2 chain: streamed prefill, slabs")
    device.add_argument("--greedy", type=int, default=0)
    device.add_argument("--greedy-items", default="")
    device.add_argument("--prefill", default="", help="comma list of prompt lengths to time")
    device.add_argument("--repeats", type=int, default=2)
    device.add_argument("--decode-steps", type=int, default=0)
    device.add_argument("--mtp", type=int, default=None, help="open the chain with MTP drafting at k drafts")
    device.add_argument("--complete", type=int, default=0, help="greedy session.complete (MTP when the chain has it)")
    device.add_argument("--complete-items", default="")
    device.add_argument("--decode-prompt", type=int, default=128)
    compare = sub.add_parser("compare")
    compare.add_argument("--device", required=True, help="a device run's tf directory")
    compare.add_argument("--oracle", required=True)
    compare.add_argument("--output", default=None)
    args = parser.parse_args(argv)
    return run_device(args) if args.command == "device" else run_compare(args)


if __name__ == "__main__":
    sys.exit(main())
