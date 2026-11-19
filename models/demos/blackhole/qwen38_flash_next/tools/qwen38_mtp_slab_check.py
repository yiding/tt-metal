# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The MTP layer's rows of a streamed-prefill slab, whole-slab form vs 128-row slices, on hardware (U10).

Opens the chat chain as the TP1 / TP2 server does with MTP (``--mtp 4``, sampling with the split verify, streamed
prefill with its slab forms, segmented decode traces). With ``QWEN38_MTP_WHOLE_SLAB=1`` (default) the chain holds the
128-row twin's whole-slab MTP states; this tool switches a prompt between the two forms on the same chain by hiding
them (``slices``: the U6 form, 128-row slices; ``whole``: one pass of the MTP layer per slab).

For every ``--lengths`` prompt (the ``document`` record repeated, as the bench and the TP2 profile) and every
``--repeats`` round (round 0 compiles the slices form: program-cache misses are allowed after the open, so round 0
is a warm round, not a timing) it runs ``slices`` then ``whole`` (greedy, MTP drafting, ``--steps`` tokens) and records TTFT,
the prefill's per-layer host enqueue (layer 48: the MTP layer), tokens per pass and the generated tokens. Right after
each prefill's hand-off it reads the MTP layer's decode state (QSA packed KV cache, compressed index cache, staging and
raw-key ring, every device) and compares the two forms: bitwise per tensor, and where they differ, the first
differing row against the prompt end. Writes ``mtp_slab.json`` under ``--out``. Run under ``/data/tools/tt-hw`` with
``QWEN38_TP=1|2``.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import torch

CHECKPOINT = Path(os.environ.get("QWEN38_CHECKPOINT", "/data/models/Qwen3.8-Flash-Next"))
CACHE_ROOT = Path(os.environ.get("QWEN38_CACHE_ROOT", "/data/models/qwen38-cache"))
ACCEPTANCE = Path(__file__).resolve().parent / "acceptance" / "greedy-prompts.jsonl"
STATE_TENSORS = ("packed_kv_cache", "compressed_index_cache", "kv_staging", "raw_key_ring")


def _log(event: str, **values: Any) -> None:
    print(json.dumps({"t": round(time.time(), 3), "event": event, **values}, default=str), flush=True)


def document_prompt(length: int) -> list[int]:
    for line in ACCEPTANCE.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["prompt"] == "document":
            document = [int(token) for token in record["prompt_token_ids"]]
            return (document * (length // len(document) + 1))[:length]
    raise SystemExit("no document record")


def compare_states(a: dict[str, list[torch.Tensor]], b: dict[str, list[torch.Tensor]], prefilled: int) -> dict:
    """Per tensor: bitwise equal on every device, else the differing elements, max |diff| and the first differing row
    (dim -2) against the prompt end (packed KV: row = position; compressed index: row = block of 4 positions)."""

    result = {}
    for name in STATE_TENSORS:
        entry: dict[str, Any] = {"equal": True, "devices": len(a[name])}
        for device, (x, y) in enumerate(zip(a[name], b[name])):
            if x.shape != y.shape:
                entry.update(equal=False, shape_mismatch=[list(x.shape), list(y.shape)])
                continue
            same = torch.equal(x.view(torch.int16) if x.dtype == torch.bfloat16 else x,
                               y.view(torch.int16) if y.dtype == torch.bfloat16 else y)
            if same:
                continue
            entry["equal"] = False
            diff = (x.float() - y.float()).abs()
            rows = (diff.reshape(-1, diff.shape[-2], diff.shape[-1]) > 0).any(dim=-1).any(dim=0).nonzero().flatten()
            entry.setdefault("per_device", []).append(
                {
                    "device": device,
                    "differing": int((diff > 0).sum()),
                    "max_abs": float(diff.max()),
                    "first_row": int(rows[0]) if rows.numel() else None,
                    "last_row": int(rows[-1]) if rows.numel() else None,
                    "rows": int(rows.numel()),
                }
            )
        result[name] = entry
    result["prefilled"] = prefilled
    return result


def run(args: argparse.Namespace) -> None:
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate
    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
    from models.demos.blackhole.qwen38_flash_next.tools.live_decode_construction import prepare_live_decode
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import (
        Qwen38ChatSession,
        construct_chain,
        hybrid_slab_rows,
        open_partition_b_mesh,
        resolve_route,
    )
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

    if TP_SIZE == 4:
        raise SystemExit("the whole-slab MTP form serves the TP1 / TP2 streamed prefill: set QWEN38_TP=1 or 2")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "tp": TP_SIZE,
        "args": vars(args),
        "load_at_start": os.getloadavg(),
        "env": {k: v for k, v in os.environ.items() if k.startswith("QWEN38_")},
        "runs": [],
        "comparisons": [],
    }

    def save() -> None:
        (out / "mtp_slab.json").write_text(json.dumps(report, indent=1, default=str))

    def marker(phase: str) -> None:
        _log("phase", phase=phase)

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
        marker=marker,
    )
    template = Qwen38OfficialChatTemplate(CHECKPOINT)
    mesh, _topology = open_partition_b_mesh(marker, profile, command_queues=2)
    chain = None
    try:
        open_started = time.monotonic()
        chain = construct_chain(
            prepared,
            mesh,
            marker=marker,
            chunked_prefill=True,
            sampling=True,
            long_chunks=True,
            slab_rows=hybrid_slab_rows() or None,
            mtp=args.mtp,
            mtp_sampled=True,
            streamed_prefill_cq=1,
        )
        # The chain's open warms the form it holds (whole slabs); the slices form compiles on its first prompt, so
        # program-cache misses are allowed here and round 0 of every length is the warm round (not a timing).
        mesh.set_program_cache_misses_allowed(True)
        chain.misses_forbidden = False
        long_mtp = chain.mtp.long_chunk_extension
        whole_states = dict(long_mtp.slab_layer_states)
        report["startup"] = {
            "construct_and_open_seconds": round(time.monotonic() - open_started, 1),
            "resident": len(chain.expert_residency["resident"]),
            "residency": chain.expert_residency,
            "whole_slab_rows": sorted(whole_states),
            "mtp_dram_bytes_per_bank": dict(chain.mtp.dram_bytes_per_bank),
        }
        _log("chain_open", **{k: v for k, v in report["startup"].items() if k != "residency"})
        save()
        session = Qwen38ChatSession(chain, template, prefill_mode="chunked")
        generic = chain.mtp.alignment.generic_state.attention
        snapshots: list[dict[str, list[torch.Tensor]]] = []
        extension = chain.mtp.chunk_extension
        finish = extension.finish_chunk

        def finish_and_snapshot(model, *, prefilled: int) -> None:
            finish(model, prefilled=prefilled)
            ttnn.synchronize_device(mesh)
            snapshots.append(
                {
                    name: [ttnn.to_torch(t) for t in ttnn.get_device_tensors(getattr(generic, name))]
                    for name in STATE_TENSORS
                }
            )
            snapshots[-1]["_prefilled"] = prefilled  # type: ignore[assignment]

        object.__setattr__(extension, "finish_chunk", finish_and_snapshot)

        tracked = getattr(chain, "streamed_prefill_tracked", False)

        def complete(prompt: list[int], form: str, warm: bool = False) -> tuple[dict[str, Any], dict]:
            # a warm round compiles inside the streamed prefill: the tracked scope (the untracked one refuses the
            # program allocations a compile leaves)
            chain.streamed_prefill_tracked = True if warm else tracked
            long_mtp.slab_layer_states.clear()
            if form == "whole":
                long_mtp.slab_layer_states.update(whole_states)
            snapshots.clear()
            session.reset()
            completion = session.complete(
                prompt, args.steps, stop_ids=(), prefill_mode="chunked", speculative=True
            )
            stats = getattr(chain.prefill_runner, "last_stats", None)
            entry = {
                "form": form,
                "prompt_tokens": len(prompt),
                "ttft_seconds": round(completion.ttft_seconds, 3),
                "prefill_seconds": round(completion.prefill_seconds, 3),
                "tokens_per_pass": None if completion.mtp is None else completion.mtp.get("tokens_per_pass"),
                "token_ids": completion.token_ids,
                "load": os.getloadavg(),
            }
            if stats is not None:
                entry["streamed"] = stats.summary()
                mtp_layer = [t for t in stats.layers if t.layer_index == 48]
                entry["mtp_layer_enqueue_ms"] = round(sum(t.enqueue_ms for t in mtp_layer), 1)
                entry["backbone_enqueue_ms"] = round(sum(t.enqueue_ms for t in stats.layers if t.layer_index != 48), 1)
            _log("complete", **{k: v for k, v in entry.items() if k not in ("token_ids", "streamed")})
            snapshot = snapshots[-1] if snapshots else None
            return entry, snapshot

        long_mtp.slab_layer_states.clear()
        for length in args.lengths:
            prompt = document_prompt(length)
            for round_index in range(args.repeats):
                pair = {}
                for form in ("slices", "whole"):
                    entry, snapshot = complete(prompt, form, warm=round_index == 0)
                    entry["round"] = round_index
                    report["runs"].append(entry)
                    pair[form] = (entry, snapshot)
                    save()
                if round_index == 0 and pair["slices"][1] is not None and pair["whole"][1] is not None:
                    prefilled = int(pair["whole"][1]["_prefilled"])
                    comparison = compare_states(pair["slices"][1], pair["whole"][1], prefilled)
                    comparison["length"] = length
                    comparison["tokens_equal"] = pair["slices"][0]["token_ids"] == pair["whole"][0]["token_ids"]
                    comparison["tokens_per_pass"] = [pair[f][0]["tokens_per_pass"] for f in ("slices", "whole")]
                    report["comparisons"].append(comparison)
                    _log("compare", **comparison)
                    save()
        long_mtp.slab_layer_states.update(whole_states)
    finally:
        if chain is not None:
            try:
                if chain.mtp is not None and chain.mtp.long_chunk_extension is not None:
                    chain.mtp.long_chunk_extension.slab_layer_states.update(whole_states)
                chain.close()
            except BaseException as error:  # noqa: BLE001
                _log("chain_close_failed", error=repr(error))
                report["close_error"] = repr(error)
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        report["total_seconds"] = round(time.monotonic() - started, 1)
        report["load_at_end"] = os.getloadavg()
        save()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mtp", type=int, default=4, choices=(3, 4, 5))
    parser.add_argument("--lengths", type=int, nargs="+", default=[1000, 4096, 8192])
    parser.add_argument("--repeats", type=int, default=3, help="round 0 warms both forms")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--allocated-context", type=int, default=32768)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
