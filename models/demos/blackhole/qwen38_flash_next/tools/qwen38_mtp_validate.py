# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""MTP drafting on the hybrid (TP1 / TP2) chain, end to end on hardware (U6).

Opens the chat chain as the server does with ``--mtp K`` (the segmented decode traces and the MTP pass loop's
segmented bodies, or with ``QWEN38_HYBRID_DECODE=eager`` the eager bodies; CPU-offloaded experts, the MTP layer's MoE in
the residency map, optionally the streamed prefill with its slab forms) and runs, on one chain:

``greedy``   the acceptance record's prompt, ``--steps`` greedy tokens through the MTP pass loop, and the same request
             on the 1-row loop (``speculative=False``): the two streams, their first divergence, the oracle's
             (``--oracle DIR``, ``qwen38_hybrid_validate oracle``) stream and its top-2 margin at any divergence, the
             tokens per pass, ms / token of both loops and the eager bodies' host time;
``records``  the same comparison (MTP vs 1-row, and vs the record) for every acceptance record named by ``--records``;
``sampled``  a seeded sampled request through the MTP pass loop (needs ``--sampled``: the split verify; with
             ``--device-accept`` the device-decided form, ``fused/mtp_accept``), twice: the two streams must be equal;
             its tokens per pass;
``long``     a ``--long-rows``-token prompt (the ``document`` record repeated) prefilled (streamed past 512 rows: the
             MTP layer's rows as the 49th layer, slabs included), then ``--long-steps`` greedy MTP tokens and the same
             on the 1-row loop: the tokens per pass shows that the MTP layer consumed the prompt.

``--mtp 0`` opens the same chain without MTP (its residency, the 1-row loop only): the non-MTP baseline of the same
requests. Writes ``mtp.json`` under ``--out``. Run under ``/data/tools/tt-hw`` with ``QWEN38_TP=1|2`` (``run-device.sh``'s
environment).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

CHECKPOINT = Path(os.environ.get("QWEN38_CHECKPOINT", "/data/models/Qwen3.8-Flash-Next"))
CACHE_ROOT = Path(os.environ.get("QWEN38_CACHE_ROOT", "/data/models/qwen38-cache"))
ACCEPTANCE = Path(__file__).resolve().parent / "acceptance" / "greedy-prompts.jsonl"


def _log(event: str, **values: Any) -> None:
    print(json.dumps({"t": round(time.time(), 3), "event": event, **values}, default=str), flush=True)


def acceptance_records() -> dict[str, dict[str, Any]]:
    return {
        record["prompt"]: record
        for record in (json.loads(line) for line in ACCEPTANCE.read_text(encoding="utf-8").splitlines() if line)
    }


def first_divergence(a: list[int], b: list[int]) -> int | None:
    for index, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return index
    return None if len(a) == len(b) else min(len(a), len(b))


def oracle_margin(oracle: dict[str, Any] | None, index: int | None) -> dict[str, Any] | None:
    if oracle is None or index is None or index >= len(oracle["steps"]):
        return None
    step = oracle["steps"][index]
    return {"step": index, "margin": round(step["margin"], 4), "top2": step["top5_ids"][:2]}


def run(args: argparse.Namespace) -> None:
    import ttnn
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
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_sampling import Qwen38SamplingRequest
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
    from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import Qwen38SamplingParameters

    if TP_SIZE == 4:
        raise SystemExit("the MTP hybrid validation runs the TP1 / TP2 chain: set QWEN38_TP=1 or 2")
    if args.device_accept and not args.sampled:
        raise SystemExit("--device-accept needs --sampled (the device decides the split verify's pass)")
    if args.device_accept:
        os.environ["QWEN38_MTP_DEVICE_ACCEPT"] = "1"  # the chain builds its device acceptance under the switch
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "tp": TP_SIZE,
        "k": args.mtp,
        "load_at_start": os.getloadavg(),
        "env": {k: v for k, v in os.environ.items() if k.startswith("QWEN38_")},
    }

    def save() -> None:
        (out / "mtp.json").write_text(json.dumps(report, indent=1, default=str))

    def marker(phase: str) -> None:
        _log("phase", phase=phase)

    started = time.monotonic()
    profile_name = f"p150-x2-tp{TP_SIZE}"
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    identity = runtime_admission.checkout_identity()
    label = f"c{args.allocated_context}-{profile_name}"
    caches = CACHE_ROOT / "caches" / label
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
    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate

    template = Qwen38OfficialChatTemplate(CHECKPOINT)
    streamed = args.streamed and streamed_prefill_wanted()
    mesh, _topology = open_partition_b_mesh(marker, profile, command_queues=2 if streamed else 1)
    chain = None
    records = acceptance_records()
    oracle_root = Path(args.oracle_root)
    try:
        open_started = time.monotonic()
        chain = construct_chain(
            prepared,
            mesh,
            marker=marker,
            chunked_prefill=True,
            sampling=args.sampled,
            long_chunks=True,
            slab_rows=(hybrid_slab_rows() or None) if streamed else None,
            mtp=args.mtp or None,
            mtp_sampled=args.sampled and bool(args.mtp),
            mtp_device_accept=args.device_accept and bool(args.mtp),
            streamed_prefill_cq=1 if streamed else None,
        )
        if args.prefill_profile and getattr(chain, "prefill_runner", None) is not None:
            # the same streamer, synchronized around every layer: each layer's device time (slower overall)
            from models.demos.blackhole.qwen38_flash_next.ttnn.streamed_prefill import streamed_prefill_runner

            runner = chain.prefill_runner
            chain.prefill_runner = streamed_prefill_runner(runner.streamer, profile=True, min_rows=runner.min_rows)
        report["startup"] = {
            "construct_and_open_seconds": round(time.monotonic() - open_started, 1),
            "chain_open_seconds": round(chain.open_seconds, 1),
            "streamed_warm": chain.streamed_warm,
        }
        report["residency"] = chain.expert_residency
        report["mtp_admission"] = None if chain.mtp is None else chain.mtp.admission
        report["decode"] = "segmented-traces" if chain.segmented else "eager"
        report["mtp_traces"] = {
            "dram_bytes_per_bank": None if chain.mtp is None else dict(chain.mtp.trace_dram_bytes_per_bank),
            "capture_ms": None if chain.mtp is None else dict(chain.mtp.capture_ms),
            "decode_trace_dram_bytes_per_bank": chain.decode_trace_dram_bytes_per_bank,
            "chunk_trace_dram_bytes_per_bank": chain.chunk_trace_dram_bytes_per_bank,
        }
        _log("mtp_traces", decode=report["decode"], **report["mtp_traces"])
        # which GDN rows form the verify takes: the fold (gdn_rows_scan's prefix states attached), the wrap or the chain
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_scan

        gdn_rows = (
            []
            if chain.mtp is None
            else [layer.attention for layer in chain.mtp.verify.layers if hasattr(layer.attention, "scan_buffers")]
        )
        report["verify_gdn_rows"] = {
            "layers": len(gdn_rows),
            "fold": sum(gdn_rows_scan.buffers_of(rows) is not None for rows in gdn_rows),
            "wrap": sum(getattr(rows, "wrap_buffers", None) is not None for rows in gdn_rows),
        }
        _log("verify_gdn_rows", **report["verify_gdn_rows"])
        _log("chain_open", **report["startup"], resident=len(chain.expert_residency["resident"]))
        save()
        session = Qwen38ChatSession(chain, template, prefill_mode="chunked")
        experts = chain.construction.builder.expert_streamer
        bodies = None if chain.mtp is None else chain.mtp.eager_bodies
        replayer = chain.segment_replayer
        # the pass loop's host segments (verify / draft / commit launches, readbacks), summed over a request's passes
        pass_segments: dict[str, int] = {}
        if chain.mtp is not None:
            record_pass = chain.mtp.record

            def record(pass_record):
                for name, value in pass_record.segments_ns.items():
                    pass_segments[name] = pass_segments.get(name, 0) + value
                return record_pass(pass_record)

            chain.mtp.record = record
        # the CPU MoE per call by row count (1: decode steps and drafts; k + 1 = 5: the verify; 32 / 128: prefill), with
        # the distinct experts it reads per call (up to rows x 10)
        routed_by_rows: dict[int, list[int]] = {}
        if experts.routed is not None:
            routed_inner = experts.routed

            class RoutedByRows:
                counters = routed_inner.counters

                def __call__(self, layer, hidden, indices, scores, out=None):
                    started_ns = time.perf_counter_ns()
                    result = routed_inner(layer, hidden, indices, scores, out=out)
                    elapsed = time.perf_counter_ns() - started_ns
                    entry = routed_by_rows.setdefault(int(hidden.shape[0]), [0, 0, 0])
                    entry[0] += 1
                    entry[1] += elapsed
                    entry[2] += int(indices.reshape(-1).unique().numel())
                    return result

                def packed(self, layer, bits, rows, out, during=None):
                    from models.demos.blackhole.qwen38_flash_next.ttnn.hybrid import (
                        packed_host_routed,
                        readback_expert_ids,
                    )

                    started_ns = time.perf_counter_ns()
                    result = packed_host_routed(routed_inner, layer, bits, rows, out, during=during)
                    elapsed = time.perf_counter_ns() - started_ns
                    entry = routed_by_rows.setdefault(int(rows), [0, 0, 0])
                    entry[0] += 1
                    entry[1] += elapsed
                    entry[2] += int(readback_expert_ids(bits, rows).reshape(-1).unique().numel())
                    return result

            experts.routed = RoutedByRows()

        def complete(prompt: list[int], steps: int, *, speculative: bool, sampling=None) -> dict[str, Any]:
            session.reset()
            if experts.routed is not None:
                experts.routed.counters.reset()
            before = None if bodies is None else dict(bodies.timings_ns)
            pass_segments.clear()
            routed_by_rows.clear()
            if replayer is not None:
                replayer.counters.reset()  # after the prefill below too: reset again once the first token is out
            completion = session.complete(
                prompt, steps, stop_ids=(), prefill_mode="chunked", speculative=speculative, sampling=sampling
            )
            tokens = len(completion.token_ids)
            entry = {
                "speculative": speculative,
                "token_ids": completion.token_ids,
                "prefill_seconds": round(completion.prefill_seconds, 3),
                "ttft_seconds": round(completion.ttft_seconds, 3),
                "decode_seconds": round(completion.decode_seconds, 3),
                "tokens_per_second": completion.tokens_per_second,
                "ms_per_token": None if not completion.tokens_per_second else 1000 / completion.tokens_per_second,
                "mtp": completion.mtp,
                "load": os.getloadavg(),
            }
            streamed_stats = getattr(getattr(chain, "prefill_runner", None), "last_stats", None)
            if streamed_stats is not None:  # the streamed prefill of this prompt (None below its threshold)
                entry["streamed_prefill"] = streamed_stats.summary()
                entry["streamed_prefill_layers"] = [  # per layer (48: the MTP layer): enqueue / upload / device ms
                    [t.layer_index, t.resident, round(t.enqueue_ms, 2), round(t.upload_ms, 2), t.device_ms]
                    for t in streamed_stats.layers
                ]
            if experts.routed is not None:
                entry["cpu_moe"] = experts.routed.counters.snapshot()
            if replayer is not None:
                # prefill included (chunk traces); the per-token figures divide by the decoded tokens
                entry["segments"] = replayer.counters.snapshot()
                entry["segments_per_token"] = {
                    name: round(value, 4) for name, value in replayer.counters.per(max(tokens, 1)).items()
                }
            if routed_by_rows:
                entry["cpu_moe_by_rows"] = {
                    rows: {
                        "calls": calls,
                        "ms_per_call": round(ns / 1e6 / calls, 4),
                        "distinct_experts_per_call": round(distinct / calls, 2),
                    }
                    for rows, (calls, ns, distinct) in sorted(routed_by_rows.items())
                }
            if speculative and pass_segments:
                passes = (completion.mtp or {}).get("passes") or 1
                entry["pass_segments_ms_per_pass"] = {
                    name: round(value / 1e6 / passes, 3) for name, value in sorted(pass_segments.items())
                }
            if bodies is not None and speculative:
                entry["eager_bodies_ms"] = {
                    name: round((bodies.timings_ns[name] - before[name]) / 1e6, 1) for name in bodies.timings_ns
                }
            _log(
                "complete",
                speculative=speculative,
                tokens=tokens,
                ms_per_token=entry["ms_per_token"],
                tokens_per_pass=None if completion.mtp is None else completion.mtp.get("tokens_per_pass"),
            )
            return entry

        def device_margin(prompt: list[int], one_row: list[int], mtp: list[int], index: int | None):
            """Where the MTP stream leaves the 1-row stream: the 1-row path's full logits there (teacher forced along
            the 1-row stream, the chain's own 1-row TAIL): its top-2 ids and margin, and whether the MTP token is the
            runner-up (a near-tie flipped by the verify rows' numerics)."""

            if index is None or index >= min(len(one_row), len(mtp)) or session.sampling is None:
                return None
            position = len(prompt) + index - 1
            rows = session.teacher_force(
                prompt + one_row[:index], positions=[position], prefill_mode="chunked", full_logits=True
            )
            logits = rows.full_logits[position].reshape(-1).float()
            values, ids = logits.topk(3)
            result = {
                "index": index,
                "top3": [int(i) for i in ids],
                "top3_logits": [round(float(v), 4) for v in values],
                "margin": round(float(values[0] - values[1]), 4),
                "one_row_token": one_row[index],
                "mtp_token": mtp[index],
                "mtp_is_runner_up": mtp[index] == int(ids[1]),
                "mtp_token_gap": round(float(values[0] - logits[mtp[index]]), 4),
            }
            _log("device_margin", **result)
            return result

        def compare(name: str, steps: int) -> dict[str, Any]:
            record = records[name]
            prompt = [int(token) for token in record["prompt_token_ids"]]
            oracle_path = oracle_root / f"oracle-{name}" / "oracle.json"
            oracle = json.loads(oracle_path.read_text()) if oracle_path.exists() else None
            if chain.mtp is None:  # the baseline: the 1-row loop only
                plain = complete(prompt, steps, speculative=False)
                reference = [int(t) for t in record["generated_token_ids"]][:steps]
                result = {
                    "mtp": None,
                    "one_row": plain,
                    "one_row_vs_record_first_divergence": first_divergence(plain["token_ids"], reference),
                }
                _log("compare", record=name, **{key: value for key, value in result.items() if key != "one_row"})
                return result
            drafted = complete(prompt, steps, speculative=True)
            plain = complete(prompt, steps, speculative=False)
            reference = [int(t) for t in record["generated_token_ids"]][:steps]
            divergence = first_divergence(drafted["token_ids"], plain["token_ids"])
            result = {
                "mtp": drafted,
                "one_row": plain,
                "mtp_vs_one_row_first_divergence": divergence,
                "device_margin_at_mtp_vs_one_row": device_margin(
                    prompt, plain["token_ids"], drafted["token_ids"], divergence
                ),
                "mtp_vs_record_first_divergence": first_divergence(drafted["token_ids"], reference),
                "one_row_vs_record_first_divergence": first_divergence(plain["token_ids"], reference),
            }
            if oracle is not None:
                oracle_tokens = [int(t) for t in oracle["generated_token_ids"]][:steps]
                index = first_divergence(drafted["token_ids"], oracle_tokens)
                result["mtp_vs_oracle_first_divergence"] = index
                result["oracle_margin_at_mtp_divergence"] = oracle_margin(oracle, index)
                index = first_divergence(plain["token_ids"], oracle_tokens)
                result["one_row_vs_oracle_first_divergence"] = index
                result["oracle_margin_at_one_row_divergence"] = oracle_margin(oracle, index)
            _log(
                "compare",
                record=name,
                **{key: value for key, value in result.items() if key not in ("mtp", "one_row")},
            )
            return result

        if "greedy" in args.phases:
            report["greedy"] = compare(args.prompt, args.steps)
            save()
        if "records" in args.phases:
            report["records"] = {}
            for name in args.records:
                report["records"][name] = compare(name, args.steps)
                save()
        if "sampled" in args.phases:
            if not args.sampled:
                raise SystemExit("the sampled phase needs --sampled (the split verify)")
            prompt = [int(token) for token in records[args.prompt]["prompt_token_ids"]]
            runs = []
            for _ in range(2):
                request = Qwen38SamplingRequest(
                    Qwen38SamplingParameters(temperature=0.7, top_p=0.95, top_k=20, presence_penalty=0.0, seed=1234)
                )
                entry = complete(prompt, args.sampled_steps, speculative=True, sampling=request)
                entry["text"] = template.tokenizer.decode(entry["token_ids"])
                entry["fallbacks"] = request.clocks.fallbacks
                runs.append(entry)
            report["sampled"] = {"runs": runs, "identical": runs[0]["token_ids"] == runs[1]["token_ids"]}
            _log("sampled", identical=report["sampled"]["identical"], text=runs[0]["text"][:160])
            save()
        if "long" in args.phases:
            document = [int(t) for t in records["document"]["prompt_token_ids"]]
            prompt = (document * (args.long_rows // len(document) + 1))[: args.long_rows]
            drafted = None if chain.mtp is None else complete(prompt, args.long_steps, speculative=True)
            plain = complete(prompt, args.long_steps, speculative=False)
            divergence = None if drafted is None else first_divergence(drafted["token_ids"], plain["token_ids"])
            report["long"] = {
                "prompt_tokens": len(prompt),
                "mtp": drafted,
                "one_row": plain,
                "mtp_vs_one_row_first_divergence": divergence,
                "device_margin_at_mtp_vs_one_row": (
                    None
                    if drafted is None
                    else device_margin(prompt, plain["token_ids"], drafted["token_ids"], divergence)
                ),
            }
            _log(
                "long",
                prompt_tokens=len(prompt),
                prefill_seconds=(plain if drafted is None else drafted)["prefill_seconds"],
                tokens_per_pass=(
                    None if drafted is None or drafted["mtp"] is None else drafted["mtp"].get("tokens_per_pass")
                ),
                divergence=report["long"]["mtp_vs_one_row_first_divergence"],
            )
            save()
        report["eager_bodies_total"] = None if bodies is None else bodies.summary()
    finally:
        if chain is not None:
            try:
                chain.close()
            except BaseException as error:  # noqa: BLE001
                _log("chain_close_failed", error=repr(error))
                report["close_error"] = repr(error)
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        report["total_seconds"] = round(time.monotonic() - started, 1)
        report["load_at_end"] = os.getloadavg()
        save()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--mtp", type=int, default=4, choices=(0, 3, 4, 5), help="0: the non-MTP baseline")
    parser.add_argument("--prompt", default="json")
    parser.add_argument("--steps", type=int, default=96)
    parser.add_argument("--phases", nargs="*", default=["greedy"])
    parser.add_argument("--records", nargs="*", default=["chat", "code", "math", "story"])
    parser.add_argument("--sampled", action="store_true", help="open with sampling and the split verify")
    parser.add_argument(
        "--device-accept",
        action="store_true",
        help="also the device-decided sampled form (fused/mtp_accept); needs --sampled",
    )
    parser.add_argument("--sampled-steps", type=int, default=48)
    parser.add_argument("--streamed", action="store_true", help="the server's chain: streamed prefill + slab forms")
    parser.add_argument("--long-rows", type=int, default=4096)
    parser.add_argument(
        "--prefill-profile", action="store_true", help="the streamed prefill synchronized per layer (device ms)"
    )
    parser.add_argument("--long-steps", type=int, default=48)
    parser.add_argument("--allocated-context", type=int, default=32768)
    parser.add_argument("--oracle-root", default="/data/q38fn-ws/validation")
    args = parser.parse_args(argv)
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
