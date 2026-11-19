# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Hardware check and benchmark of the layer-major streamed prefill (``ttnn/streamed_prefill.py``) on the hybrid
TP1 / TP2 chat chain.

Opens the eager hybrid chain as the server does (``construct_chain``: CPU-offloaded experts for decode, 32- and
128-row chunk states; ``--slab-rows`` adds a slab state), builds the prefill streamer (two slot sets) beside the
residency map, and runs the prefill of a prompt in up to three ways through the session (``_prefill_chunked`` ->
``chain.chunk_prefill`` -> ``chain.prefill_runner``):

- ``streamed``: the layer-major streamed prefill (the entry point);
- ``sync``: the pass-major eager chunk driver with every offloaded layer's experts uploaded synchronously into the
  streamer's slots per (pass, layer) -- the same device expert math in pass-major order;
- ``cpu``: the pass-major eager chunk driver with the offloaded layers' routed experts on the CPU (the chain's default;
  no slab: the host-routed form serves the 32 / 128-row chunks);
- ``streamed128``: ``streamed`` without the slab state (with ``--slab-rows``: the slab against the 128-row forms).

After the prefill of ``prompt[:-1]`` the last prompt token and ``--steps`` greedy tokens run through the eager decode
step; their full-vocabulary logits are compared across the modes (PCC, top-1) and, for an acceptance prompt with a
CPU oracle run (``qwen38_hybrid_validate.py oracle``), against the oracle's last-position logits.

``bench`` times the streamed prefill over prompt lengths (``--profile`` adds a synchronized per-layer pass: device
time per layer and upload time per layer separately).

Run under the hardware lock (``/data/tools/tt-hw -n T6 ...``) with ``QWEN38_TP=1`` or ``2``; see the lab note
``2026-11-18 - q38fn stream prefill`` for the commands.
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
ORACLE_DIRS = {"json": "/data/q38fn-ws/validation/oracle-json", "chat": "/data/q38fn-ws/validation/oracle-chat"}


def _log(event: str, **values: Any) -> None:
    print(json.dumps({"t": round(time.time(), 3), "event": event, **values}, default=str), flush=True)


def acceptance_record(name: str) -> dict[str, Any]:
    for line in ACCEPTANCE.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record["prompt"] == name:
            return record
    raise SystemExit(f"no acceptance record {name!r} in {ACCEPTANCE}")


def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    a = a.double().flatten()
    b = b.double().flatten()
    a = a - a.mean()
    b = b - b.mean()
    return float((a @ b) / (a.norm() * b.norm()))


def document_prompt(length: int) -> list[int]:
    document = [int(token) for token in acceptance_record("document")["prompt_token_ids"]]
    return (document * (length // len(document) + 1))[:length]


# ---------------------------------------------------------------- chain


class Harness:
    def __init__(self, args: argparse.Namespace) -> None:
        import ttnn
        from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate
        from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
        from models.demos.blackhole.qwen38_flash_next.tools.live_decode_construction import (
            construct_live_decode,
            prepare_live_decode,
        )
        from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import (
            Qwen38ChatSession,
            Qwen38TracedChain,
            open_partition_b_mesh,
            resolve_route,
        )
        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
        from models.demos.blackhole.qwen38_flash_next.ttnn.streamed_prefill import (
            attach_streamed_prefill,
            streamed_prefill_runner,
        )

        if TP_SIZE == 4:
            raise SystemExit("the streamed prefill check runs the hybrid TP1 / TP2 chain: set QWEN38_TP=1 or 2")
        self.ttnn = ttnn
        self.tp = TP_SIZE
        self.args = args
        started = time.monotonic()
        profile_name = f"p150-x2-tp{TP_SIZE}"
        profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
        identity = runtime_admission.checkout_identity()
        label = f"c{args.allocated_context}-{profile_name}"
        caches = CACHE_ROOT / "caches" / label
        for path in (caches / "components", caches / "model-io", CACHE_ROOT / "caches" / "bf4-experts"):
            path.mkdir(parents=True, exist_ok=True)

        def marker(phase: str) -> None:
            _log("phase", phase=phase)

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
        self.template = Qwen38OfficialChatTemplate(CHECKPOINT)
        # Two command queues: the streamer uploads on cq1 while cq0 computes.
        self.mesh, _topology = open_partition_b_mesh(marker, profile, command_queues=2)
        self.chain = None
        self.streamer = None
        try:
            construction = construct_live_decode(
                prepared, mesh_device=self.mesh, collective_topology=ttnn.Topology.Linear, marker=marker
            )
            if args.slab_rows:
                construction.builder.enable_prefill_slab(max(args.slab_rows))  # the siblings serve every slab size
            # The eager hybrid chain (no segmented decode traces, whatever QWEN38_HYBRID_DECODE says): the slab states
            # and the streamer below are allocated, and their programs compiled, after open, which a traced chain
            # refuses (program cache misses are forbidden after its captures). The traced chain's streamed prefill is
            # the decode-trace bench's ``streamed`` phase.
            self.chain = Qwen38TracedChain.open(
                construction,
                marker=marker,
                chunked_prefill=True,
                sampling=True,
                long_chunks=True,
                segmented_decode=False,
            )
            chain = self.chain
            model = chain.built_target.model
            if args.slab_rows:
                slabs = []
                for rows in sorted(args.slab_rows, reverse=True):
                    slabs.append(model.allocate_chunk_state(chain.state, rows=rows, base=chain.chunk_state))
                    model.reset_chunk_state_inplace(chain.state, slabs[-1])
                chain.slab_state = slabs[0]  # the pass-major driver's (one slab form)
                if len(slabs) > 1:
                    chain.slab_states = tuple(slabs)  # the streamed prefill's: largest first
            self.experts = construction.builder.expert_streamer
            # The session's entry point (min_rows=0: the check streams every length; ``auto`` below keeps the
            # default threshold, which hands short prompts to the CPU-offloaded pass-major driver).
            self.streamer = attach_streamed_prefill(chain, group_rows=args.group_rows, min_rows=0)
            self.streamed_runner = chain.prefill_runner
            chain.prefill_runner = None
            self.auto_runner = streamed_prefill_runner(self.streamer, group_rows=args.group_rows)
            self.session = Qwen38ChatSession(chain, self.template, prefill_mode="chunked")
            free = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
            self.opened = {
                "tp": TP_SIZE,
                "open_seconds": round(time.monotonic() - started, 1),
                "residency": chain.expert_residency,
                "slab_rows": args.slab_rows,
                "free_bytes_per_device_after_streamer": int(free.num_banks) * int(free.total_bytes_free_per_bank),
            }
            _log("opened", **{k: v for k, v in self.opened.items() if k != "residency"},
                 resident=len(self.experts.plan.resident), offloaded=len(self.experts.plan.offloaded))
        except BaseException:
            self.close()
            raise

    # -- prefill modes ---------------------------------------------------------------------------

    def _sync_runner(self):
        """Pass-major eager chunk driver with the streamer's synchronous (ungrouped) uploads for offloaded layers."""

        from models.demos.blackhole.qwen38_flash_next.tools.qwen38_prefill_driver import Qwen38ChunkPrefill

        streamer = self.streamer

        def runner(chain, token_ids, *, start_position, ple_context, forced_step, following_token=None,
                   should_stop=None, between_chunks=None, event_rows=None, positions=None, features=None):
            model = chain.built_target.model
            originals = [layer.expert_streamer for layer in model.layers]
            for layer in model.layers:
                layer.expert_streamer = streamer
            try:
                return Qwen38ChunkPrefill(
                    model,
                    chain.mesh,
                    chain.state,
                    chain.chunk_state,
                    None,
                    forced_step=forced_step,
                    verify_allocations=False,
                    long_chunk_state=chain.long_chunk_state,
                    slab_state=getattr(chain, "slab_state", None),
                ).run(token_ids, start_position=start_position, ple_context=ple_context, should_stop=should_stop,
                      positions=positions)
            finally:
                for layer, original in zip(model.layers, originals):
                    layer.expert_streamer = original

        return runner

    def prefill_and_decode(self, prompt: list[int], mode: str, steps: int) -> dict[str, Any]:
        """``prompt[:-1]`` through the mode's prefill, then the last token and ``steps`` greedy tokens: their logits."""

        ttnn = self.ttnn
        chain, session = self.chain, self.session
        slab_state = getattr(chain, "slab_state", None)
        slab_states = getattr(chain, "slab_states", None)
        if mode == "streamed":
            chain.prefill_runner = self.streamed_runner
        elif mode == "auto":  # the runner's default: streamed from STREAM_MIN_ROWS rows, else the CPU-offloaded driver
            chain.prefill_runner = self.auto_runner
        elif mode == "streamed128":  # the streamed prefill without the slab: 128- and 32-row passes only
            chain.prefill_runner = self.streamed_runner
            chain.slab_state = None
            chain.slab_states = None
        elif mode == "sync":
            chain.prefill_runner = self._sync_runner()
        elif mode == "cpu":
            chain.prefill_runner = None
            chain.slab_state = None  # the host-routed form serves the 32 / 128-row chunks
            chain.slab_states = None
        else:
            raise ValueError(mode)
        try:
            session.reset()
            ttnn.synchronize_device(self.mesh)
            if self.experts.routed is not None:
                self.experts.routed.counters.reset()
            started = time.perf_counter_ns()
            result = session._prefill_chunked(prompt[:-1], prompt[-1], None)
            ttnn.synchronize_device(self.mesh)
            prefill_ms = (time.perf_counter_ns() - started) / 1e6
        finally:
            chain.prefill_runner = None
            chain.slab_state = slab_state
            chain.slab_states = slab_states
        entry: dict[str, Any] = {
            "mode": mode,
            "prompt_tokens": len(prompt),
            "prefill_ms": round(prefill_ms, 1),
            "prefill_tokens_per_second": round((len(prompt) - 1) / prefill_ms * 1e3, 1),
            "position": result.position,
            "slabs": result.timing.slabs,
            "long_chunks": result.timing.long_chunks,
            "chunks": result.timing.chunks,
        }
        if result.streamed is not None:
            entry["streamed"] = result.streamed.summary()
        if self.experts.routed is not None:
            entry["cpu_moe"] = self.experts.routed.counters.snapshot()
        logits = []
        token = prompt[-1]
        tokens = []
        for _ in range(steps + 1):
            residue = len(session.committed) % 4
            session._forced_step(token)
            row = chain.sampling.read_full_logits(residue).to(torch.float32)
            logits.append(row)
            token = int(row.argmax())
            tokens.append(token)
        entry["generated"] = tokens
        entry["logits"] = torch.stack(logits)
        return entry

    def close(self) -> None:
        ttnn = self.ttnn
        if self.chain is not None:
            try:
                ttnn.synchronize_device(self.mesh)
                if self.streamer is not None:
                    self.streamer.close()
                self.chain.close()
            except BaseException as error:  # noqa: BLE001
                _log("close_failed", error=repr(error))
        ttnn.close_mesh_device(self.mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


# ---------------------------------------------------------------- phases


def compare(entries: dict[str, dict[str, Any]], reference: str, other: str) -> dict[str, Any]:
    a, b = entries[reference]["logits"], entries[other]["logits"]
    steps = min(a.shape[0], b.shape[0])
    rows = []
    for step in range(steps):
        rows.append(
            {
                "step": step,
                "pcc": round(pcc(a[step], b[step]), 6),
                "top1_agree": int(a[step].argmax()) == int(b[step].argmax()),
                "max_abs": round(float((a[step] - b[step]).abs().max()), 4),
                "bitwise": bool(torch.equal(a[step], b[step])),
            }
        )
        if not rows[-1]["top1_agree"]:
            break  # the greedy continuations diverge here: later steps decode different tokens
    return {
        "pair": f"{reference} vs {other}",
        "first_step_pcc": rows[0]["pcc"],
        "first_step_top1": rows[0]["top1_agree"],
        "min_pcc_while_agreeing": min(row["pcc"] for row in rows),
        "agreeing_steps": sum(row["top1_agree"] for row in rows),
        "bitwise_steps": sum(row["bitwise"] for row in rows),
        "rows": rows,
    }


def run_validate(harness: Harness, args: argparse.Namespace, report: dict[str, Any], save) -> None:
    prompts: list[tuple[str, list[int]]] = []
    for name in args.prompts:
        if name.isdigit():
            prompts.append((f"document-{name}", document_prompt(int(name))))
        else:
            prompts.append((name, [int(t) for t in acceptance_record(name)["prompt_token_ids"]]))
    for name, prompt in prompts:
        entries = {}
        for mode in args.modes:
            entry = harness.prefill_and_decode(prompt, mode, args.steps)
            entries[mode] = entry
            _log("prefill_done", prompt=name, **{k: v for k, v in entry.items() if k not in ("logits", "streamed")})
            if "streamed" in entry:
                _log("streamed_stats", prompt=name, **entry["streamed"])
        result: dict[str, Any] = {
            "prompt_tokens": len(prompt),
            "modes": {m: {k: v for k, v in e.items() if k != "logits"} for m, e in entries.items()},
        }
        reference = args.modes[0]
        result["comparisons"] = [compare(entries, reference, other) for other in args.modes[1:]]
        for item in result["comparisons"]:
            _log("compare", prompt=name, **{k: v for k, v in item.items() if k != "rows"})
        oracle_dir = ORACLE_DIRS.get(name)
        if oracle_dir and Path(oracle_dir, "oracle-prompt-logits.pt").exists():
            oracle = torch.load(Path(oracle_dir, "oracle-prompt-logits.pt"))[-1].to(torch.float32)
            oracle_json = json.loads(Path(oracle_dir, "oracle.json").read_text())
            result["oracle"] = {}
            for mode, entry in entries.items():
                first = entry["logits"][0][: oracle.shape[0]]
                agree = 0
                for got, want in zip(entry["generated"], oracle_json["generated_token_ids"]):
                    if got != want:
                        break
                    agree += 1
                result["oracle"][mode] = {
                    "last_position_pcc": round(pcc(first, oracle), 6),
                    "last_position_top1": int(first.argmax()) == int(oracle.argmax()),
                    "greedy_prefix_agreeing_with_oracle": agree,
                }
            _log("oracle", prompt=name, **result["oracle"])
        report.setdefault("validate", {})[name] = result
        if args.save_logits:
            torch.save({m: e["logits"].to(torch.float16) for m, e in entries.items()},
                       Path(args.out) / f"logits-{name}.pt")
        save()


def run_bench(harness: Harness, args: argparse.Namespace, report: dict[str, Any], save) -> None:
    for length in args.lengths:
        prompt = document_prompt(length + 1)
        for repeat in range(args.repeats):
            entry = harness.prefill_and_decode(prompt, "streamed", 0)
            entry.pop("logits")
            entry["repeat"] = repeat
            _log("bench", length=length, **{k: v for k, v in entry.items() if k != "streamed"})
            _log("bench_streamed", length=length, **entry["streamed"])
            stats = harness.streamed_runner.last_stats
            entry["layers"] = [
                {"layer": t.layer_index, "resident": t.resident, "enqueue_ms": round(t.enqueue_ms, 2),
                 "upload_ms": round(t.upload_ms, 2)}
                for t in stats.layers
            ]
            report.setdefault("bench", []).append(entry)
            save()
        if args.cprofile:
            import cProfile
            import pstats

            profiler = cProfile.Profile()
            profiler.enable()
            harness.prefill_and_decode(prompt, "streamed", 0)
            profiler.disable()
            path = Path(args.out) / f"cprofile-{length}.txt"
            with path.open("w") as stream:
                stats = pstats.Stats(profiler, stream=stream).sort_stats("cumulative")
                stats.print_stats(80)
                stats.sort_stats("tottime").print_stats(60)
            _log("cprofile", length=length, path=str(path))
        if args.profile:
            harness.streamed_runner_profile = __import__(
                "models.demos.blackhole.qwen38_flash_next.ttnn.streamed_prefill", fromlist=["x"]
            ).streamed_prefill_runner(harness.streamer, group_rows=args.group_rows, profile=True, min_rows=0)
            saved = harness.streamed_runner
            harness.streamed_runner = harness.streamed_runner_profile
            try:
                entry = harness.prefill_and_decode(prompt, "streamed", 0)
            finally:
                harness.streamed_runner = saved
            entry.pop("logits")
            stats = harness.streamed_runner_profile.last_stats
            layers = [
                {"layer": t.layer_index, "resident": t.resident, "device_ms": round(t.device_ms or 0.0, 2),
                 "upload_ms": round(t.upload_ms, 2)}
                for t in stats.layers
            ]
            uploads = [layer["upload_ms"] for layer in layers if not layer["resident"]]
            compute = [layer["device_ms"] for layer in layers]
            entry["profile"] = {
                "layers": layers,
                "device_ms_total": round(sum(compute), 1),
                "device_ms_per_layer_mean": round(sum(compute) / len(compute), 2),
                "upload_ms_total": round(sum(uploads), 1),
                "upload_ms_per_layer_mean": round(sum(uploads) / len(uploads), 2) if uploads else None,
            }
            _log("bench_profile", length=length, **{k: v for k, v in entry["profile"].items() if k != "layers"})
            report.setdefault("profile", []).append(entry)
            save()


def run_oracle(args: argparse.Namespace) -> None:
    """CPU only (``QWEN38_TP`` unset or 4): the TP4-shaped ``tt/`` oracle (T7's ``OracleRunner``, the CPU BF4 kernel for
    the routed experts) over the ``document`` prompt repeated to each of ``--lengths``: the last position's fp32
    logits and ``--steps`` greedy steps, saved as ``oracle-doc<N>-logits.pt`` (compare with ``--save-logits``)."""

    from models.demos.blackhole.qwen38_flash_next.cpu import Qwen38CpuMoE
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_reference_corpus import OracleRunner
    from models.demos.blackhole.qwen38_flash_next.tt import moe as tt_moe
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import BF4GroupCacheIdentity, Qwen38BF4GroupCache

    if os.environ.get("QWEN38_TP", "4") != "4":
        raise SystemExit("the oracle is TP4-shaped: run it with QWEN38_TP unset or 4")
    torch.set_num_threads(16)
    root = Qwen38BF4GroupCache(CACHE_ROOT / "caches", BF4GroupCacheIdentity.for_ring(8)).root
    cpu = Qwen38CpuMoE(root, layers=range(48), threads=16)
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
        return torch.cat(parts).to(flat.dtype)

    tt_moe.Qwen38MoE._routed = routed
    for length in args.lengths:
        prompt = document_prompt(length)
        runner = OracleRunner(CHECKPOINT, experts="bf16", rss_limit_gib=200.0, kv="bf16")
        started = time.monotonic()
        state = None
        with torch.no_grad():
            for start in range(0, length, 256):
                hidden, state = runner.forward(torch.tensor([prompt[start : start + 256]], dtype=torch.long), state)
            logits = [runner.logits(hidden)[-1].to(torch.float32)]
            for _ in range(args.steps):
                token = int(logits[-1].argmax())
                hidden, state = runner.forward(torch.tensor([[token]], dtype=torch.long), state)
                logits.append(runner.logits(hidden)[-1].to(torch.float32))
        torch.save(torch.stack(logits), Path(args.out) / f"oracle-doc{length}-logits.pt")
        _log("oracle_document", length=length, seconds=round(time.monotonic() - started, 1),
             generated=[int(row.argmax()) for row in logits])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=("validate", "bench", "both", "oracle"))
    parser.add_argument("--out", required=True)
    parser.add_argument("--allocated-context", type=int, default=32768)
    parser.add_argument("--slab-rows", type=int, nargs="*", default=None, help="slab forms (e.g. 2048 512)")
    parser.add_argument("--group-rows", type=int, default=None)
    parser.add_argument("--prompts", nargs="*", default=["json"])
    parser.add_argument("--modes", nargs="*", default=["streamed", "sync", "cpu"])
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--save-logits", action="store_true")
    parser.add_argument("--lengths", type=int, nargs="*", default=[1024, 4096])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--cprofile", action="store_true", help="one extra streamed run per length under cProfile")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"args": vars(args), "env": {k: v for k, v in os.environ.items() if k.startswith(("QWEN38_", "TT_METAL_PINNED"))}}

    def save() -> None:
        (out / "report.json").write_text(json.dumps(report, indent=1, default=str))

    started = time.monotonic()
    if args.phase == "oracle":
        run_oracle(args)
        return
    harness = Harness(args)
    report["opened"] = harness.opened
    save()
    try:
        if args.phase in ("validate", "both"):
            run_validate(harness, args, report, save)
        if args.phase in ("bench", "both"):
            run_bench(harness, args, report, save)
    finally:
        harness.close()
        report["total_seconds"] = round(time.monotonic() - started, 1)
        save()


if __name__ == "__main__":
    main()
