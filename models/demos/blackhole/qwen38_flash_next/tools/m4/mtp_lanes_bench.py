# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4 W20: B MTP 4 lanes on the vLLM adapter's TP2 / TP1 chain: each lane's tokens against the same request served
alone with MTP 4 at B=1 on the same chain (greedy and seeded sampled), the aggregate rate, acceptance per lane and the
lane-step cost. Lab note: ``2026-11-22 - q38fn mtp lanes tp2``.

The chain is the vLLM adapter's (``Qwen38VLLMSettings.chain_config(mtp=4)``: chunked + streamed prefill, segmented
traces, the candidate row, the split verify for sampled rows, no device sampler) opened with
``tools/qwen38_chain_mtp_lanes.Qwen38ChainMTPLanes(B)``. Both sides run the adapter's own host logic, no vLLM:

* B=1: ``Qwen38VLLMSequence.prefill`` then ``Qwen38MTPDriver`` on the chain (bootstrap, then propose / step), exactly
  the one-sequence MTP class's calls;
* lanes: the same prefill, the chain's state copied into a lane (``Qwen38MTPLanes.admit``), then each lane's
  ``Qwen38MTPLaneDriver`` the same way; one lane step = one pass of every unfinished lane.

Per pair of prompts (A, B[, ...]) and mode (greedy, sampled): prefill X and import it into lane u (in order), the B=1
reference of X right after its import (the prompt-end snapshot restores X: no second prefill), then the lanes run
together for ``--tokens`` tokens each. Sampled requests are seeded (T 0.7, top-p 0.8, top-k 20); the B=1 reference
uses a fresh request of the same seed.

Paged (QWEN38_QSA_PAGED, default on; lab note ``2026-11-22 - q38fn mtp lanes pool``): the lanes decode on the chain's
paged pool through their own page tables. A chain-owned allocator gives each request its blocks (the lane's), the
prefill runs on them (``Qwen38VLLMSequence.prefill(block_ids=...)``, vLLM's path) and the admission hands them to the
lane. The B=1 reference runs on its own copy of the prompt's pages (``--ref-blocks separate``: the prefix rebind
copies them, so nothing the reference writes reaches the lane's blocks) or on the lane's blocks themselves (``shared``:
it writes only rows from the prompt's end on, which the lane rewrites before it reads them; the pool for two 250k
requests then holds one context per lane). The pool is sized from the pairs (``--pool-pages`` overrides) through
QWEN38_QSA_POOL_PAGES. QWEN38_QSA_PAGED=0 runs the flat lanes (stage 1).

usage: run.sh 2 OUT m4.mtp_lanes_bench --context 32768 --prompts prompts-32k.json \\
          --pair "code-2k@head=16@tail=1000,docs-2k@head=16@tail=1003" [--tokens 96] [--lanes 2]
A prompt spec is a label of the prompts file, optionally ``@head=H@tail=T`` (the first H and the last T tokens).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from functools import partial
from pathlib import Path
from typing import Any

T0 = time.monotonic()
CHECKPOINT = Path(os.environ.get("QWEN38_CHECKPOINT", "/data/models/Qwen3.8-Flash-Next"))
CACHE_ROOT = Path("/data/models/qwen38-cache")


def log(event: str, **kw: Any) -> None:
    print(json.dumps({"t": round(time.time(), 3), "since": round(time.monotonic() - T0, 1), "event": event, **kw},
                     default=str), flush=True)  # fmt: skip


def prompt_of(spec: str, prompts: dict[str, list[int]]) -> list[int]:
    label, *options = spec.split("@")
    ids = list(prompts[label])
    head = tail = None
    for option in options:
        key, value = option.split("=")
        if key == "head":
            head = int(value)
        elif key == "tail":
            tail = int(value)
        else:
            raise SystemExit(f"unknown prompt option {option!r}")
    if head is not None or tail is not None:
        ids = ids[: head or 0] + (ids[-tail:] if tail else [])
    return ids


def run_driver(driver: Any, first: int, position: int, decide: Any, tokens: int, clock=time.perf_counter):
    """The adapter's calls for one request until ``tokens`` tokens after ``first``: the drafter-answered first
    decode, then proposal / verify per step. Returns (tokens, pass records [(accepted, seconds)])."""

    produced: list[int] = []
    passes: list[tuple[int, float]] = []
    started = clock()
    run = driver.enter(first, position, decide)
    passes.append((len(run.rows) - 1, clock() - started))
    produced.extend(run.emitted)
    while len(produced) < tokens:
        drafts, offered = driver.propose(len(run.rows), run.emitted)
        started = clock()
        if offered:
            run = driver.step(run.next_tokens[0], drafts, driver.position)
        else:
            run = driver.enter(run.emitted[-1], driver.position, decide)
        passes.append((len(run.rows) - 1, clock() - started))
        produced.extend(run.emitted)
    return produced[:tokens], passes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", default="device")
    parser.add_argument("--out", required=True)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--pair", action="append", required=True)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--lanes", type=int, default=2)
    parser.add_argument("--modes", default="greedy,sampled")
    parser.add_argument("--ref-blocks", choices=("separate", "shared"), default="separate")
    parser.add_argument("--pool-pages", type=int, default=0)
    # Design A (lab note 2026-12-09 - q4a3b dynamic batch policy): run only these lanes of each group together (e.g.
    # "1,3"; repeatable; default: every lane), so a batch pass of exactly that lane set (its subset family) serves them
    parser.add_argument("--subset", action="append", default=None)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_sampling as sampling_step
    from models.demos.blackhole.qwen38_flash_next.tools.m4.m4_chain_bench import memory_view
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_build import (
        Qwen38ChainConfig, build_chain, cache_layout, chain_plan, check_chain, open_chain_mesh, prepare_chain_cpu)
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_mtp_lanes import Qwen38ChainMTPLanes
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession, resolve_route
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm import Qwen38VLLMSequence
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm_mtp import Qwen38MTPDriver
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm_mtp_batch import Qwen38MTPLanes
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
    from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import Qwen38SamplingParameters

    prompt_set = json.loads(Path(args.prompts).read_text())
    prompts = {p["label"]: p["prompt_token_ids"] for p in prompt_set["prompts"]}
    groups = [[prompt_of(spec, prompts) for spec in pair.split(",")] for pair in args.pair]
    subsets = [tuple(sorted(int(v) for v in item.split(","))) for item in (args.subset or [])] or [tuple(range(args.lanes))]
    for subset in subsets:
        if not subset or len(set(subset)) != len(subset) or not set(subset) <= set(range(args.lanes)):
            raise SystemExit(f"--subset {subset}: lanes of 0 .. {args.lanes - 1}, each once")
    for group, spec in zip(groups, args.pair):
        if len(group) != args.lanes:
            raise SystemExit(f"pair {spec!r} names {len(group)} prompts for {args.lanes} lanes")
        if max(len(p) for p in group) + args.tokens + 64 > args.context - 64:
            raise SystemExit(f"pair {spec!r} does not fit the {args.context} context")
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa_paged

    paged = qsa_paged.paged_from_env()
    page_size = qsa_paged.page_size_from_env()
    tail_rows = args.tokens + 64  # the decoded rows, the last pass's drafts and margin

    def blocks(rows: int) -> int:
        return -(-rows // page_size)

    if paged:
        copies = 2 if args.ref_blocks == "separate" else 1
        # at least one context: the chain's open writes its own ids for the whole context (write_chain_ids)
        need = max([copies * sum(blocks(len(p) + tail_rows) for p in group) for group in groups] + [blocks(args.context)])
        pages = args.pool_pages or need + 1
        if pages < need + 1:
            raise SystemExit(f"--pool-pages {pages}: the pairs need {need} blocks plus the null block")
        os.environ[qsa_paged.POOL_PAGES_ENV] = str(pages)

    profile_name = f"p150-x2-tp{TP_SIZE}"
    config = Qwen38ChainConfig(
        checkpoint=CHECKPOINT,
        **cache_layout(CACHE_ROOT, f"c{args.context}-{profile_name}"),
        tp=TP_SIZE, allocated_context=args.context, prefill_mode="chunked", sampling=True,
        device_sampler=False, mtp=4, verify_locks=False)  # fmt: skip
    plan = chain_plan(config)
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    identity = runtime_admission.checkout_identity()
    phases: dict[str, float] = {}

    def marker(phase: str) -> None:
        phases[phase] = round(time.monotonic() - T0, 1)
        log("phase", phase=phase)

    report: dict[str, Any] = {
        "tp": TP_SIZE, "context": args.context, "lanes": args.lanes, "tokens": args.tokens, "pairs_spec": args.pair,
        "env": {k: v for k, v in os.environ.items() if k.startswith(("QWEN38_", "TT_METAL_PINNED", "OMP_"))},
        "load_at_start": os.getloadavg(), "phases": phases, "pairs": [], "plan": plan.summary(), "paged": paged,
        "pool_pages": int(os.environ.get(qsa_paged.POOL_PAGES_ENV, "0")) if paged else None, "page_size": page_size,
        "ref_blocks": args.ref_blocks if paged else None,
    }  # fmt: skip

    def save() -> None:
        (out / "bench.json").write_text(json.dumps(report, indent=1, default=str))

    def params(seed: int) -> Any:
        return Qwen38SamplingParameters(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=0.0, seed=seed)

    prepared = prepare_chain_cpu(config, physical_ids=profile.route, identity=identity, marker=marker)
    mesh, _topology = open_chain_mesh(plan, profile, marker=marker)
    report["memory_after_mesh_open"] = memory_view(mesh)
    ext = Qwen38ChainMTPLanes(args.lanes)
    chain = None
    try:
        chain = build_chain(plan, prepared, mesh, marker=marker, lanes=ext)
        session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
        check_chain(plan, chain, session)
        report["startup_seconds"] = round(time.monotonic() - T0, 1)
        residency = chain.expert_residency or {}
        report["residency"] = residency
        report["resident_expert_layers"] = len(residency.get("resident", []))
        report["memory_after_open"] = memory_view(mesh)
        report["lanes_open"] = {
            "dram": ext.dram, "timing": ext.timing, "trace_dram_bytes_per_bank": ext.trace_dram_bytes_per_bank,
            "forms": ext.forms, "chain_mtp_trace_dram_bytes_per_bank": dict(chain.mtp.trace_dram_bytes_per_bank),
            "lane_capture_ms": [lane.capture_ms for lane in ext.items], "paged": ext.paged,
            "batch": ext.batch_enabled, "batch_capture_ms": ext.batch_capture_ms,
            "families": getattr(ext, "family_report", None),
        }  # fmt: skip
        model = chain.built_target.model
        if paged:
            report["pool_bytes_per_device"] = model.paged_chain.dram_bytes_per_device()
        log("ready", startup_seconds=report["startup_seconds"], resident=report["resident_expert_layers"],
            lanes=report["lanes_open"])  # fmt: skip
        save()
        sequence = Qwen38VLLMSequence(session, prefix_reuse=True)
        lanes = Qwen38MTPLanes(ext)
        reference = Qwen38MTPDriver(sequence)
        allocator = qsa_paged.Qwen38QSABlockAllocator(model.paged_chain.paging) if paged else None

        def prefill(prompt: list[int], request: Any, block_ids: Any = None) -> tuple[int, float]:
            started = time.perf_counter()
            if block_ids is None:
                residue = sequence.prefill(prompt, request, None)
            else:
                residue = sequence.prefill(prompt, request, None, block_ids=block_ids)
            first = sequence.read_token() if request is None else sequence.sample(residue)
            return first, time.perf_counter() - started

        for index, (group, spec) in enumerate(zip(groups, args.pair)):
            entry: dict[str, Any] = {"spec": spec, "prompt_tokens": [len(p) for p in group], "modes": {}}
            for mode, subset in [(m, u) for m in args.modes.split(",") for u in subsets]:
                result: dict[str, Any] = {"load": os.getloadavg(), "lanes": [], "subset": list(subset)}
                family_before = Counter(getattr(ext, "family_passes", {}))
                moves_before = getattr(ext, "q_moves", 0)
                starts = []
                claimed: list[list[int]] = []
                for lane, prompt in enumerate(group):
                    if lane not in subset:
                        continue
                    seed = args.seed + 101 * index + lane
                    request = None if mode == "greedy" else sampling_step.Qwen38SamplingRequest(params(seed))
                    lane_ids = ref_ids = None
                    if paged:
                        lane_ids = allocator.claim(len(prompt) + tail_rows)
                        ref_ids = allocator.claim(len(prompt) + tail_rows) if args.ref_blocks == "separate" else lane_ids
                        claimed.extend([lane_ids] + ([ref_ids] if ref_ids is not lane_ids else []))
                    first, prefill_s = prefill(prompt, request, lane_ids)
                    sequence.release()
                    lanes.free_lane = lambda chosen=lane: chosen  # --subset: slot u decodes in lane u
                    try:
                        owner = lanes.admit(lane, sequence, request=request, block_ids=lane_ids)
                    finally:
                        del lanes.free_lane
                    # the B=1 reference: the same request again on the chain's own MTP (prompt-end snapshot; paged:
                    # the prompt's pages rebound onto the reference's blocks)
                    ref_request = None if mode == "greedy" else sampling_step.Qwen38SamplingRequest(params(seed))
                    ref_first, ref_prefill_s = prefill(prompt, ref_request, ref_ids)
                    if ref_first != first:
                        raise RuntimeError(f"{spec} {mode} lane {lane}: first token {first} vs the reference's {ref_first}")
                    reference.stats = type(reference.stats)()
                    decide = None
                    if ref_request is not None:
                        ref_request.mtp_drafting = "drafted"
                        decide = partial(sampling_step.accept_pass, session, ref_request, ref_request.prompt_tokens)
                    begun = time.perf_counter()
                    ref_tokens, ref_passes = run_driver(reference, first, len(prompt), decide, args.tokens)
                    ref_s = time.perf_counter() - begun
                    reference.close()
                    sequence.release()
                    starts.append((owner, first, request))
                    result["lanes"].append({
                        "lane": lane, "prompt_tokens": len(prompt), "reuse": sequence.last_prefill.reuse, "first": first, "prefill_s": round(prefill_s, 3),
                        "ref_prefill_s": round(ref_prefill_s, 3), "admission": owner.admission, "ref": ref_tokens,
                        "ref_passes": len(ref_passes), "ref_tokens_per_pass": round(args.tokens / len(ref_passes), 3),
                        "ref_tps": round(args.tokens / ref_s, 3), "ref_ms_per_pass": round(1e3 * ref_s / len(ref_passes), 3),
                    })  # fmt: skip
                    log("reference", pair=spec, mode=mode, **{k: v for k, v in result["lanes"][-1].items() if k != "ref"})
                ttnn.synchronize_device(mesh)
                # the lanes together: one lane step = one pass of every unfinished lane
                state = []
                for owner, first, request in starts:
                    decide = None
                    if request is not None:
                        request.mtp_drafting = "drafted"
                        decide = partial(sampling_step.accept_pass, owner.driver.session, request, request.prompt_tokens)
                    state.append({"owner": owner, "decide": decide, "run": None, "tokens": [], "passes": [], "first": first})
                steps: list[float] = []
                counters = chain.segment_replayer.counters
                counters.reset()
                started = time.perf_counter()
                batch_steps = 0
                while any(len(s["tokens"]) < args.tokens for s in state):
                    begun = time.perf_counter()
                    # every unfinished lane's next call: its proposal first (the adapter's order), then the pass
                    plans = {}
                    for s in state:
                        if len(s["tokens"]) >= args.tokens:
                            continue
                        driver, run = s["owner"].driver, s["run"]
                        if run is None:
                            plans[s["owner"].lane] = (s, None, s["first"], 1)
                        else:
                            drafts, offered = driver.propose(len(run.rows), run.emitted)
                            if offered:
                                plans[s["owner"].lane] = (s, drafts, run.next_tokens[0], len(run.rows))
                            else:
                                plans[s["owner"].lane] = (s, None, run.emitted[-1], len(run.rows))
                    runs = None
                    if all(drafts is not None for _, drafts, _, _ in plans.values()):
                        runs = lanes.step_batch({
                            lane: (token, drafts, s["owner"].driver.position)
                            for lane, (s, drafts, token, _) in plans.items()
                        })  # fmt: skip
                    if runs is not None:
                        batch_steps += 1
                        took = time.perf_counter() - begun
                        for lane, (s, _, _, _) in plans.items():
                            s["passes"].append((len(runs[lane].rows) - 1, took))
                            s["run"] = runs[lane]
                            s["tokens"].extend(runs[lane].emitted)
                    else:
                        for lane, (s, drafts, token, count) in plans.items():
                            driver = s["owner"].driver
                            t0 = time.perf_counter()
                            if drafts is not None:
                                run = driver.step(token, drafts, driver.position)
                            else:
                                run = driver.ordinary(token, driver.position, count, s["decide"])
                            s["passes"].append((len(run.rows) - 1, time.perf_counter() - t0))
                            s["run"] = run
                            s["tokens"].extend(run.emitted)
                    steps.append(time.perf_counter() - begun)
                seconds = time.perf_counter() - started
                # host phases of the lane passes (the CPU-routed MoE cuts), per pass over all lanes
                result["host_phases_per_pass"] = {
                    k: round(v, 3) for k, v in counters.per(sum(len(s["passes"]) for s in state)).items()
                }
                for position, s in enumerate(state):
                    lane = s["owner"].lane
                    got, want = s["tokens"][: args.tokens], result["lanes"][position]["ref"]
                    first_diff = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None)
                    passes = s["passes"]
                    result["lanes"][position].update(
                        equal=got == want, first_diff=first_diff, got_head=got[:8], want_head=want[:8],
                        passes=len(passes), tokens_per_pass=round(args.tokens / len(passes), 3),
                        ms_per_pass=round(1e3 * sum(p[1] for p in passes) / len(passes), 3))  # fmt: skip
                    lanes.release(s["owner"].slot)
                if paged:
                    for ids in claimed:
                        allocator.release(ids)
                families = Counter(getattr(ext, "family_passes", {}))
                families.subtract(family_before)
                result["family_passes"] = {",".join(map(str, k)): v for k, v in sorted(families.items()) if v}
                result["q_moves"] = getattr(ext, "q_moves", 0) - moves_before
                result.update(
                    seconds=round(seconds, 3), aggregate_tps=round(len(subset) * args.tokens / seconds, 3),
                    batch_steps=batch_steps, lane_steps=len(steps), ms_per_lane_step=round(1e3 * sum(steps) / len(steps), 3),
                    load_end=os.getloadavg())  # fmt: skip
                for lane_result in result["lanes"]:
                    lane_result.pop("ref")
                entry["modes"][mode if subset == tuple(range(args.lanes)) else f"{mode}@{','.join(map(str, subset))}"] = result
                log("gate", pair=spec, mode=mode, **{k: v for k, v in result.items()})
                save()
            report["pairs"].append(entry)
            save()
        report["memory_at_end"] = memory_view(mesh)
    except BaseException:
        import traceback

        report["error"] = traceback.format_exc()
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        report["load_at_end"] = os.getloadavg()
        save()
        if chain is not None:
            chain.close()
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
