# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""M4 W15: the chain-side references of the vLLM batch gates (lab note ``2026-11-22 - q38fn vllm batch``).

For each pair (A, B) of a spec file (``{"pairs": [{"name", "a": {"label", "ids", "seed"}, "b": {...}}]}``), on the
server's TP2 chain opened as the ``--max-num-seqs 2`` serve opens it (:func:`serve_chain_setup`):

* the 1-row references: greedy and seeded sampled (T 0.7, top-p 0.8, top-k 20, the request's seed), ``ref_tokens``
  tokens each (``Qwen38ChatSession.complete``);
* the chain's B=2 lane run (W14a's ``Qwen38ChainLanes``: both requests imported at a shared residue after ``n_X``
  single-stream tokens, then ``lane_steps`` batched steps), greedy and sampled.

Writes OUT/refs.json: per request the 1-row tokens and the lane tokens (the lane's token k is the request's token
``n_X + k``).

M4 W50: the chain is the serve's.  Under the paged QSA pools (QWEN38_QSA_PAGED, default) the pool is the serve's
(:func:`serve_pool_pages`, the plugin's block count for ``--max-model-len`` x ``--max-num-seqs``) and the lanes are the
serve's (``qwen38_vllm_batch.vllm_chain_lanes``, no host slots), so the expert placement sees the serve's free DRAM and
places the serve's resident layers (30 at TP2 32k B=2; the tool's earlier chain-owned one-context pool and the lane
pagers of its 4 host slots left room for 31).  The lane procedure (:func:`reference_pair`) is per mode: every request
prefilled on blocks of its own (the paged lanes have no KV of their own: a lane reads its conversation's blocks
through its table row), imported into its lane by the device copy, its 1-row reference run on, then the lane run.
Before W50 the tool still followed W14a's flat procedure (park both modes' images in host slots, re-admit them later):
on the pools both lanes imported the chain's one table (lane 1's prefill and the references overwrote lane 0's KV)
and the re-admission read host slots the paged import never writes, so the lanes were not the 1-row run.

usage: run.sh 2 OUT m4.vllm_batch_ref --spec spec.json [--ref-tokens 96] [--lane-steps 48]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Sequence

T0 = time.monotonic()
CHECKPOINT = Path("/data/models/Qwen3.8-Flash-Next")
CACHE_ROOT = Path("/data/models/qwen38-cache")
LANES = 2  # the W15 serve's --max-num-seqs
MODES = ("greedy", "sampled")


def log(event: str, **kw: Any) -> None:
    print(json.dumps({"since": round(time.monotonic() - T0, 1), "event": event, **kw}, default=str), flush=True)


def serve_pool_pages(max_model_len: int, max_num_seqs: int, block_size: int) -> int:
    """The serve's paged QSA pool in blocks: the plugin's ``get_num_available_blocks_tt`` for this model (no MambaSpec,
    no sliding window, no speculation): ``ceil((get_max_tokens_all_users + block_size x seqs) / block_size)``, the
    model's tokens being ``qwen38_vllm.paged_pool_tokens`` (W15: 32704 x 2 -> 34 blocks of 2048)."""

    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm import paged_pool_tokens

    seqs = max(int(max_num_seqs), 1)
    tokens = paged_pool_tokens(int(max_model_len), seqs) + int(block_size) * seqs
    return math.ceil(tokens / int(block_size))


def serve_chain_setup(context: int, max_num_seqs: int, environ=os.environ) -> dict[str, Any]:
    """The serve's pool geometry exported through the chain's environment (as ``qwen38_vllm.configure_paged_pool``
    does) for the build of ``context`` rows at its context limit (the serve script's default ``--max-model-len``)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa_paged
    from models.demos.blackhole.qwen38_flash_next.ttnn.builder import Qwen38ResidentContext

    max_model_len = Qwen38ResidentContext(context).context_limit
    if not qsa_paged.paged_from_env():
        return {"paged": False, "max_model_len": max_model_len}
    page_size = qsa_paged.page_size_from_env()
    pages = serve_pool_pages(max_model_len, max_num_seqs, page_size)
    environ[qsa_paged.PAGE_SIZE_ENV] = str(page_size)
    environ[qsa_paged.POOL_PAGES_ENV] = str(pages)
    return {"paged": True, "max_model_len": max_model_len, "page_size": page_size, "pool_pages": pages}


def reference_pair(
    requests: Sequence[dict[str, Any]],
    *,
    session,
    lanes,
    allocator,
    chain_blocks: Callable[[Sequence[int]], None],
    sampling_request: Callable[[int], Any],
    ref_tokens: int,
    lane_steps: int,
) -> dict[str, Any]:
    """One pair's references and lane runs. Per mode, per lane: the request on fresh blocks (``allocator`` None: the
    flat lanes, the chain's own caches), ``n`` tokens, the import into the lane, the 1-row reference continued on the
    same blocks (it writes only rows past the import, which the lane rewrites before it reads them); then
    ``lane_steps`` batched steps and the lanes' tokens against the references."""

    residue = len(requests[0]["ids"]) % 4
    extra = [1 + ((residue - len(r["ids"])) % 4) for r in requests]  # n_X: the lanes share P mod 4
    tail = max(extra) + max(ref_tokens, lane_steps) + 4
    entry: dict[str, Any] = {"n": extra, "requests": []}
    for spec, n in zip(requests, extra):
        entry["requests"].append({"label": spec["label"], "prompt_tokens": len(spec["ids"]), "seed": spec["seed"]})
    for mode in MODES:
        claimed = []
        for lane, (spec, n) in enumerate(zip(requests, extra)):
            ids = list(spec["ids"])
            block_ids = None
            if allocator is not None:
                block_ids = allocator.claim(len(ids) + tail)
                claimed.append(block_ids)
                chain_blocks(block_ids)
            sampled = mode == "sampled"
            request = sampling_request(int(spec["seed"])) if sampled else None
            session.reset()
            started = time.perf_counter()
            first = session.complete(ids, n, stop_ids=(), sampling=request)
            prefill_s = time.perf_counter() - started
            policy = session.sampling.device_policy_of(request) if sampled else None
            lanes.import_from_chain(
                lane, session, slot=0, request=request, policy=policy,
                prompt_tokens=len(ids) if sampled else 0, block_ids=block_ids)  # fmt: skip
            # the 1-row reference: a fresh request of the same seed (its uniform stream from the start), on the
            # session's prompt-end snapshot
            again = sampling_request(int(spec["seed"])) if sampled else None
            ref = session.complete(ids, ref_tokens, stop_ids=(), sampling=again)
            if list(ref.token_ids[:n]) != list(first.token_ids):
                raise RuntimeError(f"{spec['label']} lane {lane} {mode}: the import prefix differs from the reference")
            record = entry["requests"][lane]
            record[f"{mode}_1row"] = list(ref.token_ids)
            record[f"{mode}_prefill_s"] = round(prefill_s, 2)
            record[f"{mode}_tps"] = ref.tokens_per_second
            if block_ids is not None:
                record[f"{mode}_blocks"] = list(block_ids)
        # the records as imported; the lanes run on their device state
        for lane, record in enumerate(lanes.records):
            lanes.records[lane] = replace(record, produced=[], emitted=set(record.emitted))
        lanes.begin()
        for _ in range(lane_steps):
            lanes.step()
        equal = []
        for lane, record in enumerate(lanes.records):
            tokens = list(record.produced)
            request_entry = entry["requests"][lane]
            request_entry[f"{mode}_lanes"] = tokens
            want = request_entry[f"{mode}_1row"][extra[lane] : extra[lane] + len(tokens)]
            request_entry[f"{mode}_lanes_equal_1row"] = tokens == want
            equal.append(tokens == want)
        log("lanes", mode=mode, equal=equal)
        for lane in range(len(requests)):
            lanes.release_lane(lane)
        for block_ids in claimed:
            allocator.release(block_ids)
    return entry


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", nargs="?", default="device")
    parser.add_argument("--out", required=True)
    parser.add_argument("--spec", required=True)
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--ref-tokens", type=int, default=96)
    parser.add_argument("--lane-steps", type=int, default=48)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    setup = serve_chain_setup(args.context, LANES)
    log("serve-setup", **setup)

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_sampling as sampling_step
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_build import (
        Qwen38ChainConfig, build_chain, cache_layout, chain_plan, check_chain, open_chain_mesh, prepare_chain_cpu)
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession, resolve_route
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm  # noqa: F401  (before _batch: circular)
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm_batch import vllm_chain_lanes
    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa_paged
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
    from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import Qwen38SamplingParameters

    spec = json.loads(Path(args.spec).read_text())
    profile_name = f"p150-x2-tp{TP_SIZE}"
    config = Qwen38ChainConfig(
        checkpoint=CHECKPOINT,
        **cache_layout(CACHE_ROOT, f"c{args.context}-{profile_name}"),
        tp=TP_SIZE, allocated_context=args.context, prefill_mode="chunked", sampling=True,
        device_sampler=True, mtp=None, verify_locks=False)  # fmt: skip
    plan = chain_plan(config)
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    identity = runtime_admission.checkout_identity()
    report: dict[str, Any] = {"load_at_start": os.getloadavg(), "setup": setup, "pairs": []}

    def save() -> None:
        (out / "refs.json").write_text(json.dumps(report, indent=1, default=str))

    def sampling_request(seed: int) -> Any:
        params = Qwen38SamplingParameters(temperature=0.7, top_p=0.8, top_k=20, presence_penalty=0.0, seed=seed)
        return sampling_step.Qwen38SamplingRequest(params)

    prepared = prepare_chain_cpu(config, physical_ids=profile.route, identity=identity, marker=lambda p: log(p))
    mesh, _ = open_chain_mesh(plan, profile, marker=lambda p: log(p))
    lanes = vllm_chain_lanes(LANES)
    chain = None
    try:
        chain = build_chain(plan, prepared, mesh, marker=lambda p: log(p), lanes=lanes)
        session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
        check_chain(plan, chain, session)
        report["resident_expert_layers"] = len((chain.expert_residency or {}).get("resident", []))
        log("ready", resident=report["resident_expert_layers"])
        model = chain.built_target.model
        allocator = None
        if lanes.paged:
            allocator = qsa_paged.Qwen38QSABlockAllocator(model.paged_chain.paging)

        for pair in spec["pairs"]:
            entry = reference_pair(
                [pair["a"], pair["b"]], session=session, lanes=lanes, allocator=allocator,
                chain_blocks=model.paged_chain.write if lanes.paged else (lambda ids: None),
                sampling_request=sampling_request, ref_tokens=args.ref_tokens, lane_steps=args.lane_steps)  # fmt: skip
            report["pairs"].append({"name": pair["name"], "load": os.getloadavg(), **entry})
            log("pair", name=pair["name"])
            save()
    except BaseException:
        import traceback

        report["error"] = traceback.format_exc()
        traceback.print_exc()
        sys.stdout.flush()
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
