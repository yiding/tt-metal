# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Expert-parallel balance at EP2 (TP2, 1x2): how evenly the routed-expert work splits across the two cards (U13).

Measurement only; nothing here changes the model.

``capture`` (CPU, no device): the CPU oracle (``qwen38_numerics.Oracle``, exact BF4 experts) teacher-forced over
prompts, recording every MoE layer's top-10 expert ids per row -> ``<out>/<name>.pt`` (``idx`` int16 [48, S, 10],
``tokens``, ``prompt_tokens``). Names: an acceptance record (prompt + its generated ids), ``long<N>``
(``qwen38_numerics.long_prompt_ids``), ``doc<N>`` (the ``document`` prompt repeated to N tokens: the profile's
streamed prompt).

``analyze`` (CPU): per layer and per step / chunk, the expert-token assignments and the distinct active experts on
each card under the TP2 assignment (card = expert // 256; the device runs two 128-expert group calls per card), for
decode (1 row), MTP verify (5 rows), 128-row chunks and 2048-row slabs; against the uniform-random expectation
(Monte Carlo of uniform top-10-of-512 rows) and against static re-assignments.

``profile`` (CPU): the device profiler's per-chip program records of a ``qwen38_tp2_profile.py`` run
(``programs.jsonl`` + ``names.json``): per MoE call, per chip, the moe_compute time, the other MoE kernels, the
reduce-scatter time and the per-chip elapsed time from the hidden all-gather to the reduce-scatter; with ``--routing``
(a ``capture`` of the same prompt) the per-call assigned rows / active experts of each card next to them, and a
least-squares cost model of one moe_compute group call.

``bench`` (device, one card): ``ttnn.experimental.moe_compute`` on one card with a controlled routing (number of
active experts, rows), timed by back-to-back replays; and whether the packing accepts intermediate 320.

    python -m models.demos.blackhole.qwen38_flash_next.tools.qwen38_expert_balance capture --names json long4096 --out D
    python -m models.demos.blackhole.qwen38_flash_next.tools.qwen38_expert_balance analyze --captures D --out report.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

LAYERS = 48
EXPERTS = 512
TOP_K = 10
CARDS = 2
GROUP = 128
ACCEPTANCE = Path(__file__).resolve().parent / "acceptance" / "greedy-prompts.jsonl"
NUMERICS_SET = (
    "chat", "code", "document", "fact", "json", "list", "math", "multilingual", "prose", "refactor", "sky", "story",
    "summary",
)


def _log(event: str, **values: Any) -> None:
    print(json.dumps({"t": round(time.time(), 3), "event": event, **values}, default=str), flush=True)


def acceptance_records() -> dict[str, dict[str, Any]]:
    return {r["prompt"]: r for r in (json.loads(line) for line in ACCEPTANCE.read_text().splitlines() if line.strip())}


def sequence_for(name: str) -> tuple[list[int], int]:
    """(tokens, prompt length) of a capture name."""

    records = acceptance_records()
    if name in records:
        record = records[name]
        prompt = [int(t) for t in record["prompt_token_ids"]]
        return prompt + [int(t) for t in record["generated_token_ids"]], len(prompt)
    if name.startswith("long") and name[4:].isdigit():
        from models.demos.blackhole.qwen38_flash_next.tools.qwen38_numerics import long_prompt_ids

        ids = long_prompt_ids(int(name[4:]))
        return ids, len(ids)
    if name.startswith("doc") and name[3:].isdigit():
        length = int(name[3:])
        document = [int(t) for t in records["document"]["prompt_token_ids"]]
        ids = (document * (length // len(document) + 1))[:length]
        return ids, len(ids)
    raise SystemExit(f"unknown capture name {name!r}")


# ----------------------------------------------------------------------------------------------------------- capture


def run_capture(args: argparse.Namespace) -> None:
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_numerics import Oracle
    from models.demos.blackhole.qwen38_flash_next.tt import moe as tt_moe

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    oracle = Oracle(args.precision, threads=args.threads, cpu_threads=args.cpu_threads)
    recorded: dict[int, list[torch.Tensor]] = defaultdict(list)
    original_route = tt_moe.Qwen38MoE.route

    def route(self, hidden_states):
        routing = original_route(self, hidden_states)
        prefix = self.weights.prefix
        if prefix.startswith("model.language_model.layers."):
            recorded[int(prefix.split(".")[3])].append(routing.indices.reshape(-1, TOP_K).to(torch.int16).clone())
        return routing

    tt_moe.Qwen38MoE.route = route
    for name in args.names:
        path = out / f"{name}.pt"
        if path.exists() and not args.force:
            _log("capture_skip", name=name)
            continue
        tokens, prompt_tokens = sequence_for(name)
        recorded.clear()
        started = time.monotonic()
        state = None
        for start in range(0, len(tokens), args.chunk):
            _, state = oracle.forward(tokens[start : start + args.chunk], state)
            _log("capture_chunk", name=name, start=start, seconds=round(time.monotonic() - started, 1))
        idx = torch.stack([torch.cat(recorded[layer]) for layer in range(LAYERS)])
        if idx.shape[1] != len(tokens):
            raise RuntimeError(f"{name}: captured {idx.shape[1]} rows for {len(tokens)} tokens")
        torch.save(
            {"name": name, "tokens": tokens, "prompt_tokens": prompt_tokens, "idx": idx, "precision": args.precision,
             "seconds": round(time.monotonic() - started, 1)},
            path,
        )
        _log("capture_done", name=name, tokens=len(tokens), seconds=round(time.monotonic() - started, 1))
    tt_moe.Qwen38MoE.route = original_route


# ----------------------------------------------------------------------------------------------------------- routing


def card_of(expert: torch.Tensor, assignment: torch.Tensor | None = None) -> torch.Tensor:
    """The card of each expert id: ``assignment[expert]`` or the TP2 default ``expert // 256``."""

    return assignment[expert.long()] if assignment is not None else expert.long() // (EXPERTS // CARDS)


def window_loads(idx: torch.Tensor, assignment: torch.Tensor | None = None, *, by_group: bool = False):
    """``idx`` [..., W, 10] expert ids of one window (W rows) -> per card (or per 128-expert group when ``by_group``)
    (assignments [..., C], distinct active experts [..., C], sum over active experts of ceil(rows_e / 32) [..., C])."""

    lead = idx.shape[:-2]
    flat = idx.reshape(-1, idx.shape[-2] * idx.shape[-1]).long()
    counts = torch.zeros(flat.shape[0], EXPERTS, dtype=torch.int32)
    counts.scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.int32))
    if by_group:
        owner = torch.arange(EXPERTS) // GROUP
        parts = EXPERTS // GROUP
    else:
        owner = card_of(torch.arange(EXPERTS), assignment)
        parts = CARDS
    onehot = torch.nn.functional.one_hot(owner, parts).to(torch.int32)  # [512, C]
    assigned = counts @ onehot
    active = (counts > 0).to(torch.int32) @ onehot
    tiles = ((counts + 31) // 32) @ onehot
    shape = (*lead, parts)
    return assigned.reshape(shape), active.reshape(shape), tiles.reshape(shape)


def uniform_idx(windows: int, rows: int, generator: torch.Generator) -> torch.Tensor:
    """Uniform top-10-of-512 rows (distinct experts per row): [windows, rows, 10]."""

    scores = torch.rand(windows * rows, EXPERTS, generator=generator)
    return scores.topk(TOP_K, dim=-1).indices.reshape(windows, rows, TOP_K)


def ratio_stats(values: torch.Tensor) -> dict[str, float]:
    """``values`` [N, C] per window and card -> max/mean ratio statistics and the max card's mean."""

    values = values.to(torch.float64)
    mean = values.mean(-1)
    keep = mean > 0
    ratio = values.max(-1).values[keep] / mean[keep]
    q = torch.quantile(ratio, torch.tensor([0.5, 0.9, 0.99], dtype=torch.float64)).tolist() if ratio.numel() else [0] * 3
    return {
        "n": int(ratio.numel()),
        "max_card_mean": round(float(values.max(-1).values.mean()), 3),
        "min_card_mean": round(float(values.min(-1).values.mean()), 3),
        "ratio_mean": round(float(ratio.mean()), 4) if ratio.numel() else 0.0,
        "ratio_p50": round(q[0], 4),
        "ratio_p90": round(q[1], 4),
        "ratio_p99": round(q[2], 4),
    }


def load_captures(directory: Path) -> dict[str, dict[str, Any]]:
    return {path.stem: torch.load(path) for path in sorted(directory.glob("*.pt"))}


def scenario_windows(captures: dict[str, dict[str, Any]], scenario: str) -> torch.Tensor:
    """All windows of a scenario as [48, N, W, 10]: decode = each generated row; mtp5 = 5 consecutive generated rows
    (the verify rows: the accepted token + 4 drafts, approximated by the greedy continuation); chunk128 / slab2048 =
    consecutive prompt rows (complete windows only)."""

    parts = []
    for name, capture in captures.items():
        idx = capture["idx"]
        prompt = capture["prompt_tokens"]
        if scenario == "decode":
            gen = idx[:, prompt:]  # the generated rows: one decode step each
            parts.append(gen.unsqueeze(2))
        elif scenario == "mtp5":
            gen = idx[:, prompt:]
            n = gen.shape[1] // 5
            if n:
                parts.append(gen[:, : n * 5].reshape(LAYERS, n, 5, TOP_K))
        else:
            width = {"chunk128": 128, "slab2048": 2048}[scenario]
            n = prompt // width
            if n:
                parts.append(idx[:, : n * width].reshape(LAYERS, n, width, TOP_K))
    return torch.cat(parts, dim=1) if parts else torch.empty(LAYERS, 0, 1, TOP_K, dtype=torch.int16)


SCENARIOS = {"decode": 1, "mtp5": 5, "chunk32": 32, "chunk128": 128, "slab2048": 2048}


def balance_report(captures, assignment=None, *, uniform_windows: int = 4000, seed: int = 0) -> dict[str, Any]:
    generator = torch.Generator().manual_seed(seed)
    report: dict[str, Any] = {}
    for scenario, width in SCENARIOS.items():
        if scenario == "chunk32":
            # 32-row windows of prompt rows: the short-prompt chunk and the device's per-32-row granularity
            parts = []
            for capture in captures.values():
                n = capture["prompt_tokens"] // 32
                if n:
                    parts.append(capture["idx"][:, : n * 32].reshape(LAYERS, n, 32, TOP_K))
            if not parts:
                continue
            windows = torch.cat(parts, dim=1)
        else:
            windows = scenario_windows(captures, scenario)
        if windows.shape[1] == 0:
            continue
        assigned, active, tiles = window_loads(windows, assignment)
        n = max(1, min(uniform_windows, 200_000 // width))
        u_assigned, u_active, u_tiles = window_loads(uniform_idx(n, width, generator))
        per_layer = [ratio_stats(assigned[layer])["ratio_mean"] for layer in range(LAYERS)]
        report[scenario] = {
            "rows": width,
            "windows_per_layer": int(windows.shape[1]),
            "assignments": ratio_stats(assigned.reshape(-1, CARDS)),
            "active_experts": ratio_stats(active.reshape(-1, CARDS)),
            "tiles32": ratio_stats(tiles.reshape(-1, CARDS)),
            "uniform_assignments": ratio_stats(u_assigned),
            "uniform_active_experts": ratio_stats(u_active),
            "per_layer_assignment_ratio_mean": per_layer,
            # the share of card 1 over all windows of a layer: a persistent per-layer tilt (static, fixable by
            # re-assignment) vs per-window noise
            "per_layer_card1_share": [
                round(float(assigned[layer, :, 1].sum() / assigned[layer].sum()), 4) for layer in range(LAYERS)
            ],
        }
    return report


def expert_frequencies(captures, names=None) -> torch.Tensor:
    """[48, 512] assignment counts over the prompt rows of the given captures (all when None)."""

    counts = torch.zeros(LAYERS, EXPERTS, dtype=torch.float64)
    for name, capture in captures.items():
        if names is not None and name not in names:
            continue
        idx = capture["idx"].long().reshape(LAYERS, -1)
        counts.scatter_add_(1, idx, torch.ones_like(idx, dtype=torch.float64))
    return counts


def balanced_assignment(frequency: torch.Tensor) -> torch.Tensor:
    """A static expert -> card assignment per layer [48, 512] from expert frequencies: greedy longest-processing-time
    with 256 experts per card (the hottest expert to the lighter card while it has room)."""

    out = torch.empty(LAYERS, EXPERTS, dtype=torch.long)
    per_card = EXPERTS // CARDS
    for layer in range(LAYERS):
        order = torch.argsort(frequency[layer], descending=True).tolist()
        load = [0.0] * CARDS
        room = [per_card] * CARDS
        for expert in order:
            card = min((c for c in range(CARDS) if room[c]), key=lambda c: load[c])
            out[layer, expert] = card
            load[card] += float(frequency[layer, expert])
            room[card] -= 1
    return out


def layer_balance(captures, assignments: dict[str, torch.Tensor | None], scenario: str) -> dict[str, Any]:
    """Per assignment: the scenario's assignments / active-experts ratio (mean over layers and windows)."""

    windows = scenario_windows(captures, scenario)
    out = {}
    for label, assignment in assignments.items():
        rows = []
        for layer in range(LAYERS):
            a = None if assignment is None else assignment[layer]
            assigned, active, tiles = window_loads(windows[layer], a)
            rows.append((ratio_stats(assigned)["ratio_mean"], ratio_stats(active)["ratio_mean"], ratio_stats(tiles)["ratio_mean"]))
        out[label] = {
            "assignments_ratio": round(sum(r[0] for r in rows) / LAYERS, 4),
            "active_ratio": round(sum(r[1] for r in rows) / LAYERS, 4),
            "tiles32_ratio": round(sum(r[2] for r in rows) / LAYERS, 4),
        }
    return out


def device_decode_captures(root: Path) -> dict[str, dict[str, Any]]:
    """The TP2 device's own decode routing (``qwen38_numerics.py device --capture-routing``: per prompt
    ``routing.pt``, positions from the last prompt row on) as captures with prompt_tokens = 1."""

    out = {}
    for path in sorted(root.glob("**/routing.pt")):
        value = torch.load(path)
        tensors = value["tensors"]
        idx = torch.stack([tensors[f"{layer}.router_idx"] for layer in range(LAYERS)]).to(torch.int16)
        out[str(path.parent.relative_to(root))] = {"idx": idx, "prompt_tokens": 1, "tokens": value["meta"]["tokens"]}
    return out


def run_analyze(args: argparse.Namespace) -> None:
    captures = load_captures(Path(args.captures))
    _log("captures", names={k: (len(v["tokens"]), v["prompt_tokens"]) for k, v in captures.items()})
    report: dict[str, Any] = {"captures": {k: [len(v["tokens"]), v["prompt_tokens"]] for k, v in captures.items()}}
    report["oracle"] = balance_report(captures)
    if args.device_routing:
        device = device_decode_captures(Path(args.device_routing))
        report["device_decode"] = {k: v for k, v in balance_report(device).items() if k in ("decode", "mtp5")}
    # static re-assignment: fitted on one half of the prompts, scored on the other (and on all, in-sample)
    names = sorted(captures)
    fit_names = [n for n in names if n in args.fit] if args.fit else names[::2]
    test_names = [n for n in names if n not in fit_names]
    frequency = expert_frequencies(captures, fit_names)
    balanced = balanced_assignment(frequency)
    in_sample = balanced_assignment(expert_frequencies(captures))
    interleaved = (torch.arange(EXPERTS) % CARDS).unsqueeze(0).repeat(LAYERS, 1)
    test = {n: captures[n] for n in test_names}
    report["static"] = {"fit": fit_names, "test": test_names}
    for scenario in ("decode", "mtp5", "chunk128", "slab2048"):
        report["static"][scenario] = {
            "test": layer_balance(test, {"contiguous": None, "interleaved": interleaved, "balanced_fit": balanced}, scenario),
            "all_in_sample": layer_balance(captures, {"contiguous": None, "balanced_in_sample": in_sample}, scenario),
        }
    report["frequency_top"] = {
        str(layer): {
            "top8_share": round(float(frequency[layer].topk(8).values.sum() / frequency[layer].sum()), 4),
            "card1_share": round(float(frequency[layer, 256:].sum() / frequency[layer].sum()), 4),
        }
        for layer in range(LAYERS)
    }
    Path(args.out).write_text(json.dumps(report, indent=1))
    print_report(report)


def print_report(report: dict[str, Any]) -> None:
    def row(label, s, u=None):
        text = f"  {label:22} max-card {s['max_card_mean']:8.2f} min {s['min_card_mean']:8.2f}  max/mean mean {s['ratio_mean']:.3f} p50 {s['ratio_p50']:.3f} p90 {s['ratio_p90']:.3f} p99 {s['ratio_p99']:.3f}"
        if u is not None:
            text += f"   | uniform mean {u['ratio_mean']:.3f} p90 {u['ratio_p90']:.3f} max-card {u['max_card_mean']:.2f}"
        print(text)

    for source in ("oracle", "device_decode"):
        if source not in report:
            continue
        print(f"== {source}")
        for scenario, s in report[source].items():
            print(f" {scenario} ({s['rows']} rows, {s['windows_per_layer']} windows/layer)")
            row("assignments", s["assignments"], s["uniform_assignments"])
            row("active experts", s["active_experts"], s["uniform_active_experts"])
            row("ceil(rows/32) tiles", s["tiles32"])
    print("== static re-assignment (mean over layers of the mean max/mean ratio)")
    for scenario in ("decode", "mtp5", "chunk128", "slab2048"):
        for part, values in report["static"][scenario].items():
            print(f" {scenario:9} {part:14} " + "  ".join(f"{k}: a {v['assignments_ratio']:.3f} e {v['active_ratio']:.3f} t {v['tiles32_ratio']:.3f}" for k, v in values.items()))


# ----------------------------------------------------------------------------------------------------------- profile


def moe_calls(directory: Path, phase: str) -> list[dict[str, Any]]:
    """Per MoE layer call of ``phase`` in a ``qwen38_tp2_profile.py --profile`` run, delimited by its reduce-scatter
    (``moe:forward``): per chip the moe_compute programs in order (the expert-rows path runs two programs per call:
    the rows / compute program, then the place program), the other MoE kernels' sum, the reduce-scatter time and the
    span from the first moe_compute start to the reduce-scatter start (chip clock; ns at 1.35 GHz)."""

    names = {int(k): v for k, v in json.loads((directory / "names.json").read_text()).items()}
    programs: dict[tuple, dict[int, dict]] = defaultdict(dict)
    with open(directory / "programs.jsonl") as handle:
        for line in handle:
            if f'"p": "{phase}"' not in line:
                continue
            record = json.loads(line)
            programs[(record["r"], record["id"], record.get("t") or 0, record.get("n") or 0)][record["c"]] = record
    calls = []
    current: dict[str, Any] | None = None
    occurrences: dict[str, int] = defaultdict(int)
    for key in sorted(programs):
        chips = programs[key]
        if len(chips) != CARDS:
            continue
        op, site, _inner, fused, layer = names.get(key[1], ["?", "?", "?", None, None])
        op = op.rsplit(".", 1)[-1]
        moe_site = site.split(":")[0] == "moe" or fused in ("router_tail", "shared_expert", "moe_post", "moe_dense")
        if not moe_site:
            continue
        if current is None:
            current = {"layer": layer, "mc": [[] for _ in range(CARDS)], "other": [0] * CARDS, "first": [None] * CARDS}
        if op == "moe_compute":
            for c in range(CARDS):
                current["mc"][c].append(chips[c]["d"])
                if current["first"][c] is None:
                    current["first"][c] = chips[c]["s"]
        elif op == "reduce_scatter_minimal_async" and site == "moe:forward":
            current["rs"] = [chips[c]["d"] for c in range(CARDS)]
            current["span"] = [
                None if current["first"][c] is None else (chips[c]["s"] - current["first"][c]) / 1.35 for c in range(CARDS)
            ]
            current["layer"] = current["layer"] or layer
            current["occurrence"] = occurrences[current["layer"]]
            occurrences[current["layer"]] += 1
            del current["first"]
            calls.append(current)
            current = None
        else:
            for c in range(CARDS):
                current["other"][c] += chips[c]["d"]
    return calls


def call_routing_features(idx_rows: torch.Tensor, card: int) -> list[tuple[int, int, int]]:
    """Per group slot of ``card`` (groups 2*card, 2*card+1): (active experts, assignments, sum ceil(rows_e/32))."""

    assigned, active, tiles = window_loads(idx_rows.unsqueeze(0), by_group=True)
    return [(int(active[0, g]), int(assigned[0, g]), int(tiles[0, g])) for g in (2 * card, 2 * card + 1)]


def least_squares(rows: list[tuple[float, ...]], targets: list[float]) -> tuple[list[float], float]:
    x = torch.tensor(rows, dtype=torch.float64)
    y = torch.tensor(targets, dtype=torch.float64)
    coef = torch.linalg.lstsq(x, y.unsqueeze(1)).solution.squeeze(1)
    residual = y - x @ coef
    r2 = 1 - float((residual**2).sum() / ((y - y.mean()) ** 2).sum())
    return [round(float(c), 3) for c in coef], round(r2, 4)


def run_profile(args: argparse.Namespace) -> None:
    directory = Path(args.dir)
    report: dict[str, Any] = {"dir": str(directory)}
    for phase in args.phases:
        calls = moe_calls(directory, phase)
        summary = {"calls": len(calls)}
        complete = [c for c in calls if "rs" in c and c["mc"][0]]
        ms = lambda v: round(v / 1e6, 3)  # noqa: E731
        mc = [[sum(c["mc"][k]) for k in range(CARDS)] for c in complete]
        summary["moe_compute_ms_per_chip"] = [ms(sum(m[k] for m in mc)) for k in range(CARDS)]
        summary["moe_compute_ms_max_min"] = [ms(sum(max(m) for m in mc)), ms(sum(min(m) for m in mc))]
        summary["moe_compute_abs_diff_ms"] = ms(sum(abs(m[0] - m[1]) for m in mc))
        summary["rs_ms_per_chip"] = [ms(sum(c["rs"][k] for c in complete)) for k in range(CARDS)]
        summary["rs_ms_max_min"] = [ms(sum(max(c["rs"]) for c in complete)), ms(sum(min(c["rs"]) for c in complete))]
        summary["other_moe_ms_per_chip"] = [ms(sum(c["other"][k] for c in complete)) for k in range(CARDS)]
        # the chip with less moe_compute waits in the reduce-scatter: RS(fast chip) - RS(slow chip) vs mc difference
        x = [(m[1] - m[0]) / 1e3 for m in mc]
        y = [(c["rs"][0] - c["rs"][1]) / 1e3 for c in complete]
        if len(x) > 2:
            t = torch.tensor([x, y], dtype=torch.float64)
            summary["corr_mcdiff_rsdiff"] = round(float(torch.corrcoef(t)[0, 1]), 4)
            summary["slope_rsdiff_per_mcdiff"] = least_squares([(v, 1.0) for v in x], y)[0]
        # per chip: first moe_compute start -> reduce-scatter start, minus moe_compute (the tilize / reduce kernels
        # after it plus dispatch gaps; profiler reads in
        # eager phases make the tail long, hence the median)
        summary["span_minus_moe_compute_us_median"] = [
            round(statistics.median([(c["span"][k] - sum(c["mc"][k])) / 1e3 for c in complete if c["span"][k]] or [0]), 2)
            for k in range(CARDS)
        ]
        report[phase] = summary
        if args.routing and phase.startswith(("streamed-", "decode-")):
            report[phase]["cost_model"] = cost_model(phase, complete, args)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


def cost_model(phase: str, calls: list[dict[str, Any]], args: argparse.Namespace) -> dict[str, Any]:
    """Per group call: the compute program's duration (and the place program's) against the routed rows of that
    call's group (from a capture of the same prompt) -> least-squares ``a + b * active + c * assignments`` (and with
    ceil(rows/32) tiles)."""

    capture = torch.load(args.routing)
    idx = capture["idx"]
    samples = []  # (active, assigned, tiles, compute_ns, place_ns, chip)
    if phase.startswith("streamed-"):
        per_layer: dict[str, list] = defaultdict(list)
        for call in calls:
            per_layer[call["layer"]].append(call)
        for layer_name, layer_calls in per_layer.items():
            slabs = [c for c in layer_calls if len(c["mc"][0]) == 4 * (args.slab // 128)]
            if len(slabs) != len(capture["tokens"]) // args.slab:
                continue
            layer = int(layer_name.split(":")[1])
            for slab_index, call in enumerate(slabs):
                for block in range(args.slab // 128):
                    start = slab_index * args.slab + block * 128
                    rows = idx[layer, start : start + 128]
                    for card in range(CARDS):
                        features = call_routing_features(rows, card)
                        for slot in range(2):
                            compute = call["mc"][card][block * 4 + slot * 2]
                            place = call["mc"][card][block * 4 + slot * 2 + 1]
                            samples.append((*features[slot], compute, place, card, layer, (layer, slab_index)))
    else:
        # decode: occurrence s of a resident layer = decode step s at position first + s; the offset is chosen by fit
        best = None
        for offset in range(-2, 3):
            trial = []
            for call in calls:
                layer = int(call["layer"].split(":")[1])
                position = args.decode_first + offset + call["occurrence"]
                if not 0 <= position < idx.shape[1] or len(call["mc"][0]) != 4:
                    continue
                rows = idx[layer, position : position + 1]
                for card in range(CARDS):
                    features = call_routing_features(rows, card)
                    for slot in range(2):
                        trial.append((*features[slot], call["mc"][card][slot * 2], call["mc"][card][slot * 2 + 1], card,
                                      layer, (layer, call["occurrence"])))
            if not trial:
                continue
            _, r2 = least_squares([(1.0, s[0]) for s in trial], [s[3] for s in trial])
            if best is None or r2 > best[0]:
                best = (r2, offset, trial)
        if best is None:
            return {}
        samples = best[2]
        result_offset = best[1]
    out: dict[str, Any] = {"samples": len(samples)}
    if phase.startswith("decode-"):
        out["position_offset"] = result_offset
    compute = [s[3] / 1e3 for s in samples]
    out["compute_us_vs_1_active"] = least_squares([(1.0, s[0]) for s in samples], compute)
    out["compute_us_vs_1_active_assigned"] = least_squares([(1.0, s[0], s[1]) for s in samples], compute)
    out["compute_us_vs_1_active_tiles"] = least_squares([(1.0, s[0], s[2]) for s in samples], compute)
    out["place_us_vs_1_active_assigned"] = least_squares([(1.0, s[0], s[1]) for s in samples], [s[4] / 1e3 for s in samples])
    # a fit without the calls slowed by something other than their routing (> 60 µs above the first fit: the streamed
    # layers' concurrent weight uploads, layer 0), and per layer class / chip that excess (ms)
    x = torch.tensor([(1.0, s[0], s[1]) for s in samples], dtype=torch.float64)
    y = torch.tensor(compute, dtype=torch.float64)
    first = torch.linalg.lstsq(x, y.unsqueeze(1)).solution.squeeze(1)
    keep = (y - x @ first) < 60
    trimmed = torch.linalg.lstsq(x[keep], y[keep].unsqueeze(1)).solution.squeeze(1)
    residual = y[keep] - x[keep] @ trimmed
    out["compute_us_trimmed"] = [[round(float(v), 3) for v in trimmed], round(1 - float((residual**2).sum() / ((y[keep] - y[keep].mean()) ** 2).sum()), 4), int(keep.sum())]
    place_mean = sum(s[4] for s in samples) / len(samples) / 1e3
    excess: dict[str, float] = defaultdict(float)
    per_call: dict[tuple, list[list[float]]] = defaultdict(lambda: [[0.0] * CARDS, [0.0] * CARDS])
    for s, value in zip(samples, y.tolist()):
        predicted = float(trimmed[0] + trimmed[1] * s[0] + trimmed[2] * s[1])
        klass = "layer0" if s[6] == 0 else ("resident" if s[6] < 32 else "streamed/offloaded")
        excess[f"{klass} chip{s[5]}"] += (value - predicted) / 1e3
        per_call[s[7]][0][s[5]] += value + s[4] / 1e3
        per_call[s[7]][1][s[5]] += predicted + place_mean
    out["excess_over_trimmed_ms"] = {k: round(v, 2) for k, v in sorted(excess.items())}
    measured = [v[0][0] - v[0][1] for v in per_call.values()]
    predicted = [v[1][0] - v[1][1] for v in per_call.values()]
    out["per_call_chip_diff"] = {
        "sum_abs_measured_ms": round(sum(abs(v) for v in measured) / 1e3, 2),
        "sum_abs_routing_predicted_ms": round(sum(abs(v) for v in predicted) / 1e3, 2),
        "corr": round(float(torch.corrcoef(torch.tensor([measured, predicted]))[0, 1]), 4) if len(measured) > 2 else None,
        "sign_agree": f"{sum((a > 0) == (b > 0) for a, b in zip(measured, predicted))}/{len(measured)}",
    }
    by_active: dict[int, list[float]] = defaultdict(list)
    for s in samples:
        by_active[s[0]].append(s[3] / 1e3)
    out["compute_us_by_active"] = {
        k: [len(v), round(sum(v) / len(v), 2), round(min(v), 2), round(max(v), 2)] for k, v in sorted(by_active.items())
    }
    return out


# ------------------------------------------------------------------------------------------------------------- bench

HIDDEN = 2560
NOT_LOCAL = 0xFFFF


def bench_routing(rows: int, active: int, per_row: int, experts_per_call: int, generator: torch.Generator):
    """[rows, 10] expert ids: ``active`` local experts (spread evenly over the call's ``experts_per_call``), each row
    taking ``per_row`` of them (cycling, so every active expert is used when rows * per_row >= active), the other
    slots non-local experts (ids >= experts_per_call); plus the scores."""

    idx = torch.empty(rows, TOP_K, dtype=torch.int64)
    cursor = 0
    for row in range(rows):
        local = []
        for _ in range(min(per_row, active)):
            local.append((cursor % active) * experts_per_call // active)  # spread over the call's experts
            cursor += 1
        local = list(dict.fromkeys(local))
        others = torch.randperm(EXPERTS - experts_per_call, generator=generator)[: TOP_K - len(local)] + experts_per_call
        idx[row] = torch.tensor(local + others.tolist())
    scores = torch.softmax(torch.randn(rows, TOP_K, generator=generator), dim=-1)
    return idx, scores


def run_bench(args: argparse.Namespace) -> None:
    import ttnn
    from ttnn.experimental.moe_compute_utils import (
        auto_output_width_shard_dim,
        effective_matmul_ring_size,
        prepare_w0_w1_tensor_for_moe_compute,
        prepare_w2_tensor_for_moe_compute,
    )
    from ttnn.operations.ccl import MoEActivationFunction

    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import ring_shard_maps
    from models.demos.blackhole.qwen38_flash_next.ttnn.moe import moe_compute_output_height_shard_dim
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_reference_corpus import bfp4_round

    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    mesh = ttnn.open_mesh_device(
        ttnn.MeshShape(1, 1), l1_small_size=24576, num_command_queues=1, trace_region_size=args.trace_mb << 20
    )
    results: list[dict[str, Any]] = []
    out_path = Path(args.out)
    try:
        ring = effective_matmul_ring_size(mesh)
        width_dim = auto_output_width_shard_dim(HIDDEN)
        drain = ttnn.experimental.get_moe_tilize_drain_core(mesh, 1, width_dim, HIDDEN)
        drain_cores = ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)})
        for config in args.configs:
            intermediate, experts_per_call = (int(v) for v in config.split("x"))
            label = f"I{intermediate}xE{experts_per_call}"
            started = time.monotonic()
            w01_map, w2_map = ring_shard_maps(HIDDEN, intermediate, ring)
            scale = 0.02
            w0 = (torch.randn(1, experts_per_call, HIDDEN, intermediate) * scale).to(torch.bfloat16)
            w1 = (torch.randn(1, experts_per_call, HIDDEN, intermediate) * scale).to(torch.bfloat16)
            w2 = (torch.randn(1, experts_per_call, intermediate, HIDDEN) * scale).to(torch.bfloat16)
            try:
                packed01 = prepare_w0_w1_tensor_for_moe_compute(w0, w1, 1, experts_per_call, HIDDEN, intermediate, w01_map)
                packed2 = prepare_w2_tensor_for_moe_compute(w2, 1, experts_per_call, intermediate, HIDDEN, w2_map, w01_map)
                configs = ttnn.experimental.get_weight_mem_configs(
                    mesh, num_layers=1, experts_per_device=experts_per_call, hidden_size=HIDDEN,
                    intermediate_size=intermediate, has_bias=False,
                )
                dev01 = ttnn.from_torch(packed01, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh,
                                        memory_config=configs.w0_w1)
                dev2 = ttnn.from_torch(packed2, dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT, device=mesh,
                                       memory_config=configs.w2)
            except Exception as error:  # noqa: BLE001 - the admission answer is the measurement
                results.append({"config": label, "error": f"weights: {type(error).__name__}: {error}"[:600]})
                _log("bench_refused", config=label, stage="weights", error=str(error)[:300])
                continue
            mapping_rows = torch.full((1, EXPERTS), NOT_LOCAL, dtype=torch.int32)
            mapping_rows[0, :experts_per_call] = 0
            mapping = ttnn.from_torch(mapping_rows, device=mesh, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint16,
                                      memory_config=ttnn.DRAM_MEMORY_CONFIG)
            _log("bench_weights", config=label, seconds=round(time.monotonic() - started, 1))
            for case in args.cases:
                rows, active, per_row = (int(v) for v in case.split(":"))
                entry: dict[str, Any] = {"config": label, "rows": rows, "active": active, "per_row": per_row}
                try:
                    idx, scores = bench_routing(rows, active, per_row, experts_per_call, generator)
                    counts = torch.bincount(idx.flatten(), minlength=EXPERTS)[:experts_per_call]
                    entry["active_real"] = int((counts > 0).sum())
                    entry["assigned"] = int(counts.sum())
                    hidden = torch.randn(rows, HIDDEN, generator=generator).to(torch.bfloat16)
                    shape = (1, 1, 1, HIDDEN) if rows == 1 else (1, rows, HIDDEN)
                    sparse = ttnn.from_torch(hidden.reshape(shape), device=mesh, layout=ttnn.ROW_MAJOR_LAYOUT,
                                             dtype=ttnn.bfloat16, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    l1 = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                           ttnn.ShardSpec(drain_cores, [rows, TOP_K], ttnn.ShardOrientation.ROW_MAJOR))
                    idx_dev = ttnn.from_torch(idx.reshape(1, rows, TOP_K).to(torch.int32), device=mesh,
                                              layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.uint16, memory_config=l1)
                    sc_dev = ttnn.from_torch(scores.reshape(1, rows, TOP_K).to(torch.bfloat16), device=mesh,
                                             layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16, memory_config=l1)
                    combine = ttnn.from_torch(torch.zeros(TOP_K, rows, HIDDEN, dtype=torch.bfloat16), device=mesh,
                                              layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16,
                                              memory_config=ttnn.DRAM_MEMORY_CONFIG)
                    height_dim = moe_compute_output_height_shard_dim(rows, matmul_ring_size=ring)

                    def call():
                        outputs = ttnn.experimental.moe_compute(
                            sparse, idx_dev, sc_dev, mapping, dev01, dev2, layer_id=0,
                            output_height_shard_dim=height_dim, intermediate_size=intermediate, has_bias=False,
                            cluster_axis=0, topology=None, num_links=None, mux_core_range_set=None,
                            output_memory_config=ttnn.DRAM_MEMORY_CONFIG, optional_output_tensor=combine,
                            optional_cross_device_semaphore=None, activation_type=MoEActivationFunction.SILU,
                            compute_only=False, num_shared_experts_per_device=0, fp32_dest_acc_en=True,
                        )
                        for index in (0, 1, 2, 4):
                            ttnn.deallocate(outputs[index])

                    call()
                    ttnn.synchronize_device(mesh)
                    if args.check and rows <= 8:
                        got = ttnn.to_torch(combine).float().reshape(TOP_K, rows, HIDDEN)
                        errors = []
                        for row in range(rows):
                            x = hidden[row].float()
                            for k in range(TOP_K):
                                e = int(idx[row, k])
                                if e >= experts_per_call:
                                    continue
                                g = bfp4_round(w0[0, e].T.contiguous()).float()
                                u = bfp4_round(w1[0, e].T.contiguous()).float()
                                d = bfp4_round(w2[0, e].T.contiguous()).float()
                                ref = (torch.nn.functional.silu(g @ x) * (u @ x)) @ d.T
                                out = got[k, row]
                                errors.append(float(torch.corrcoef(torch.stack([out, ref]))[0, 1]))
                        entry["pcc_min"] = round(min(errors), 5) if errors else None
                    # trace: K calls back to back, replayed; per-call device time (two programs + dispatch gaps)
                    for _ in range(2):
                        call()
                    ttnn.synchronize_device(mesh)
                    trace = ttnn.begin_trace_capture(mesh, cq_id=0)
                    for _ in range(args.calls):
                        call()
                    ttnn.end_trace_capture(mesh, trace, cq_id=0)
                    ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                    samples = []
                    for _ in range(args.replays):
                        begin = time.perf_counter()
                        ttnn.execute_trace(mesh, trace, cq_id=0, blocking=True)
                        samples.append((time.perf_counter() - begin) * 1e6 / args.calls)
                    ttnn.release_trace(mesh, trace)
                    samples.sort()
                    entry["us_per_call_median"] = round(samples[len(samples) // 2], 2)
                    entry["us_per_call_min"] = round(samples[0], 2)
                    ttnn.deallocate(sparse)
                    ttnn.deallocate(idx_dev)
                    ttnn.deallocate(sc_dev)
                    ttnn.deallocate(combine)
                except Exception as error:  # noqa: BLE001
                    entry["error"] = f"{type(error).__name__}: {error}"[:600]
                _log("bench", **entry)
                results.append(entry)
                out_path.write_text(json.dumps({"load": os.getloadavg(), "results": results}, indent=1))
            ttnn.deallocate(dev01)
            ttnn.deallocate(dev2)
            ttnn.deallocate(mapping)
    finally:
        ttnn.close_mesh_device(mesh)
    out_path.write_text(json.dumps({"load": os.getloadavg(), "results": results}, indent=1))


# ------------------------------------------------------------------------------------------------------------- gains


class CostModel:
    """moe_compute time of one call (both programs, µs) per (config, rows) from ``bench`` results: least squares on
    [1, active > 0, active, assignments] (the rows' columns that the cases vary), optionally scaled per rows to the
    in-model (profiled) time of the 640x128 call."""

    def __init__(self, bench: list[dict[str, Any]], calibration: dict[int, float] | None = None):
        self.fits: dict[tuple[str, int], list[float]] = {}
        groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        for entry in bench:
            if "us_per_call_median" in entry:
                groups[(entry["config"], entry["rows"])].append(entry)
        for key, entries in groups.items():
            rows = [self.features(e["active_real"], e["assigned"]) for e in entries]
            targets = [e["us_per_call_median"] for e in entries]
            x = torch.tensor(rows, dtype=torch.float64)
            y = torch.tensor(targets, dtype=torch.float64)
            # ridge-free least squares; the columns the cases do not vary (A == E at one row) are dropped by lstsq
            self.fits[key] = torch.linalg.lstsq(x, y.unsqueeze(1), driver="gelsd").solution.squeeze(1).tolist()
        self.calibration = calibration or {}

    @staticmethod
    def features(active, assigned):
        return [1.0, 1.0 if active > 0 else 0.0, float(active), float(assigned)]

    def has(self, config: str, rows: int) -> bool:
        return (config, rows) in self.fits

    def __call__(self, config: str, rows: int, active: torch.Tensor, assigned: torch.Tensor) -> torch.Tensor:
        c = self.fits[(config, rows)]
        active = active.to(torch.float64)
        value = c[0] + c[1] * (active > 0).to(torch.float64) + c[2] * active + c[3] * assigned.to(torch.float64)
        return value * self.calibration.get(rows, 1.0)


def group_loads(windows: torch.Tensor, assignment: torch.Tensor | None, groups_per_card: int):
    """[N, W, 10] windows of one layer -> per card and group (the card's experts split into ``groups_per_card``
    groups by ascending id) (active [N, C, G], assignments [N, C, G])."""

    flat = windows.reshape(windows.shape[0], -1).long()
    counts = torch.zeros(flat.shape[0], EXPERTS, dtype=torch.int32)
    counts.scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.int32))
    card = card_of(torch.arange(EXPERTS), assignment)
    group = torch.empty(EXPERTS, dtype=torch.long)
    for c in range(CARDS):
        members = torch.nonzero(card == c).flatten()  # ascending ids
        group[members] = c * groups_per_card + torch.arange(members.numel()) * groups_per_card // members.numel()
    onehot = torch.nn.functional.one_hot(group, CARDS * groups_per_card).to(torch.int32)
    active = ((counts > 0).to(torch.int32) @ onehot).reshape(-1, CARDS, groups_per_card)
    assigned = (counts @ onehot).reshape(-1, CARDS, groups_per_card)
    return active, assigned


def layer_costs(model: CostModel, windows: torch.Tensor, rows: int, static: torch.Tensor | None) -> dict[str, torch.Tensor]:
    """Per window of one layer, the moe_compute time (µs) of the slower card under each option."""

    out: dict[str, torch.Tensor] = {}
    active, assigned = group_loads(windows, None, 2)
    per_card = model("I640xE128", rows, active, assigned).sum(-1)  # [N, C]
    out["ep_current"] = per_card.max(-1).values
    out["ep_ideal_balance"] = per_card.mean(-1)
    if static is not None:
        s_active, s_assigned = group_loads(windows, static, 2)
        out["ep_static"] = model("I640xE128", rows, s_active, s_assigned).sum(-1).max(-1).values
    # TP-split experts: each card holds all 512 experts at intermediate 320, four 128-expert calls (or two 256)
    if model.has("I320xE128", rows):
        out["tp_320x128"] = model("I320xE128", rows, active.reshape(-1, 4), assigned.reshape(-1, 4)).sum(-1)
    c_active, c_assigned = group_loads(windows, None, 1)
    if model.has("I320xE256", rows):
        out["tp_320x256"] = model("I320xE256", rows, c_active.reshape(-1, 2), c_assigned.reshape(-1, 2)).sum(-1)
    if model.has("I640xE256", rows):
        merged = model("I640xE256", rows, c_active.squeeze(-1), c_assigned.squeeze(-1))  # [N, C]
        out["ep_one_256_call"] = merged.max(-1).values
        if static is not None:
            m_active, m_assigned = group_loads(windows, static, 1)
            out["ep_one_256_call_static"] = model("I640xE256", rows, m_active.squeeze(-1), m_assigned.squeeze(-1)).max(-1).values
    return out


def run_gains(args: argparse.Namespace) -> None:
    captures = load_captures(Path(args.captures))
    bench = json.loads(Path(args.bench).read_text())["results"]
    calibration = {int(k): float(v) for k, v in (item.split("=") for item in args.calibrate)} if args.calibrate else {}
    model = CostModel(bench, calibration)
    static = balanced_assignment(expert_frequencies(captures))  # in-sample: the best case for a static map
    report: dict[str, Any] = {"fits": {f"{k[0]} R{k[1]}": [round(v, 3) for v in c] for k, c in model.fits.items()},
                              "calibration": calibration}
    plans = {
        # scenario, rows per call, layers on device moe_compute, calls (windows) per unit
        "decode_mtp_off": ("decode", 1, list(range(32)), 1),
        "mtp_verify_pass": ("mtp5", 5, list(range(30)), 1),
        "prefill_4096": ("chunk128", 128, list(range(LAYERS)), 4096 // 128),
    }
    for label, (scenario, rows, layers, per_unit) in plans.items():
        if label == "prefill_4096":
            source = {k: v for k, v in captures.items() if k in args.prefill_captures}
        else:
            source = captures
        windows = scenario_windows(source, scenario)
        sums: dict[str, float] = defaultdict(float)
        for layer in layers:
            costs = layer_costs(model, windows[layer], rows, static[layer])
            for option, values in costs.items():
                sums[option] += float(values.mean()) * per_unit
        unit = "s" if label == "prefill_4096" else "ms"
        scale = 1e6 if unit == "s" else 1e3
        report[label] = {"unit": unit, "windows_per_layer": int(windows.shape[1]), "layers": len(layers),
                         **{k: round(v / scale, 4) for k, v in sums.items()}}
    Path(args.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


# ------------------------------------------------------------------------------------------------------------ parser


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    capture = sub.add_parser("capture")
    capture.add_argument("--names", nargs="+", required=True)
    capture.add_argument("--out", required=True)
    capture.add_argument("--precision", choices=("bf16", "fp32"), default="fp32")
    capture.add_argument("--chunk", type=int, default=2048)
    capture.add_argument("--threads", type=int, default=16)
    capture.add_argument("--cpu-threads", type=int, default=16)
    capture.add_argument("--force", action="store_true")
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--captures", required=True)
    analyze.add_argument("--device-routing", default=None, help="a qwen38_numerics device set with routing.pt files")
    analyze.add_argument("--fit", nargs="*", default=None, help="captures the static re-assignment is fitted on")
    analyze.add_argument("--out", required=True)
    profile = sub.add_parser("profile")
    profile.add_argument("--dir", required=True, help="a qwen38_tp2_profile.py --profile output directory")
    profile.add_argument("--phases", nargs="+", default=["streamed-4096", "decode-json"])
    profile.add_argument("--routing", default=None, help="a capture of the phase's prompt (doc4096 / json)")
    profile.add_argument("--slab", type=int, default=2048)
    profile.add_argument("--decode-first", type=int, default=85, help="position of the first profiled decode step")
    profile.add_argument("--out", required=True)
    bench = sub.add_parser("bench")
    bench.add_argument("--configs", nargs="+", default=["640x128", "320x128", "640x256", "320x256"],
                       help="INTERMEDIATExEXPERTS_PER_CALL")
    bench.add_argument("--cases", nargs="+",
                       default=["1:0:0", "1:1:1", "1:2:2", "1:3:3", "1:5:5", "1:7:7", "1:10:10",
                                "5:0:0", "5:5:1", "5:10:2", "5:15:3", "5:25:5",
                                "128:16:3", "128:32:3", "128:64:3", "128:96:3", "128:128:3", "128:64:1", "128:64:6"],
                       help="ROWS:ACTIVE:LOCAL_PER_ROW")
    bench.add_argument("--calls", type=int, default=20)
    bench.add_argument("--replays", type=int, default=7)
    bench.add_argument("--trace-mb", type=int, default=64)
    bench.add_argument("--check", action="store_true", help="PCC of the per-slot outputs vs torch (rows <= 8)")
    bench.add_argument("--out", required=True)
    gains = sub.add_parser("gains")
    gains.add_argument("--captures", required=True)
    gains.add_argument("--bench", required=True, help="a bench result json")
    gains.add_argument("--calibrate", nargs="*", default=None, help="ROWS=FACTOR: scale the bench to in-model times")
    gains.add_argument("--prefill-captures", nargs="+", default=["doc4096", "long4096"])
    gains.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    {"capture": run_capture, "analyze": run_analyze, "profile": run_profile, "bench": run_bench, "gains": run_gains}[
        args.command
    ](args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
