# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Routing decisions of a device run against the oracle's: which experts each MoE layer selects, per position.

Inputs are routing captures of ``qwen38_numerics.py``: a device set run with ``--capture-routing`` (per prompt
``routing.pt``: the MoE input ``mlp_in``, the selected experts and their weights at every decode step, plus
``logits.pt``; greedy generations under ``greedy/<prompt>/``) and the oracle over the same tokens with
``--capture-routing`` (adds the full router logits; ``--sequences`` for the device's greedy generations).

Per (position, MoE layer), with D the device's top-10, O the reference oracle's (on its own hidden states) and R the
exact fp32 router's top-10 on the device's own MoE input:

* total   D vs O: the routing change the user sees;
* direct  D vs R: the device router's own rounding (same input);
* propagated R vs O: what an exact router would pick from the device's drifted hidden state, i.e. the earlier
  layers' error (the experts' ``moe_compute`` error among it) carried into this layer's routing.

Reported per comparison: the fraction of (position, layer) pairs whose sets differ and how many experts differ; the
routing weight of the swapped experts (the reference's weight on the experts it lost); the reference logit margin of
each swapped pair (dropped minus taken, against the typical 10th-11th gap: near-ties vs clear changes); the taken
experts' reference ranks; the fraction by layer. Downstream: per position, the layers that differ against the
logits KL and top-1 flips of the same positions, and for greedy generations the first divergence from the oracle.

    python -m models.demos.blackhole.qwen38_flash_next.tools.qwen38_routing_numerics \\
        --device <device set>/<fix set> --oracle <oracle set> [--oracle-greedy <oracle sequences>/<fix set>] \\
        [--out report.json]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
from pathlib import Path
from typing import Any

import torch

CHECKPOINT = Path(os.environ.get("QWEN38_CHECKPOINT", "/data/models/Qwen3.8-Flash-Next"))
LAYERS = 48
TOP_K = 10
DEPTH_BINS = ((0, 8), (8, 16), (16, 24), (24, 32), (32, 40), (40, 48))
MARGIN_BUCKETS = ((0.0, 0.05), (0.05, 0.25), (0.25, 1.0), (1.0, math.inf))  # fp32 router logits


def router_weights() -> list[torch.Tensor]:
    from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint

    checkpoint = Qwen38Checkpoint(CHECKPOINT)
    return [
        checkpoint.tensor(f"model.language_model.layers.{index}.mlp.gate.weight").float() for index in range(LAYERS)
    ]


def load_routing(path: Path) -> tuple[list[int], dict[str, torch.Tensor]]:
    value = torch.load(path)
    return [int(p) for p in value["meta"]["positions"]], value["tensors"]


def kl_row(reference: torch.Tensor, actual: torch.Tensor) -> float:
    p = torch.log_softmax(reference.float().reshape(-1), dim=-1)
    q = torch.log_softmax(actual.float().reshape(-1)[: p.shape[0]], dim=-1)
    return float((p.exp() * (p - q)).sum())


class Comparison:
    """Accumulates one comparison (``a`` the run, ``b`` the reference) over (position, layer) pairs."""

    def __init__(self) -> None:
        self.pairs = 0
        self.differing = 0
        self.experts_differing: dict[int, int] = {}
        self.mass_lost: list[float] = []  # reference weight on the experts the run dropped, per differing pair
        self.mass_taken: list[float] = []  # the run's weight on the experts it took instead
        self.margins: list[float] = []  # reference logit of the dropped expert minus that of the taken one
        self.taken_ranks: list[int] = []  # the reference's rank (1 = top) of each taken expert
        self.by_layer = [[0, 0] for _ in range(LAYERS)]  # [pairs, differing]

    def add(
        self,
        layer: int,
        run_idx: list[int],
        run_weight: dict[int, float] | None,
        ref_idx: list[int],
        ref_weight: dict[int, float] | None,
        ref_logits: torch.Tensor,
        ref_rank: torch.Tensor,
    ) -> int:
        taken = set(run_idx) - set(ref_idx)
        dropped = set(ref_idx) - set(run_idx)
        self.pairs += 1
        self.by_layer[layer][0] += 1
        if not taken:
            return 0
        self.differing += 1
        self.by_layer[layer][1] += 1
        self.experts_differing[len(taken)] = self.experts_differing.get(len(taken), 0) + 1
        if ref_weight is not None:
            self.mass_lost.append(sum(ref_weight[e] for e in dropped))
        if run_weight is not None:
            self.mass_taken.append(sum(run_weight[e] for e in taken))
        for d, t in zip(sorted(dropped, key=lambda e: ref_logits[e]), sorted(taken, key=lambda e: -ref_logits[e])):
            self.margins.append(float(ref_logits[d] - ref_logits[t]))
        self.taken_ranks.extend(int(ref_rank[e]) + 1 for e in taken)
        return len(taken)

    def summary(self, boundary_gap: float | None) -> dict[str, Any]:
        def quantiles(values: list[float]) -> dict[str, float] | None:
            if not values:
                return None
            ordered = sorted(values)
            return {
                "median": ordered[len(ordered) // 2],
                "p90": ordered[(9 * len(ordered)) // 10],
                "max": ordered[-1],
                "mean": statistics.fmean(ordered),
            }

        swaps = len(self.margins)
        near = None
        if swaps and boundary_gap:
            near = {
                "below_0.1_gap": sum(m < 0.1 * boundary_gap for m in self.margins) / swaps,
                "below_0.5_gap": sum(m < 0.5 * boundary_gap for m in self.margins) / swaps,
                "below_1_gap": sum(m < boundary_gap for m in self.margins) / swaps,
            }
        bins = []
        for start, end in DEPTH_BINS:
            pairs = sum(self.by_layer[i][0] for i in range(start, end))
            differing = sum(self.by_layer[i][1] for i in range(start, end))
            bins.append({"layers": f"{start}-{end - 1}", "fraction_differing": differing / pairs if pairs else None})
        return {
            "pairs": self.pairs,
            "fraction_differing": self.differing / self.pairs if self.pairs else None,
            "experts_differing": dict(sorted(self.experts_differing.items())),
            "swaps": swaps,
            "swaps_per_pair": swaps / self.pairs if self.pairs else None,
            "mass_lost": quantiles(self.mass_lost),
            "mass_lost_mean_over_all_pairs": sum(self.mass_lost) / self.pairs if self.pairs else None,
            "mass_taken": quantiles(self.mass_taken),
            "margin": quantiles(self.margins),
            "margin_vs_boundary_gap": near,
            # swaps per (position, layer) pair by the reference's logit margin: near-ties to clear changes
            "swaps_per_pair_by_margin": {
                f"{low}-{high}": sum(low <= m < high for m in self.margins) / self.pairs if self.pairs else None
                for low, high in MARGIN_BUCKETS
            },
            "taken_rank": {
                "11": sum(r == 11 for r in self.taken_ranks) / len(self.taken_ranks) if self.taken_ranks else None,
                "12-13": (
                    sum(12 <= r <= 13 for r in self.taken_ranks) / len(self.taken_ranks) if self.taken_ranks else None
                ),
                ">=14": sum(r >= 14 for r in self.taken_ranks) / len(self.taken_ranks) if self.taken_ranks else None,
                "max": max(self.taken_ranks) if self.taken_ranks else None,
            },
            "by_depth": bins,
            "by_layer": [d / p if p else None for p, d in self.by_layer],
        }


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3:
        return None

    def ranks(values: list[float]) -> list[float]:
        order = sorted(range(len(values)), key=lambda i: values[i])
        result = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                result[order[k]] = (i + j) / 2
            i = j + 1
        return result

    rx, ry = ranks(x), ranks(y)
    mx, my = statistics.fmean(rx), statistics.fmean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den else None


class RoutingStudy:
    def __init__(self, weights: list[torch.Tensor]):
        self.weights = weights
        self.total, self.direct, self.propagated = Comparison(), Comparison(), Comparison()
        self.boundary_gaps: list[float] = []
        self.positions: list[dict[str, Any]] = []
        self.input_rel = [[] for _ in range(LAYERS)]  # per layer: the run's MoE-input deviation, per position

    def add_sequence(
        self,
        name: str,
        run: tuple[list[int], dict[str, torch.Tensor]],
        reference: tuple[list[int], dict[str, torch.Tensor]],
        *,
        run_logits: dict[int, torch.Tensor] | None,
        ref_logits: dict[int, torch.Tensor] | None,
    ) -> None:
        run_positions, run_t = run
        ref_positions, ref_t = reference
        run_row = {p: i for i, p in enumerate(run_positions)}
        ref_row = {p: i for i, p in enumerate(ref_positions)}
        common = sorted(set(run_row) & set(ref_row))
        per_position = {
            p: {"layers_total": 0, "layers_direct": 0, "layers_propagated": 0, "mass_lost": 0.0, "input_rel_max": 0.0}
            for p in common
        }
        for layer in range(LAYERS):
            ri = torch.tensor([run_row[p] for p in common])
            fi = torch.tensor([ref_row[p] for p in common])
            run_idx = run_t[f"{layer}.router_idx"][ri].long()
            run_scores = run_t[f"{layer}.router_scores"][ri].float()
            ref_idx = ref_t[f"{layer}.router_idx"][fi].long()
            ref_scores = ref_t[f"{layer}.router_scores"][fi].float()
            ref_logit = ref_t[f"{layer}.router_logits"][fi].float()
            run_in, ref_in = run_t[f"{layer}.mlp_in"][ri].float(), ref_t[f"{layer}.mlp_in"][fi].float()
            input_rel = ((run_in - ref_in).norm(dim=-1) / ref_in.norm(dim=-1).clamp_min(1e-30)).tolist()
            self.input_rel[layer].extend(input_rel)
            exact_logit = run_in @ self.weights[layer].T  # the fp32 router on the run's own input
            exact_idx = torch.topk(exact_logit, TOP_K, dim=-1).indices
            ref_sorted = torch.argsort(ref_logit, dim=-1, descending=True)
            ref_rank = torch.argsort(ref_sorted, dim=-1)  # expert -> its rank (0 = top)
            exact_rank = torch.argsort(torch.argsort(exact_logit, dim=-1, descending=True), dim=-1)
            for row, position in enumerate(common):
                order, exact_order = ref_rank[row], exact_rank[row]
                run_list = run_idx[row].tolist()
                ref_list = ref_idx[row].tolist()
                exact_list = exact_idx[row].tolist()
                run_w = {int(e): float(w) for e, w in zip(run_list, run_scores[row])}
                ref_w = {int(e): float(w) for e, w in zip(ref_list, ref_scores[row])}
                exact_probs = torch.softmax(exact_logit[row], dim=-1)
                exact_top = exact_probs[exact_idx[row]]
                exact_w = {int(e): float(w) for e, w in zip(exact_list, exact_top / exact_top.sum())}
                self.boundary_gaps.append(
                    float(ref_logit[row, ref_sorted[row, TOP_K - 1]] - ref_logit[row, ref_sorted[row, TOP_K]])
                )
                k_total = self.total.add(layer, run_list, run_w, ref_list, ref_w, ref_logit[row], order)
                k_direct = self.direct.add(layer, run_list, run_w, exact_list, exact_w, exact_logit[row], exact_order)
                k_prop = self.propagated.add(layer, exact_list, exact_w, ref_list, ref_w, ref_logit[row], order)
                entry = per_position[position]
                entry["input_rel_max"] = max(entry["input_rel_max"], input_rel[row])
                entry["layers_total"] += k_total > 0
                entry["layers_direct"] += k_direct > 0
                entry["layers_propagated"] += k_prop > 0
                if k_total:
                    entry["mass_lost"] += sum(ref_w[e] for e in set(ref_list) - set(run_list))
        for position in common:
            entry = {"sequence": name, "position": position, **per_position[position]}
            if run_logits is not None and ref_logits is not None and position in run_logits and position in ref_logits:
                entry["kl"] = kl_row(ref_logits[position], run_logits[position])
                entry["top1_flip"] = int(ref_logits[position].argmax()) != int(
                    run_logits[position].reshape(-1)[: ref_logits[position].shape[-1]].argmax()
                )
            self.positions.append(entry)

    def downstream(self) -> dict[str, Any]:
        rows = [p for p in self.positions if "kl" in p]
        if not rows:
            return {}
        kls = [p["kl"] for p in rows]
        layers = [p["layers_total"] for p in rows]
        flips = [p for p in rows if p["top1_flip"]]
        others = [p for p in rows if not p["top1_flip"]]
        ordered = sorted(rows, key=lambda p: -p["kl"])
        top = ordered[: max(1, len(ordered) // 20)]  # the top 5 % KL positions
        rest = ordered[len(top) :]
        return {
            "positions": len(rows),
            "spearman_kl_vs_layers_total": spearman(kls, [float(v) for v in layers]),
            "spearman_kl_vs_layers_propagated": spearman(kls, [float(p["layers_propagated"]) for p in rows]),
            "spearman_kl_vs_layers_direct": spearman(kls, [float(p["layers_direct"]) for p in rows]),
            "spearman_kl_vs_mass_lost": spearman(kls, [p["mass_lost"] for p in rows]),
            "top1_flips": len(flips),
            "layers_total_mean_at_flips": statistics.fmean(p["layers_total"] for p in flips) if flips else None,
            "layers_total_mean_elsewhere": statistics.fmean(p["layers_total"] for p in others) if others else None,
            "top5pct_kl": {
                "positions": len(top),
                "kl_min": top[-1]["kl"],
                "layers_total_mean": statistics.fmean(p["layers_total"] for p in top),
                "layers_total_mean_rest": statistics.fmean(p["layers_total"] for p in rest) if rest else None,
                "mass_lost_mean": statistics.fmean(p["mass_lost"] for p in top),
                "mass_lost_mean_rest": statistics.fmean(p["mass_lost"] for p in rest) if rest else None,
            },
            "worst": [
                {
                    k: p[k]
                    for k in (
                        "sequence",
                        "position",
                        "kl",
                        "top1_flip",
                        "layers_total",
                        "layers_direct",
                        "layers_propagated",
                        "input_rel_max",
                    )
                }
                for p in ordered[:8]
            ],
            "positions_with_any_layer_differing": sum(v > 0 for v in layers) / len(layers),
            "layers_total_mean": statistics.fmean(layers),
        }

    def drift(self) -> dict[str, Any]:
        """The run's MoE input against the reference's (relative L2), per layer and per position (its maximum over
        the layers): a routing change that feeds back (different experts -> larger drift -> more changes) shows as
        positions whose drift grows to O(1) in the middle layers."""

        maxima = [p["input_rel_max"] for p in self.positions]
        if not maxima:
            return {}
        return {
            "positions": len(maxima),
            "positions_input_rel_max_above": {
                str(t): sum(m > t for m in maxima) / len(maxima) for t in (0.15, 0.25, 0.5, 1.0)
            },
            "by_depth_median": [
                statistics.median(v for i in range(start, end) for v in self.input_rel[i]) for start, end in DEPTH_BINS
            ],
            "by_depth_p99": [
                sorted(v for i in range(start, end) for v in self.input_rel[i])[
                    (99 * sum(len(self.input_rel[i]) for i in range(start, end))) // 100
                ]
                for start, end in DEPTH_BINS
            ],
            "worst": sorted(
                ({k: p[k] for k in ("sequence", "position", "input_rel_max", "layers_total")} for p in self.positions),
                key=lambda p: -p["input_rel_max"],
            )[:8],
        }

    def report(self) -> dict[str, Any]:
        gap = statistics.median(self.boundary_gaps) if self.boundary_gaps else None
        return {
            "reference_boundary_gap_median": gap,
            "drift": self.drift(),
            "total": self.total.summary(gap),
            "direct": self.direct.summary(gap),
            "propagated": self.propagated.summary(gap),
            "downstream": self.downstream(),
        }


def load_logits(path: Path) -> dict[int, torch.Tensor] | None:
    if not path.exists():
        return None
    value = torch.load(path)
    return {int(k): v for k, v in value.items()} if isinstance(value, dict) else None


def greedy_divergence(device_dir: Path, oracle_dir: Path) -> dict[str, Any]:
    """The first generated position where the oracle (teacher-forced on the device's tokens) would pick another token:
    the oracle's and the device's top-2 margins there."""

    record = torch.load(device_dir / "greedy.pt")
    oracle_logits = load_logits(oracle_dir / "logits.pt")
    tokens = [int(t) for t in record["tokens"]]
    first = int(record["prompt_tokens"]) - 1
    result: dict[str, Any] = {"prompt": record["prompt"], "generated": len(record["generated"]), "diverged": False}
    for position in range(first, len(tokens) - 1):
        row = oracle_logits[position].float().reshape(-1)
        chosen = tokens[position + 1]
        if int(row.argmax()) == chosen:
            continue
        probs = torch.softmax(row, dim=-1)
        top2 = torch.topk(row, 2)
        device_values = record["top5_values"][position].float()
        result.update(
            {
                "diverged": True,
                "step": position - first,
                "position": position,
                "oracle_top1": int(top2.indices[0]),
                "device_token": chosen,
                "oracle_logit_margin": float(top2.values[0] - row[chosen]),
                "oracle_prob_top1": float(probs[top2.indices[0]]),
                "oracle_prob_device_token": float(probs[chosen]),
                "device_logit_margin": float(device_values[0] - device_values[1]),
            }
        )
        break
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", required=True, help="a run's set directory (<prompt>/routing.pt, greedy/...)")
    parser.add_argument("--oracle", required=True, help="the reference oracle set with --capture-routing")
    parser.add_argument("--oracle-greedy", default=None, help="the oracle on this run's greedy sequences")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    torch.set_num_threads(8)
    weights = router_weights()
    device, oracle = Path(args.device), Path(args.oracle)
    report: dict[str, Any] = {"device": str(device), "oracle": str(oracle)}
    study = RoutingStudy(weights)
    for routing in sorted(device.glob("*/routing.pt")):
        prompt = routing.parent.name
        if not (oracle / prompt / "routing.pt").exists():
            continue
        study.add_sequence(
            prompt,
            load_routing(routing),
            load_routing(oracle / prompt / "routing.pt"),
            run_logits=load_logits(routing.parent / "logits.pt"),
            ref_logits=load_logits(oracle / prompt / "logits.pt"),
        )
    report["set"] = study.report()
    if args.oracle_greedy:
        greedy_study = RoutingStudy(weights)
        divergences = []
        for record in sorted((device / "greedy").glob("*/greedy.pt")):
            prompt = record.parent.name
            reference = Path(args.oracle_greedy) / "greedy" / prompt
            if not (reference / "routing.pt").exists():
                continue
            divergences.append(greedy_divergence(record.parent, reference))
            greedy_study.add_sequence(
                f"greedy/{prompt}",
                load_routing(record.parent / "routing.pt"),
                load_routing(reference / "routing.pt"),
                run_logits=None,
                ref_logits=None,
            )
            if divergences[-1]["diverged"]:
                at = [p for p in greedy_study.positions if p["sequence"] == f"greedy/{prompt}"]
                near = [
                    p for p in at if divergences[-1]["position"] - 2 <= p["position"] <= divergences[-1]["position"]
                ]
                divergences[-1]["layers_total_at_and_before"] = [p["layers_total"] for p in near]
                divergences[-1]["layers_total_mean_before"] = (
                    statistics.fmean(p["layers_total"] for p in at if p["position"] < divergences[-1]["position"])
                    if any(p["position"] < divergences[-1]["position"] for p in at)
                    else None
                )
        report["greedy"] = {"routing": greedy_study.report(), "divergence": divergences}
    text = json.dumps(report, indent=1, default=str)
    if args.out:
        Path(args.out).write_text(text)
    summary = report["set"]
    print(
        json.dumps(
            {
                k: {kk: summary[k][kk] for kk in ("fraction_differing", "experts_differing", "mass_lost", "margin")}
                for k in ("total", "direct", "propagated")
            },
            default=str,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
