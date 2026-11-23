# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""W22 prefill profile analysis: programs.jsonl + names.json (with operand shapes) + profile.json of a
qwen38_tp2_profile --profile run -> per phase: class totals, per-op table with cores / FLOPs / bytes / achieved rates,
device gaps per read window.  usage: python -m models.demos.blackhole.qwen38_flash_next.tools.m4.prefill_prof_analyze RUNDIR [phase ...] > out.md
(writes RUNDIR/w22.json; RUNDIR from ``qwen38_tp2_profile device --profile``). No device."""

import json
import sys
from collections import defaultdict
from pathlib import Path

from models.demos.blackhole.qwen38_flash_next.tools.qwen38_tp2_profile import GLITCH_NS, layer_class, op_category  # noqa: E402

CLOCK_GHZ = 1.35
LOFI_FLOP_PER_CYCLE = 4096  # per core (roofline note's assumption)
FIDELITY_PHASES = {"bfloat16": 4, "bfloat8_b": 2, "bfloat4_b": 1, "float32": 4}
DTYPE_BYTES = {"bfloat16": 2.0, "float32": 4.0, "bfloat8_b": 1088 / 1024, "bfloat4_b": 576 / 1024, "uint32": 4, "uint16": 2}
DRAM_GBPS = 512.0


def matmul_dims(shapes):
    """(M, K, N, batch, weight dtype, act dtype) from the first two tensor operands [.., M, K] x [.., K, N]."""
    if len(shapes) < 2:
        return None
    (a, adt), (b, bdt) = shapes[0], shapes[1]
    if len(a) < 2 or len(b) < 2:
        return None
    m, k = a[-2], a[-1]
    k2, n = b[-2], b[-1]
    if k != k2:
        if k == n:  # transposed b
            n = k2
        else:
            return None
    batch = 1
    for v in a[:-2]:
        batch *= v
    bbatch = 1
    for v in b[:-2]:
        bbatch *= v
    return m, k, n, batch, bbatch, bdt, adt


def main():
    run = Path(sys.argv[1])
    want = set(sys.argv[2:])
    # the profiler's program id keeps 21 bits of the runtime id ((id & (2^31-1)) >> 10): past 2^21 operations (a long
    # warm prefill) ids wrap, so index the names by id mod 2^21 and keep the latest operation of each residue
    # (each phase spans far fewer than 2^21 operations: its ids are unwrapped against an anchor chosen per phase)
    all_names = {int(k): v for k, v in json.loads((run / "names.json").read_text()).items()}
    WRAP = 1 << 21
    report = json.loads((run / "profile.json").read_text())
    offsets = [e for e in report.get("streamed") or () if e.get("first_op_id") is not None]

    def anchor_of(phase):  # "streamed-at{X}-{R}" -> the offset entry with R rows whose offset is nearest X
        if not phase.startswith("streamed-at"):
            return None
        x, r = (int(v) for v in phase[len("streamed-at"):].split("-"))
        cands = [e for e in offsets if e["rows"] == r]
        return min(cands, key=lambda e: abs(e["offset"] - x))["first_op_id"] if cands else None
    residency = report.get("residency") or {}
    phases = defaultdict(dict)
    with open(run / "programs.jsonl") as handle:
        for line in handle:
            rec = json.loads(line)
            if want and rec["p"] not in want:
                continue
            key = (rec["r"], rec["id"], rec.get("t"), rec.get("n"))
            slot = phases[rec["p"]].get(key)
            if slot is None:
                phases[rec["p"]][key] = slot = {"d": [], "chips": {}, "k": 0, "w": rec["w"]}
            slot["d"].append(rec["d"])
            slot["chips"][rec["c"]] = (rec["s"], rec["e"])
            slot["k"] = max(slot["k"], rec["k"])
    out = {}
    for phase, programs in phases.items():
        ids = {key[1] for key in programs}
        anchor = anchor_of(phase)
        if anchor is None:  # no long warm prefill before it: the ids have not wrapped
            names = {i: all_names.get(i) for i in ids}
        else:  # the first operation of the phase is ``anchor``: unwrap the 21-bit ids against it
            names = {i: all_names.get(anchor + (i - anchor) % WRAP) for i in ids}
        classes = defaultdict(lambda: [0.0, 0])
        ops = defaultdict(lambda: {"ns": 0, "calls": 0, "cores": 0, "flop": 0.0, "bytes": 0.0, "peak_ns": 0.0, "dims": set(), "class": ""})
        windows = defaultdict(lambda: defaultdict(list))
        layers = defaultdict(lambda: defaultdict(float))
        total = 0
        for (read, op_id, _t, _n), slot in programs.items():
            ds = sorted(slot["d"])
            d = ds[-1]
            if d > GLITCH_NS:
                d = ds[0] if ds[0] <= GLITCH_NS else 0
            name = names.get(op_id) or ["?", "?", "?", None, None]
            op, site, _inner, fused, layer = name[:5]
            shapes = name[5] if len(name) > 5 else []
            category = op_category(op, site, fused)
            lkey, klass = layer_class(layer, site, fused, residency, phase)
            short = op.rsplit(".", 1)[-1]
            if site in ("decode_matmul:prefill_linear", "prefill_dense:linear") and len(shapes) >= 2 and lkey not in ("model", "?"):
                # runs before the tool's pass-through fix named the caller: reclassify by the weight's [K, N]
                kn = (shapes[1][0][-2], shapes[1][0][-1])
                moe_class = "MoE resident" if int(lkey) in set(residency.get("resident") or ()) else "MoE streamed"
                relabel = {(2560, 512): (moe_class, "moe:router (prefill_linear)"),
                           (2560, 672): (moe_class, "moe:shared gate_up (prefill_linear)"),
                           (320, 2560): (moe_class, "moe:shared down (prefill_linear)"),
                           (5120, 384): ("GR residual mixing", "gr:low_rank down (prefill_linear)"),
                           (384, 5120): ("GR residual mixing", "gr:low_rank up (prefill_linear)")}.get(kn)
                if relabel is not None:
                    klass, site = relabel
            classes[klass][0] += d
            classes[klass][1] += 1
            layers[lkey][klass] += d
            total += d
            entry = ops[(klass, site, short)]
            entry["class"] = klass
            entry["ns"] += d
            entry["calls"] += 1
            entry["cores"] += slot["k"]
            dims = matmul_dims(shapes) if short in ("linear", "matmul") else None
            if dims:
                m, k, n, batch, bbatch, wdt, adt = dims
                flop = 2.0 * m * k * n * batch
                entry["flop"] += flop
                entry["bytes"] += m * k * batch * DTYPE_BYTES.get(adt.lower(), 2) + k * n * bbatch * DTYPE_BYTES.get(wdt.lower(), 2) + m * n * batch * 2
                fid = max(FIDELITY_PHASES.get(wdt.lower(), 4), 1)
                if adt.lower() == "bfloat16" and wdt.lower() == "bfloat16":
                    fid = 4
                cores = max(slot["k"], 1)
                entry["peak_ns"] += flop / (cores * LOFI_FLOP_PER_CYCLE / fid * CLOCK_GHZ)  # ns at the used grid's peak
                entry["dims"].add(f"{m}x{k}x{n}" + (f"*{batch}" if batch > 1 else "") + f" {wdt}/{adt}")
            for chip, (s, e) in slot["chips"].items():
                windows[(read, slot["w"])][chip].append((s, e))
        # device gaps: per read window and chip, span vs union of busy intervals
        span_ns = busy_ns = 0
        gaps_hist = defaultdict(int)
        for (_read, wname), chips in windows.items():
            for chip, ivs in chips.items():
                ivs.sort()
                start, end = ivs[0][0], max(e for _s, e in ivs)
                busy = 0
                cur_s, cur_e = ivs[0]
                for s, e in ivs[1:]:
                    if s > cur_e:
                        busy += cur_e - cur_s
                        gap = s - cur_e
                        gaps_hist["<2us" if gap < 2000 else "2-10us" if gap < 10000 else "10-100us" if gap < 100000 else "0.1-1ms" if gap < 1e6 else ">1ms"] += gap
                        cur_s, cur_e = s, e
                    else:
                        cur_e = max(cur_e, e)
                busy += cur_e - cur_s
                if chip == 0:
                    span_ns += end - start
                    busy_ns += busy
        out[phase] = {
            "programs": len(programs),
            "kernel_ms": total / 1e6,
            "classes": {k: [v[0] / 1e6, v[1]] for k, v in sorted(classes.items(), key=lambda kv: -kv[1][0])},
            "chip0_window_span_ms": span_ns / 1e6,
            "chip0_busy_ms": busy_ns / 1e6,
            "gap_ms_by_size_both_chips": {k: v / 1e6 for k, v in gaps_hist.items()},
            "ops": [
                {"class": c, "site": s, "op": o, "ms": e["ns"] / 1e6, "calls": e["calls"], "us_per_call": e["ns"] / 1e3 / e["calls"],
                 "avg_cores": e["cores"] / e["calls"], "gflop_per_dev": e["flop"] / 1e9,
                 "tflops": (e["flop"] / e["ns"] / 1e3) if e["flop"] else None,
                 "pct_of_grid_peak": (100 * e["peak_ns"] / e["ns"]) if e["flop"] else None,
                 "gbps": (e["bytes"] / e["ns"]) if e["flop"] else None, "dims": sorted(e["dims"])[:6]}
                for (c, s, o), e in sorted(ops.items(), key=lambda kv: -kv[1]["ns"])
            ],
            "layers": {k: dict(v) for k, v in sorted(layers.items())},
        }
    (run / "w22.json").write_text(json.dumps(out, indent=1, default=list))
    for phase, data in out.items():
        print(f"\n## {phase}: {data['programs']} programs, kernel {data['kernel_ms']:.1f} ms; chip0 window span "
              f"{data['chip0_window_span_ms']:.1f} busy {data['chip0_busy_ms']:.1f}; gaps (both chips) "
              + ", ".join(f"{k} {v:.1f}" for k, v in data["gap_ms_by_size_both_chips"].items()))
        print("\n| class | ms | % | programs |\n|---|---|---|---|")
        for k, (ms, n) in data["classes"].items():
            print(f"| {k} | {ms:.1f} | {100 * ms / data['kernel_ms']:.1f} | {n} |")
        print("\n| class | site | op | ms | calls | us/call | cores | TFLOPS/dev | % grid peak | GB/s | dims |\n|---|---|---|---|---|---|---|---|---|---|---|")
        for e in data["ops"][:60]:
            tf = "" if e["tflops"] is None else f"{e['tflops']:.1f}"
            pk = "" if e["pct_of_grid_peak"] is None else f"{e['pct_of_grid_peak']:.1f}"
            gb = "" if e["gbps"] is None else f"{e['gbps']:.0f}"
            print(f"| {e['class']} | {e['site']} | {e['op']} | {e['ms']:.1f} | {e['calls']} | {e['us_per_call']:.1f} | "
                  f"{e['avg_cores']:.0f} | {tf} | {pk} | {gb} | {'; '.join(e['dims'][:3])} |")


if __name__ == "__main__":
    main()
