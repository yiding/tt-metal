"""Real QSA block-score rows for the multi-core top-k check (M4 W11, [[2026-11-22 - q38fn topk multicore]]).

``capture`` (TP2 hardware): runs ``long_accuracy_gate run`` with the prefill chunk traces off
(``hybrid.CHUNK_TRACES = False``, so the chunked prefill's QSA calls are eager) and wraps
``ttnn.experimental.topk_large_indices``: every ``--every``-th call over >= 32 rows saves ``--rows-per-call`` of its
masked score rows (device 0's replica, bf16) with the call's search bound. Decode runs as traces and is not seen;
the prefill rows are the same kind of row (one query position's masked block scores).

``check`` (one device): for each saved row, the one-core-per-row program against ``num_row_splits`` (1 row with
``--splits``; and the rows in groups of ``--verify-rows`` with ``--verify-splits``, the MTP verify form), both with the
row's bound; and, for rows whose bound fits 32 chunks, the fused body on the row cut to the bound (what a build with
a row of <= 32 chunks, e.g. the 32k build, runs) against both. Reports per row the slots that differ among the first ``min(complete, 512)`` (the ones the selection
keeps), whether the kept set differs, the number of blocks tied at the k-th value, and that the values agree.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

K = 512
MASKED_BELOW = -1e38


def cmd_capture(argv: list[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", required=True)
    parser.add_argument("--every", type=int, default=13)
    parser.add_argument("--rows-per-call", type=int, default=2)
    parser.add_argument("--max-rows", type=int, default=4000)
    args, gate_args = parser.parse_known_args(argv)
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.ttnn import hybrid

    hybrid.CHUNK_TRACES = False

    original = ttnn.experimental.topk_large_indices
    saved: dict[str, list] = {"rows": [], "bounds": [], "call": []}
    state = {"calls": 0}

    def flush() -> None:
        if saved["rows"]:
            torch.save(
                {"rows": torch.stack(saved["rows"]), "bounds": saved["bounds"], "call": saved["call"]}, args.save
            )

    def wrapped(scores, *a, **kw):
        out = original(scores, *a, **kw)
        try:
            rows = int(scores.shape[-2])
            if rows >= 32 and len(saved["rows"]) < args.max_rows:
                state["calls"] += 1
                if state["calls"] % args.every == 0:
                    host = ttnn.to_torch(ttnn.get_device_tensors(scores)[0]).reshape(rows, -1)
                    bound_tensor = kw.get("valid_length_tensor")
                    bound = (
                        int(ttnn.to_torch(ttnn.get_device_tensors(bound_tensor)[0]).reshape(-1)[0])
                        if bound_tensor is not None
                        else host.shape[-1]
                    )
                    for r in torch.linspace(0, rows - 1, args.rows_per_call).round().long().unique().tolist():
                        saved["rows"].append(host[r].clone())
                        saved["bounds"].append(bound)
                        saved["call"].append(state["calls"])
                    if len(saved["rows"]) % 200 < args.rows_per_call:
                        flush()
        except Exception as exc:  # never break the run being observed
            print(f"topk_rows capture: {exc!r}", file=sys.stderr)
        return out

    ttnn.experimental.topk_large_indices = wrapped
    from models.demos.blackhole.qwen38_flash_next.tools.m4 import long_accuracy_gate

    try:
        long_accuracy_gate.main(["run", *gate_args])
    finally:
        flush()
        print(f"topk_rows capture: {len(saved['rows'])} rows saved to {args.save}")


def compare(row: torch.Tensor, a: torch.Tensor, b: torch.Tensor, bound: int) -> dict:
    valid = row[:bound].float()
    complete = int((valid > MASKED_BELOW).sum())
    keep = min(complete, K)
    ka, kb = a[:keep].tolist(), b[:keep].tolist()
    kth = float(valid.sort(descending=True).values[keep - 1]) if keep else float("nan")
    tied = int((valid == kth).sum()) if keep else 0
    va, vb = valid[a[:keep]], valid[b[:keep]]
    return {
        "bound": bound,
        "complete": complete,
        "keep": keep,
        "values_equal": bool(torch.equal(va, vb)),
        "kept_set_diff": len(set(ka) - set(kb)),
        "order_diff_slots": sum(x != y for x, y in zip(ka, kb)),
        "tied_at_kth": tied,
        "kth": kth,
    }


def cmd_check(argv: list[str]) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--splits", type=int, default=32)
    parser.add_argument("--verify-rows", type=int, default=5)
    parser.add_argument("--verify-splits", type=int, default=64)
    parser.add_argument("--synthetic", action="store_true", help="add tie-heavy synthetic rows")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    import ttnn

    rows, bounds, sources = [], [], []
    for path in args.inputs:
        blob = torch.load(path)
        rows += list(blob["rows"])
        bounds += list(blob["bounds"])
        sources += [Path(path).stem] * len(blob["rows"])
    if args.synthetic:
        gen = torch.Generator().manual_seed(0)
        width = rows[0].numel() if rows else 65536
        for levels in (2, 8, 64, 0):
            for bound in (600, 8192, 30000, width):
                x = (torch.randn(width, generator=gen) if levels == 0 else torch.randint(0, levels, (width,), generator=gen).float())
                x = x.to(torch.bfloat16)
                x[bound:] = -3.39e38
                rows.append(x)
                bounds.append(max(bound, K))
                sources.append(f"synthetic-levels{levels}")
    dev = ttnn.open_device(device_id=0)

    def topk(batch: torch.Tensor, bound: int, splits):
        x = ttnn.from_torch(batch.to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        t = ttnn.from_torch(torch.tensor([bound]).reshape(1, 1, 1, 1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # fmt: skip
        out = ttnn.experimental.topk_large_indices(x, k=K, valid_length_tensor=t, num_row_splits=splits)
        return ttnn.to_torch(out, dtype=torch.uint32).to(torch.int64).reshape(batch.shape[0], K)

    records = []
    for i, (row, bound, src) in enumerate(zip(rows, bounds, sources)):
        base = topk(row[None], bound, None)[0]
        one = topk(row[None], bound, args.splits)[0]
        rec = {"i": i, "source": src, "form": f"1row-s{args.splits}", **compare(row, base, one, bound)}
        records.append(rec)
    # Reference point: the same row ranked by the fused body (what a build whose allocated row is <= 32 chunks runs,
    # e.g. the 32k build), i.e. how much the existing bodies already disagree among ties. Rows whose bound fits.
    for i, (row, bound, src) in enumerate(zip(rows, bounds, sources)):
        width = -(-bound // K) * K
        if width > 32 * K:
            continue
        narrow = row[:width].clone()
        base = topk(row[None], bound, None)[0]
        fused = topk(narrow[None], bound, None)[0]
        one = topk(row[None], bound, args.splits)[0]
        records.append({"i": i, "source": src, "form": "fused-narrow-vs-classic", **compare(row, base, fused, bound)})
        records.append({"i": i, "source": src, "form": f"fused-narrow-vs-1row-s{args.splits}", **compare(row, fused, one, bound)})
    # verify form: groups of verify_rows rows sharing one bound (the group's max)
    for g in range(0, len(rows) - args.verify_rows + 1, args.verify_rows):
        group = torch.stack(rows[g : g + args.verify_rows])
        bound = max(bounds[g : g + args.verify_rows])
        base = topk(group, bound, None)
        split = topk(group, bound, args.verify_splits)
        for r in range(args.verify_rows):
            rec = {"i": g + r, "source": sources[g + r], "form": f"{args.verify_rows}rows-s{args.verify_splits}"}
            rec.update(compare(group[r], base[r], split[r], bound))
            records.append(rec)
    ttnn.close_device(dev)

    summary = {}
    for form in sorted({r["form"] for r in records}):
        for real in (True, False):
            sel = [r for r in records if r["form"] == form and (not r["source"].startswith("synthetic")) == real]
            if not sel:
                continue
            n = len(sel)
            summary[f"{form} {'real' if real else 'synthetic'}"] = {
                "rows": n,
                "values_equal": sum(r["values_equal"] for r in sel),
                "rows_kept_set_differs": sum(r["kept_set_diff"] > 0 for r in sel),
                "mean_kept_slots_differ": sum(r["kept_set_diff"] for r in sel) / n,
                "max_kept_slots_differ": max(r["kept_set_diff"] for r in sel),
                "rows_order_differs": sum(r["order_diff_slots"] > 0 for r in sel),
                "mean_order_slots_differ": sum(r["order_diff_slots"] for r in sel) / n,
                "rows_with_tie_at_kth": sum(r["tied_at_kth"] > 1 for r in sel),
                "mean_tied_at_kth": sum(r["tied_at_kth"] for r in sel) / n,
                "kept_set_diff_without_tie": sum(r["kept_set_diff"] > 0 and r["tied_at_kth"] <= 1 for r in sel),
            }
    Path(args.out).write_text(json.dumps({"summary": summary, "records": records}, indent=1))
    print(json.dumps(summary, indent=1))


def main() -> None:
    command, *rest = sys.argv[1:]
    {"capture": cmd_capture, "check": cmd_check}[command](rest)


if __name__ == "__main__":
    main()
