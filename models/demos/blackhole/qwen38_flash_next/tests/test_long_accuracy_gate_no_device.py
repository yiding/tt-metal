# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""The long accuracy gate's comparison math (tools/m4/long_accuracy_gate.py): compact KL, divergence, plan."""

from __future__ import annotations

import torch

from models.demos.blackhole.qwen38_flash_next.tools.m4 import long_accuracy_gate as gate


def _record(rows: torch.Tensor, positions, segments, tokens, topk, reference=None, full=()):
    sink = gate.RowSink(topk, reference)
    for row, position, segment, token in zip(rows, positions, segments, tokens):
        sink.add(position, segment, token, row, position in full)
    out = {
        "meta": {"label": "x"},
        "positions": torch.tensor(sink.positions),
        "segments": sink.segments,
        "tokens": torch.tensor(sink.tokens),
        "lse": torch.tensor(sink.lse, dtype=torch.float64),
        "top_ids": torch.stack(sink.top_ids),
        "top_vals": torch.stack(sink.top_vals),
        "full": sink.full,
    }
    if reference is not None:
        out["ref_vals"] = torch.stack(sink.ref_vals)
    return out


def _pair(vocab=512, n=6, topk=32, noise=0.05, seed=0, tokens_b=None):
    g = torch.Generator().manual_seed(seed)
    a = (torch.randn(n, vocab, generator=g) * 3).bfloat16().float()
    b = (a + noise * torch.randn(n, vocab, generator=g)).bfloat16().float()
    positions = list(range(100, 100 + n))
    segments = ["win64"] * 2 + ["gen"] * (n - 2)
    tokens_a = [int(r.argmax()) for r in a]
    ref = _record(a, positions, segments, tokens_a, topk, full=set(positions))
    run = _record(b, positions, segments, tokens_b or tokens_a, topk, reference=ref, full=set(positions))
    return a, b, ref, run


def test_compact_kl_is_exact_when_the_top_k_covers_the_vocabulary():
    a, b, ref, run = _pair(vocab=64, topk=64)
    kls, tail = gate.compact_kl(ref, run)
    exact = torch.tensor([gate.full_kl(x, y) for x, y in zip(a, b)], dtype=torch.float64)
    assert torch.allclose(kls, exact, rtol=1e-9, atol=1e-12)
    assert float(tail.max()) < 1e-12


def test_compact_kl_is_a_lower_bound_and_close_for_peaked_rows():
    a, b, ref, run = _pair(vocab=4096, topk=256, noise=0.1)
    kls, _ = gate.compact_kl(ref, run)
    exact = torch.tensor([gate.full_kl(x, y) for x, y in zip(a, b)], dtype=torch.float64)
    assert bool((kls <= exact + 1e-12).all())
    assert bool((kls >= 0.5 * exact).all())


def test_identical_runs_compare_bitwise_with_no_divergence():
    _, _, ref, _ = _pair()
    same = dict(ref)
    same["ref_vals"] = ref["top_vals"].clone()
    report = gate.compare_one(ref, same)
    assert report["all"]["kl_max"] == 0.0
    assert report["all"]["bitwise_rows"] == 1.0
    assert report["all"]["top1_agree"] == 1.0
    assert report["greedy"]["first_diff"] is None
    assert report["full_check"]["max_abs_diff"] == 0.0


def test_divergence_is_the_first_generated_token_row_that_differs():
    a, _, ref, _ = _pair()
    tokens = [int(r.argmax()) for r in a]
    tokens[3] = (tokens[3] + 1) % a.shape[1]  # generated index 1 (positions 2.. are "gen")
    tokens[5] = (tokens[5] + 1) % a.shape[1]
    _, _, _, run = _pair(tokens_b=tokens)
    report = gate.compare_one(ref, run)
    assert report["greedy"]["first_diff"] == 1
    assert report["greedy"]["diverged_at_position"] == 103
    assert 0 < report["all"]["kl_mean"]


def test_prompt_plan_windows_and_prompt_end():
    spec = {"prompt_token_ids": list(range(10000)), "windows": [2048, 8192]}
    wanted, last = gate.prompt_plan(spec, 64)
    assert last == 9999
    assert [p for p, _ in wanted][:2] == [2048, 2049] and len(wanted) == 128
    assert {s for _, s in wanted} == {"win2048", "win8192"}


def test_flat_rows_are_kept_in_full_and_use_the_exact_kl():
    g = torch.Generator().manual_seed(1)
    a = (torch.randn(4, 2048, generator=g) * 0.3).bfloat16().float()  # flat: most mass beyond the top 32
    b = (a + 0.2 * torch.randn(4, 2048, generator=g)).bfloat16().float()
    positions, segments = [10, 11, 12, 13], ["gen"] * 4
    tokens = [int(r.argmax()) for r in a]
    sink = gate.RowSink(32, None)
    for row, p, t in zip(a, positions, tokens):
        sink.add(p, "gen", t, row, False, full_tail=1e-3)
    assert set(sink.full) == set(positions)
    ref = _record(a, positions, segments, tokens, 32, full=set(positions))
    run = _record(b, positions, segments, tokens, 32, reference=ref)  # keeps the reference's full rows
    assert set(run["full"]) == set(positions)
    report = gate.compare_one(ref, run)
    exact = sum(gate.full_kl(x, y) for x, y in zip(a, b)) / 4
    assert abs(report["all"]["kl_mean"] - exact) < 1e-12
    assert report["all"]["exact_rows"] == 1.0
    assert report["full_check"]["compact_kl_mean"] < report["full_check"]["full_kl_mean"]
