# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Which waiting prompts run their prefill together (SP1; note `2026-12-26 - nc95 sp1 prompts in lockstep`).

Prompts of one group run their passes in lockstep, block by block, so work that every pass repeats (a streamed layer's
upload) is done once. This module only decides who joins; it knows no model (no imports from one), so any adapter with
a prefix cache inside the model can use it. The loop itself is the model's.

A prompt is described by a :class:`Candidate`: its tokens, the position its cached prefix ends at (`start`) and the row
counts of its passes. Prompts are looked at in their order; one that may not join closes the group (the caller runs the
group, looks the prompt up again, as the cache may hold more by then, and starts the next group with it).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Mapping, Sequence


def switch(name: str, environ: Mapping[str, str] | None = None) -> bool:
    """a 0 / 1 environment switch, default 0"""
    v = (os.environ if environ is None else environ).get(name, "0").strip()
    if v not in ("0", "1", ""):
        raise ValueError(f"{name} must be 0 or 1, got {v!r}")
    return v == "1"


def positive(name: str, default: int, environ: Mapping[str, str] | None = None) -> int:
    v = (os.environ if environ is None else environ).get(name, "").strip()
    n = int(v) if v else int(default)
    if n < 1:
        raise ValueError(f"{name} must be at least 1, got {n}")
    return n


@dataclass(frozen=True)
class Candidate:
    tokens: Sequence[int]  # the whole prompt
    start: int  # the tokens before it are cached
    forms: tuple[int, ...]  # rows of each of its passes, in order

    @property
    def left(self) -> int:
        return len(self.tokens) - self.start


def round_rows(forms: Sequence[Sequence[int]]) -> int:
    """the most rows alive at once when pass r of every prompt runs in round r"""
    n = max((len(f) for f in forms), default=0)
    return max((sum(f[r] for f in forms if r < len(f)) for r in range(n)), default=0)


def common_prefix(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    lo, step = 0, 4096
    while lo < n and a[lo : lo + step] == b[lo : lo + step]:
        lo += step
    lo = min(lo, n)
    while lo < n and a[lo] == b[lo]:
        lo += 1
    return lo


def gives_longer_start(earlier: Candidate, later: Candidate, grid: int) -> bool:
    """`earlier`'s prefill leaves restore points at its grid multiples past its start and at its end. True when one of
    them is a prefix of `later` past the start `later` has now: run one after another, `later` would reuse it."""
    top = min(common_prefix(earlier.tokens, later.tokens), len(later.tokens) - 1)
    if top <= max(earlier.start, later.start):
        return False
    P = len(earlier.tokens)
    h = P if P <= top else top // grid * grid
    return h > max(earlier.start, later.start)


@dataclass(frozen=True)
class Rule:
    """max_tokens: the tokens a group may still have to compute; max_rows: the rows alive at once (the memory of one
    full pass); grid: the distance of the restore points; max_prompts: the prompts in a group."""

    max_tokens: int
    max_rows: int
    grid: int
    max_prompts: int

    def admits(self, group: Sequence[Candidate], c: Candidate) -> bool:
        """`c` may join `group` (an empty group takes any prompt: alone it runs as it always did)"""
        if not group:
            return True
        return (len(group) < self.max_prompts
                and sum(g.left for g in group) + c.left <= self.max_tokens
                and round_rows([g.forms for g in group] + [c.forms]) <= self.max_rows
                and not any(gives_longer_start(g, c, self.grid) for g in group))
