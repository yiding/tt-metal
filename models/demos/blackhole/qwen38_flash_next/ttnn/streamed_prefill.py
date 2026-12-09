# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Layer-major streamed prefill: the hybrid (TP1 / TP2) prompt prefill whose offloaded MoE layers stream to the device.

The chunked driver (``tools/qwen38_prefill_driver.py``) runs a prompt **pass-major**: every pass (slab, 128-row chunk,
32-row chunk, padded tail) goes through all 48 layers before the next pass starts, so a layer whose routed experts do
not live in device DRAM would be uploaded once per pass.  This module runs the same passes **layer-major**: layer 0 over
every pass, then layer 1 over every pass, ...  Each offloaded layer's expert groups are uploaded **once per prompt**
into one of two slot sets (``bf4.Qwen38BF4PrefillStreamer``) on command queue 1, while command queue 0 computes the
layer before it.

Why the result is the pass-major result: layer L of pass c reads only layer L's own state after pass c - 1 (GDN
recurrent state and FIR history, QSA KV / index caches written by the earlier passes, the PLE history on layer 1) and
the pass's own inputs, so running layer L over passes 0..n-1 in order, then layer L + 1, computes the same thing.
What pass-major keeps once per form and layer-major needs once per pass is held here:

- the residual rows of every pass between layers (``[1,4,rows,2560/TP]`` BF16: 20 KB per prompt row at TP1, 10 KB at
  TP2; 32k rows = 0.67 / 0.34 GB per device);
- per pass: its device position scalar (the QSA inputs are derived from it per (QSA layer, pass): ~16 KB of per-row
  tables per pass would be 0.5 GB at 32k), its four RoPE row tensors (uploaded once), and for the 32-row form the GDN /
  PLE commit selectors (one set for full chunks, one for the padded tail);
- the PLE rows (layer 1 only) are copied into the form's persistent rows right before each pass's layer-1 call.

The per-form chunk states (GDN rows bodies, QSA kept rows, the MoE instances and their combine buffer) are the
chain's own, used by one (layer, pass) at a time.  The hand-off is the driver's ``finish_prefill`` from the 32-row
state, so the decode state after it is exactly the pass-major one.

Eager only (uploads and events cannot be captured).  A prompt whose residual rows would not fit the free DRAM runs in
several layer-major groups of passes (each uploads the offloaded layers once).

With MTP drafting (U6: the chain's ``mtp`` / ``long_mtp`` chunk extensions) the MTP layer runs as a 49th layer after
layer 47: per pass, its rows on that pass's layer-47 residual rows with the tokens one position ahead (the driver's
rule: the prompt shifted by one, then ``following_token``; the padded tail pads them), the 32-row extension for the
32-row passes, the 128-row twin for the 128-row passes and, for a slab, the twin's whole-slab form (one pass of the
MTP layer over the slab on the slab state's buffers, U10; bitwise the slices up to the prompt end) when the chain
allocated it (``QWEN38_MTP_WHOLE_SLAB``, default on), else its slab form (128-row slices).  Its MoE
(flat MoE layer 48) is resident or streamed like any other layer; the hand-off includes the MTP layer's.

Entry point for the session (TP != 4): :class:`Qwen38StreamedPrefill` -- the chunked driver's constructor and ``run``
signature, plus the streamer.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import torch
from loguru import logger

import ttnn
from models.demos.blackhole.qwen38_flash_next import mrope, vision_splice
from models.demos.blackhole.qwen38_flash_next.config import DIMS
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_prefill_driver import (
    CHUNK_PAD_TOKEN_ID,
    Qwen38ChunkPrefill,
    Qwen38PrefillResult,
    Qwen38PrefillTiming,
    alignment_steps,
    chunk_accepts,
    lead_in_rows,
    long_chunk_count,
    require_tile_aligned_long_forms,
    slab_count,
)
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn import qsa as qsa_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import (
    CHUNK_ROWS,
    LONG_CHUNK_ROWS,
    MAX_SLAB_ROWS,
    TP_SIZE,
    is_slab_rows,
    replicate_tensor_2d_mesh_mapper,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.layer import (
    Qwen38TTNNLayerType,
    Qwen38TTNNRowGroupPass,
    row_group_pass_rows,
    row_group_rows,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.prefill_dense import MAX_ROW_GROUP_ROWS
from models.demos.blackhole.qwen38_flash_next.ttnn.model import Qwen38TTNNRoPEInputs

BACKBONE_LAYERS = DIMS.layers
PLE_LAYER = DIMS.ple_checkpoint_layer
RESIDUAL_BRANCHES = DIMS.residual_branches
HIDDEN_SIZE = DIMS.hidden_size
# T15: image prompts (feature rows) take the streamed path from the same cutoff as text (default on).
# ``QWEN38_STREAMED_IMAGES=0`` restores VS4's routing: every prompt with feature rows runs the pass-major chunk driver.
STREAMED_IMAGES_ENV = "QWEN38_STREAMED_IMAGES"


def streamed_images_from_env(environ=None) -> bool:
    """``QWEN38_STREAMED_IMAGES``: image prompts on the streamed path (unset: on; 0 / off: VS4's chunk driver)."""

    value = (os.environ if environ is None else environ).get(STREAMED_IMAGES_ENV, "1").strip().lower()
    if value in ("1", "true", "on", "yes", ""):
        return True
    if value in ("0", "false", "off", "no"):
        return False
    raise ValueError(f"{STREAMED_IMAGES_ENV} must be 0 or 1, got {value!r}")


def _pad_prefix(tokens: Sequence[int]) -> list[int]:
    """``out[i]`` = the image pads among ``tokens[:i]`` (the feature cursor of row i)."""

    out = [0]
    for token in tokens:
        out.append(out[-1] + (int(token) == mrope.IMAGE_TOKEN_ID))
    return out


# BF16 residual rows of one prompt row held between layers, per device.
RESIDUAL_BYTES_PER_ROW = RESIDUAL_BRANCHES * (HIDDEN_SIZE // TP_SIZE) * 2
# DRAM kept free beyond the held residual rows when a group's size is derived from the free DRAM: a pass's transients
# inside one layer (the 2048-row slab's measured working set is ~1 GB, prefill_dense.SLAB_WORKING_SET_BYTES) and margin.
GROUP_DRAM_RESERVE_BYTES = 1536 << 20


@dataclass(frozen=True)
class Qwen38StreamedPass:
    """One pass of the plan: its form (``slab`` / ``long`` / ``short``), chunk state, token rows (padded for the
    tail), accept count (32-row form; None otherwise), first row within the prefill and absolute start position."""

    kind: str
    chunk_state: Any
    tokens: tuple[int, ...]
    real_rows: int
    accepted: int | None
    start: int
    position: int

    @property
    def rows(self) -> int:
        return int(self.chunk_state.rows)

    @property
    def padded(self) -> bool:
        """A padded long pass (128-row chunk or slab): its rows past ``real_rows`` are pad rows (its next pass starts
        at its last real row + 1).  The 32-row tail pads through its accept count instead."""

        return self.kind != "short" and self.real_rows < self.rows


@dataclass(frozen=True)
class Qwen38StreamedLayerTiming:
    """Host-side times of one layer in a group: the enqueue of its passes (the upload excluded), the host time
    blocked in its upload (0 for a resident layer) and, in profile mode, the device time of its passes (synchronized
    before and after) and of the upload alone."""

    layer_index: int
    resident: bool
    enqueue_ms: float
    upload_ms: float
    device_ms: float | None = None


@dataclass(frozen=True)
class Qwen38StreamedPrefillStats:
    passes: int
    pass_rows: tuple[int, ...]
    groups: int
    resident_layers: int
    uploads: int
    upload_bytes_per_device: int
    upload_host_ms: float  # host time blocked in the uploads (each includes its wait for the slot's previous layer)
    prepare_ms: float  # host input preparation (n-gram lookups, row packing) of every pass
    inputs_ms: float  # the per-pass device inputs: token rows + embedding, RoPE rows, positions, selectors
    loop_ms: float  # the layer loop's host wall (enqueue + upload blocking), all groups
    drain_ms: float  # the device finishing after the last enqueue
    handoff_ms: float
    layers: tuple[Qwen38StreamedLayerTiming, ...] = ()
    profile: bool = False
    traced_bodies: int = 0  # (layer, pass) bodies replayed from the slab traces (W25)
    eager_slab_bodies: int = 0  # (layer, slab pass) bodies run eagerly (QSA layers, padded passes, untraced forms)
    ple_wait_ms: float = 0.0  # host time the layer-1 PLE copies waited for the background n-gram table read (W39)
    row_groups: tuple[int, ...] = ()  # T1: the rows of each row group of the prefill (consecutive full slabs)
    row_group_bodies: int = 0  # (layer, row group) bodies run on the row-group schedule

    def summary(self) -> dict:
        upload_s = self.upload_host_ms / 1e3
        total_bytes = self.uploads * self.upload_bytes_per_device
        return {
            "passes": self.passes,
            "pass_rows": list(self.pass_rows),
            "groups": self.groups,
            "resident_layers": self.resident_layers,
            "uploads": self.uploads,
            "upload_gb_per_device": round(total_bytes / 1e9, 3),
            "upload_host_ms": round(self.upload_host_ms, 1),
            "upload_gbps_host_blocked": round(total_bytes / 1e9 / upload_s, 2) if upload_s else None,
            "prepare_ms": round(self.prepare_ms, 1),
            "inputs_ms": round(self.inputs_ms, 1),
            "loop_ms": round(self.loop_ms, 1),
            "drain_ms": round(self.drain_ms, 1),
            "handoff_ms": round(self.handoff_ms, 1),
            "profile": self.profile,
            "traced_bodies": self.traced_bodies,
            "eager_slab_bodies": self.eager_slab_bodies,
            "ple_wait_ms": round(self.ple_wait_ms, 1),
            "row_groups": list(self.row_groups),
            "row_group_bodies": self.row_group_bodies,
        }


@dataclass(frozen=True)
class _PendingPLERows:
    """A pass's n-gram rows still being read (``ple.Qwen38PLEPendingRows``, stream ``index``)."""

    pending: Any
    index: int


def _slab_forms(slab_state) -> tuple[Any, ...]:
    """The slab states, largest first: None, one state, or a sequence of states of distinct slab row counts."""

    if slab_state is None:
        return ()
    states = tuple(slab_state) if isinstance(slab_state, (tuple, list)) else (slab_state,)
    rows = [int(state.rows) for state in states]
    if len(set(rows)) != len(rows) or any(not is_slab_rows(count) for count in rows):
        raise ValueError(f"slab states must hold distinct slab row counts, got {rows}")
    return tuple(sorted(states, key=lambda state: -int(state.rows)))


# Seconds per (eager, layer-major) streamed pass of each form, the whole 48 layers, at TP2 / TP1: the planner's cost
# table (``plan_passes(pass_costs=)``); a form missing from the table takes the cost interpolated by rows.
# TP2 (W44, lab note "2026-11-25 - q38fn pass plan"): re-measured under the row-group schedule (q38fn/main 8772abdb:
# row groups, grouped MoE, fused GR / GDN) as the layer-loop time one more pass of the form adds after N full slabs
# (forced layouts, min of 2-3 runs, load 1.3-2.9).  The small passes cost what the host takes to enqueue them on short
# prompts and what the device takes on long ones (the row groups' device time hides their host time):
#   after N slabs:     1 (2k)  2 (4k)  4 (8k)  8 (16k)  14 (29k)
#   32-row chunk       0.32    0.36    0.35    0.21     0.12      (per chunk, 4 chunks)
#   128-row chunk              0.73    0.72    0.37     0.30
#   512-row slab       0.48    0.53    0.38    0.29     0.27-0.33 (padded 512: the same)
#   2048-row slab alone 0.61-0.64 at every length (12 -> 13, 14 -> 15, 8 -> 9, 4 -> 5, 2 -> 3 slabs)
# One table serves both regimes: its choices are the measured best (or within 0.03 s of it) on both ends -- one 32-row
# chunk, else a padded 512-row slab up to 512 rows, else a padded 2048-row slab; the 128-row chunk is never cheaper
# than a padded 512.  The 2048 entry is a slab that runs **alone** (the per-pass body: moe_compute, the GR chain): a
# slab inside a row group costs ``ROW_GROUP_SLAB_COSTS``.  TP1 (no row groups): measured 2026-11-19 at load 1.5-2.4
# (U8, the lab note "2026-11-19 - q38fn prefill pad"; forced plans [2048] + N x form, N = 1 vs 4, min of 2-3 runs).
PASS_COSTS: dict[int, dict[int, float]] = {
    2: {CHUNK_ROWS: 0.25, LONG_CHUNK_ROWS: 0.50, 512: 0.40, 2048: 0.61},
    1: {CHUNK_ROWS: 0.19, LONG_CHUNK_ROWS: 0.36, 512: 0.91, 2048: 3.43},
}
# Seconds per full-size slab inside a row group of each size (``row_group_split``), the whole 48 layers, at TP2: the
# planner prices a run of consecutive full-size slabs by its row groups, so a remainder runs as one padded slab
# that joins the run when that is cheaper (W44).  Measured as above (layer loop): 8 slabs (one 16384 group) 3.24-3.36 s,
# 10 (8 + 2) 4.30, 12 (8 + 4) 4.91, 14 (8 + 4 + 2) 5.91, 15 (8 + 4 + 2 + 1) 6.55, 16 (8 + 8) 6.37 s; 4 (8192) 2.04,
# 6 (4 + 2) 2.98 s.  A size missing from the table takes the nearest entries' cost.
ROW_GROUP_SLAB_COSTS: dict[int, dict[int, float]] = {
    2: {4096: 0.50, 8192: 0.39, 16384: 0.40},
}
# Costs closer than this are a tie: the plan without a padded pass (then the one with fewer pad rows) wins.
PASS_COST_TIE_SECONDS = 0.02


def pass_cost(costs: dict[int, float], rows: int) -> float:
    """The cost of a ``rows``-row pass from a table: the entry, else linear in rows between the two nearest entries
    (beyond the largest: its cost per row)."""

    if rows in costs:
        return float(costs[rows])
    known = sorted(costs)
    if not known:
        raise ValueError("an empty pass cost table")
    below = [count for count in known if count < rows]
    above = [count for count in known if count > rows]
    if not below:
        return float(costs[known[0]])
    if not above:
        return float(costs[known[-1]]) * rows / known[-1]
    low, high = below[-1], above[0]
    return float(costs[low]) + (float(costs[high]) - float(costs[low])) * (rows - low) / (high - low)


@dataclass(frozen=True)
class Qwen38PassLayout:
    """The forms of a prefill's rows after the lead-in: full long passes (largest first), then either full 32-row
    chunks or one padded long pass (``padded = (form rows, real rows)``), then the 32-row tail of ``tail`` rows."""

    longs: tuple[int, ...]
    shorts: int
    padded: tuple[int, int] | None
    tail: int
    cost: float


def row_group_slab_cost(costs: dict[int, float], rows: int) -> float:
    """The cost per slab of a ``rows``-row row group from :data:`ROW_GROUP_SLAB_COSTS`: the entry, else linear between
    the nearest entries (outside them: the nearest entry)."""

    if rows in costs:
        return float(costs[rows])
    known = sorted(costs)
    if not known:
        raise ValueError("an empty row-group cost table")
    below = [size for size in known if size < rows]
    above = [size for size in known if size > rows]
    if not below:
        return float(costs[known[0]])
    if not above:
        return float(costs[known[-1]])
    low, high = below[-1], above[0]
    return float(costs[low]) + (float(costs[high]) - float(costs[low])) * (rows - low) / (high - low)


def slab_run_cost(slabs: int, costs: dict[int, float], row_groups: dict[int, float]) -> float:
    """The cost of a run of ``slabs`` consecutive full-size slab passes under the row-group schedule: each row group of
    :func:`row_group_split` at its size's cost per slab, a remainder slab alone at ``costs[MAX_SLAB_ROWS]``."""

    total = 0.0
    for count in row_group_split(slabs, tuple(row_groups)):
        if count == 1:
            total += pass_cost(costs, MAX_SLAB_ROWS)
        else:
            total += count * row_group_slab_cost(row_groups, count * MAX_SLAB_ROWS)
    return total


def cheapest_layout(
    count: int,
    long_rows: Sequence[int],
    costs: dict[int, float],
    *,
    room: int | None = None,
    row_groups: dict[int, float] | None = None,
) -> Qwen38PassLayout:
    """The cheapest layout of ``count`` rows from ``P % 128 == 0`` under ``costs`` (seconds per pass of each form).

    The rule: the rows below the 32-row tail (``count - count % 32``) are covered either exactly by full long passes
    and full 32-row chunks, or by full long passes and **one padded long pass** whose real rows are the rest (a
    multiple of 32, so the tail and the hand-off stay the 32-row form's).  The full long passes are the cheapest cover
    of their rows (a knapsack over the long forms in 128-row units); among equal costs (within
    :data:`PASS_COST_TIE_SECONDS`) the unpadded layout, then fewer pad rows, wins.  ``room`` bounds the rows a padded
    pass may reach past the plan's start (the cache capacity).

    ``row_groups`` (``{row-group rows: seconds per slab}``, :data:`ROW_GROUP_SLAB_COSTS`; the runner passes it when the
    row-group schedule runs) prices the full-size slabs as a run (:func:`slab_run_cost`) instead of per pass: see
    :func:`_row_group_layout`."""

    long_rows = sorted({int(rows) for rows in long_rows}, reverse=True)
    if any(rows % LONG_CHUNK_ROWS for rows in long_rows):
        raise ValueError(f"long forms are multiples of {LONG_CHUNK_ROWS} rows, got {long_rows}")
    if row_groups and MAX_SLAB_ROWS in long_rows:
        return _row_group_layout(count, long_rows, costs, room, row_groups)
    tail = count % CHUNK_ROWS
    body = count - tail
    tail_cost = pass_cost(costs, CHUNK_ROWS) if tail else 0.0
    units = body // LONG_CHUNK_ROWS
    best = [0.0] + [float("inf")] * units
    pick: list[int | None] = [None] * (units + 1)
    for unit in range(1, units + 1):
        for rows in long_rows:  # largest first: a tie keeps the larger form
            size = rows // LONG_CHUNK_ROWS
            if size <= unit and best[unit - size] + pass_cost(costs, rows) < best[unit] - 1e-12:
                best[unit] = best[unit - size] + pass_cost(costs, rows)
                pick[unit] = rows

    def cover(unit: int) -> tuple[int, ...]:
        forms = []
        while unit:
            forms.append(pick[unit])
            unit -= pick[unit] // LONG_CHUNK_ROWS
        return tuple(sorted(forms, reverse=True))

    short_cost = pass_cost(costs, CHUNK_ROWS)
    candidates = []  # (cost, pad rows, layout)
    for unit in range(units, -1, -1):
        if best[unit] == float("inf"):
            continue
        rest = body - unit * LONG_CHUNK_ROWS
        cost = best[unit] + short_cost * (rest // CHUNK_ROWS) + tail_cost
        candidates.append((cost, 0, Qwen38PassLayout(cover(unit), rest // CHUNK_ROWS, None, tail, cost)))
        if not rest:
            continue
        for rows in long_rows:
            if rows <= rest or (room is not None and unit * LONG_CHUNK_ROWS + rows > room):
                continue
            cost = best[unit] + pass_cost(costs, rows) + tail_cost
            candidates.append((cost, rows - rest, Qwen38PassLayout(cover(unit), 0, (rows, rest), tail, cost)))
    return _pick_layout(candidates)


def _pick_layout(candidates) -> Qwen38PassLayout:
    """The cheapest of ``(cost, pad rows, layout)`` candidates; within :data:`PASS_COST_TIE_SECONDS` of it the unpadded
    layout, then the one with fewer pad rows, then the cheaper one wins."""

    lowest = min(cost for cost, _, _ in candidates)
    near = [item for item in candidates if item[0] <= lowest + PASS_COST_TIE_SECONDS]
    return min(near, key=lambda item: (item[1], item[0]))[2]


# The row-group planner tries at most this many fewer full-size slabs than fit (their rows then run as smaller
# passes): covering two whole slabs of rows by smaller passes never pays under a measured table.
ROW_GROUP_PLAN_SLAB_SLACK = 2


def _row_group_layout(
    count: int, long_rows: Sequence[int], costs: dict[int, float], room: int | None, row_groups: dict[int, float]
) -> Qwen38PassLayout:
    """:func:`cheapest_layout` under the row-group schedule (W44).  The layout is the same shape -- ``n`` full-size
    slabs, then full smaller long passes, then full 32-row chunks or one padded long pass, then the tail -- but the
    slabs are priced as one run (:func:`slab_run_cost`: its row groups, a remainder slab alone).  A padded full-size
    slab right after the full slabs (no smaller long pass between) extends the run (``n + 1`` slabs: it may complete
    a row group); after a smaller long pass it runs alone.  ``n`` takes the largest counts that fit (down to
    :data:`ROW_GROUP_PLAN_SLAB_SLACK` fewer); the smaller long passes are the cheapest cover of their rows."""

    slab = MAX_SLAB_ROWS
    tail = count % CHUNK_ROWS
    body = count - tail
    tail_cost = pass_cost(costs, CHUNK_ROWS) if tail else 0.0
    short_cost = pass_cost(costs, CHUNK_ROWS)
    smaller = [rows for rows in long_rows if rows < slab]
    most = body // slab
    span = (min(most, ROW_GROUP_PLAN_SLAB_SLACK) + 1) * slab  # the rows the smaller forms may cover
    units = span // LONG_CHUNK_ROWS
    best = [0.0] + [float("inf")] * units  # the cheapest full smaller long passes of ``unit`` x 128 rows
    pick: list[int | None] = [None] * (units + 1)
    for unit in range(1, units + 1):
        for rows in smaller:  # largest first: a tie keeps the larger form
            size = rows // LONG_CHUNK_ROWS
            if size <= unit and best[unit - size] + pass_cost(costs, rows) < best[unit] - 1e-12:
                best[unit] = best[unit - size] + pass_cost(costs, rows)
                pick[unit] = rows

    def cover(unit: int) -> tuple[int, ...]:
        forms = []
        while unit:
            forms.append(pick[unit])
            unit -= pick[unit] // LONG_CHUNK_ROWS
        return tuple(sorted(forms, reverse=True))

    run_costs = {}

    def run(slabs: int) -> float:
        if slabs not in run_costs:
            run_costs[slabs] = slab_run_cost(slabs, costs, row_groups)
        return run_costs[slabs]

    candidates = []  # (cost, pad rows, layout)
    for slabs in range(most, max(most - ROW_GROUP_PLAN_SLAB_SLACK, 0) - 1, -1):
        rest = body - slabs * slab
        for unit in range(min(rest // LONG_CHUNK_ROWS, units), -1, -1):
            if best[unit] == float("inf"):
                continue
            left = rest - unit * LONG_CHUNK_ROWS
            longs = (slab,) * slabs + cover(unit)
            cost = run(slabs) + best[unit] + short_cost * (left // CHUNK_ROWS) + tail_cost
            candidates.append((cost, 0, Qwen38PassLayout(longs, left // CHUNK_ROWS, None, tail, cost)))
            if not left:
                continue
            for rows in long_rows:
                if rows <= left or (room is not None and slabs * slab + unit * LONG_CHUNK_ROWS + rows > room):
                    continue
                if rows == slab:
                    # right after the full slabs it extends their run, after a smaller long pass it runs alone
                    padded = run(slabs + 1) - run(slabs) if not unit else pass_cost(costs, slab)
                else:
                    padded = pass_cost(costs, rows)
                cost = run(slabs) + best[unit] + padded + tail_cost
                candidates.append((cost, rows - left, Qwen38PassLayout(longs, 0, (rows, left), tail, cost)))
    return _pick_layout(candidates)


def _greedy_layout(count: int, long_rows: Sequence[int]) -> Qwen38PassLayout:
    """The chunked driver's layout: each long form largest first as often as it fits, then full 32-row chunks."""

    longs = []
    left = count
    for rows in sorted(long_rows, reverse=True):
        number = left // rows
        longs += [rows] * number
        left -= number * rows
    return Qwen38PassLayout(tuple(longs), left // CHUNK_ROWS, None, left % CHUNK_ROWS, 0.0)


def plan_passes(
    tokens: Sequence[int],
    position: int,
    *,
    chunk_state: Any,
    long_chunk_state: Any | None,
    slab_state: Any | None,
    pad_token_id: int = CHUNK_PAD_TOKEN_ID,
    pass_costs: dict[int, float] | None = None,
    context_end: int | None = None,
    window: tuple[int, int] | None = None,
    row_groups: dict[int, float] | None = None,
) -> list[Qwen38StreamedPass]:
    """The chunked driver's plan of a 32-aligned prefill of ``tokens`` from ``position``: full 32-row chunks up to
    ``P % 128 == 0`` when slabs or 128-row chunks follow (``lead_in_rows``), slabs, then 128-row chunks, then full
    32-row chunks and one padded tail (accept ``r - 1``).  ``slab_state`` may be a sequence of slab states of different
    row counts (layer-major only): the largest slabs first, then each smaller one on the remainder.

    With ``pass_costs`` (seconds per pass of each form, :data:`PASS_COSTS`) the rows after the lead-in take
    :func:`cheapest_layout`: the remainder after the full long passes may run as one **padded** long pass (a 128-row
    chunk or a slab whose rows past ``real_rows`` are pad tokens; the next pass starts at its last real row + 1)
    instead of a cascade of smaller passes.  A padded pass never reaches past ``context_end`` (the cache capacity).
    ``row_groups`` (:func:`planner_row_groups`) prices the full-size slabs by the row groups they run in.

    ``window = (origin, count)`` plans ``tokens`` as the passes of a ``count``-row prefill from ``origin`` that cover
    ``[position, position + len(tokens))``: the prefix cache splits a prompt at block boundaries (it saves the state at
    a checkpoint, or restores one and continues) and each piece must run exactly the passes the unsplit prompt runs, so
    the tokens match bitwise.  The window must start and end on pass boundaries of that plan (the full long passes come
    first, so a block-aligned split inside them always does); otherwise this raises."""

    if window is not None:
        return _plan_window(
            tokens,
            position,
            window,
            chunk_state=chunk_state,
            long_chunk_state=long_chunk_state,
            slab_state=slab_state,
            pad_token_id=pad_token_id,
            pass_costs=pass_costs,
            context_end=context_end,
            row_groups=row_groups,
        )
    tokens = list(tokens)
    long_forms = long_chunk_state is not None or slab_state is not None
    lead = lead_in_rows(position, len(tokens)) if tokens and long_forms else 0
    states = {int(state.rows): state for state in _slab_forms(slab_state)}
    if long_chunk_state is not None:
        states[LONG_CHUNK_ROWS] = long_chunk_state
    left = len(tokens) - lead
    if pass_costs is not None and states:
        room = None if context_end is None else context_end - position - lead
        layout = cheapest_layout(left, tuple(states), pass_costs, room=room, row_groups=row_groups)
    else:
        layout = _greedy_layout(left, tuple(states))
    passes: list[Qwen38StreamedPass] = []
    offset = 0

    def add(kind: str, state: Any, rows: int, real: int, accepted: int | None) -> None:
        nonlocal offset, position
        real_tokens = tuple(tokens[offset : offset + real])
        padded = real_tokens + (pad_token_id,) * (rows - real)
        passes.append(Qwen38StreamedPass(kind, state, padded, real, accepted, offset, position))
        offset += real
        position += real

    for _ in range(lead // CHUNK_ROWS):
        add("short", chunk_state, CHUNK_ROWS, CHUNK_ROWS, CHUNK_ROWS - 1)  # the lead-in: full 32-row chunks
    for rows in layout.longs:
        add("long" if rows == LONG_CHUNK_ROWS else "slab", states[rows], rows, rows, None)
    if layout.padded is not None:
        rows, real = layout.padded
        add("long" if rows == LONG_CHUNK_ROWS else "slab", states[rows], rows, real, None)
    for _ in range(layout.shorts):
        add("short", chunk_state, CHUNK_ROWS, CHUNK_ROWS, CHUNK_ROWS - 1)
    if layout.tail:
        add("short", chunk_state, CHUNK_ROWS, layout.tail, layout.tail - 1)
    require_tile_aligned_long_forms((item.kind, item.position) for item in passes)
    return passes


def cover_warm_rows(slab_rows: Sequence[int], long_chunks: bool = True, *, full_longs: int = 1) -> int:
    """The rows of :func:`plan_cover_passes`' warm prompt for these forms (``full_longs`` full 128-row chunks)."""

    slabs = sorted({int(rows) for rows in slab_rows}, reverse=True)
    rows = sum(slabs) + sum(count - LONG_CHUNK_ROWS for count in slabs)
    if long_chunks:
        rows += full_longs * LONG_CHUNK_ROWS + (LONG_CHUNK_ROWS - CHUNK_ROWS)
    return rows + CHUNK_ROWS + COVER_TAIL_ROWS


COVER_TAIL_ROWS = 7


def plan_cover_passes(
    tokens: Sequence[int],
    position: int,
    *,
    chunk_state: Any,
    long_chunk_state: Any | None,
    slab_state: Any | None,
    pad_token_id: int = CHUNK_PAD_TOKEN_ID,
) -> list[Qwen38StreamedPass]:
    """A warm plan over every form the cost-table planner can run, full and padded, from ``P % 128 == 0``: each slab
    form full (largest first), a full 128-row chunk, each slab form padded (``rows - 128`` real rows), a padded 128-row
    chunk (96 real rows: the PLE's partial-block commit), a full 32-row chunk and a 7-row tail.  ``tokens`` holds
    exactly :func:`cover_warm_rows` tokens (with any ``full_longs >= 1``: more full 128-row chunks).  Every program of the padded forms compiles here (the chain forbids
    program cache misses after its open)."""

    tokens = list(tokens)
    if position % LONG_CHUNK_ROWS:
        raise ValueError(f"the cover plan starts at P % {LONG_CHUNK_ROWS} == 0, got {position}")
    slabs = _slab_forms(slab_state)
    slab_rows = [int(state.rows) for state in slabs]
    has_long = long_chunk_state is not None
    base = cover_warm_rows(slab_rows, has_long, full_longs=0)
    extra = len(tokens) - base
    # any number (>= 1) of full 128-row chunks: the prompt can reach the runner's minimum streamed rows
    full_longs = extra // LONG_CHUNK_ROWS if has_long else 0
    if len(tokens) != cover_warm_rows(slab_rows, has_long, full_longs=full_longs) or (has_long and full_longs < 1):
        raise ValueError(
            f"the cover plan takes {cover_warm_rows(slab_rows, has_long)} (+ 128 k) tokens, got {len(tokens)}"
        )
    passes: list[Qwen38StreamedPass] = []
    offset = 0

    def add(kind: str, state: Any, rows: int, real: int, accepted: int | None) -> None:
        nonlocal offset, position
        real_tokens = tuple(tokens[offset : offset + real])
        passes.append(
            Qwen38StreamedPass(
                kind, state, real_tokens + (pad_token_id,) * (rows - real), real, accepted, offset, position
            )
        )
        offset += real
        position += real

    for state in slabs:
        add("slab", state, int(state.rows), int(state.rows), None)
    for _ in range(full_longs):
        add("long", long_chunk_state, LONG_CHUNK_ROWS, LONG_CHUNK_ROWS, None)
    for state in slabs:
        add("slab", state, int(state.rows), int(state.rows) - LONG_CHUNK_ROWS, None)
    if long_chunk_state is not None:
        add("long", long_chunk_state, LONG_CHUNK_ROWS, LONG_CHUNK_ROWS - CHUNK_ROWS, None)
    add("short", chunk_state, CHUNK_ROWS, CHUNK_ROWS, CHUNK_ROWS - 1)
    add("short", chunk_state, CHUNK_ROWS, COVER_TAIL_ROWS, COVER_TAIL_ROWS - 1)
    require_tile_aligned_long_forms((item.kind, item.position) for item in passes)
    return passes


def group_passes(passes: Sequence[Qwen38StreamedPass], max_rows: int | None) -> list[list[Qwen38StreamedPass]]:
    """Consecutive groups of passes holding at most ``max_rows`` rows each (one group when None); a pass larger than
    the cap is a group of its own."""

    if max_rows is None:
        return [list(passes)] if passes else []
    groups: list[list[Qwen38StreamedPass]] = []
    current: list[Qwen38StreamedPass] = []
    held = 0
    for item in passes:
        if current and held + item.rows > max_rows:
            groups.append(current)
            current, held = [], 0
        current.append(item)
        held += item.rows
    if current:
        groups.append(current)
    return groups


def _score_blocks(model, item: Qwen38StreamedPass, override: int | None = None) -> int | None:
    """A slab pass's QSA score width (``qsa.slab_score_blocks`` of its position: the slab path bounded by the position
    instead of the allocated context); None for the chunk forms. ``override`` (the runner's
    ``score_blocks_override``: the open's width warm) forces the width of every slab pass."""

    if item.kind != "slab":
        return None
    blocks = int(model.allocated_context) // qsa_module.COMPRESS_RATIO
    if override is not None:
        return None if int(override) == blocks else int(override)
    return qsa_module.slab_score_blocks(item.position, item.rows, blocks)


def slab_width_warm_targets(model, state, *, mtp=None, rows: int | None = None) -> list[tuple[Any, Any]]:
    """The ``(QSA module, its generic attention state)`` pairs whose slab selection a width warm runs: one backbone
    QSA layer (every backbone QSA layer runs the same programs: the same shapes on the same paged / flat state form)
    and, with MTP drafting whose 128-row twin holds a whole-slab state of ``rows`` rows, the MTP layer (its own state
    form)."""

    qsa_layers = [index for index, layer in enumerate(model.layers) if layer.layer_type is Qwen38TTNNLayerType.QSA]
    if not qsa_layers:
        return []
    first = qsa_layers[0]
    targets = [(model.layers[first].attention, state.layers[first].attention)]
    whole = getattr(mtp, "has_slab_layer_state", None)
    if mtp is not None and callable(whole) and (rows is None or whole(rows)):
        targets.append((mtp.alignment.layer.attention, mtp.alignment.generic_state.attention))
    return targets


def warm_slab_score_widths(model, mesh, state, slab_state, widths: Sequence[int], *, mtp=None) -> dict[str, Any]:
    """W25: compile the width-dependent programs of the position-bounded slab selection (W24) for each score width in
    ``widths`` without a prefill: per slab form and width, the slab's QSA chunk inputs derived at that width
    (``qsa.derive_qsa_chunk_inputs``: the cut arange row and the hoisted block masks) and the slab selection
    (``_sparse_indices_slab``: the indexer's logical k, the score slices and concat, the TP sum's all-gather, the mask,
    the block top-k), on one backbone QSA layer and the MTP layer (:func:`slab_width_warm_targets`) with a zero index
    query. Everything else in a slab pass is width-independent (compiled by the open's streamed warm prompt).

    Changes no state: the selection reads the index cache and the page table only; its output and the derived inputs
    are released. Returns ``{"widths", "forms", "selections"}``."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.qsa import INDEX_HEAD_DIM, INDEX_QUERY_HEADS_PER_DEVICE

    forms = _slab_forms(slab_state)
    selections = 0
    scalar = _scalar_uint32(mesh, 0)
    try:
        for form in forms:
            rows = int(form.rows)
            constants = form.qsa_chunk_constants
            for module, attention_state in slab_width_warm_targets(model, state, mtp=mtp, rows=rows):
                query = module._allocate_replicated_tile_zeros((1, INDEX_QUERY_HEADS_PER_DEVICE, rows, INDEX_HEAD_DIM))
                try:
                    for width in widths:
                        chunk = qsa_module.derive_qsa_chunk_inputs(
                            scalar, model.qsa_position_constants, constants, score_blocks=int(width)
                        )
                        try:
                            ttnn.deallocate(module._sparse_indices_slab(query, attention_state, chunk, constants))
                        finally:
                            chunk.deallocate()
                        selections += 1
                finally:
                    ttnn.deallocate(query)
    finally:
        ttnn.deallocate(scalar)
    return {"widths": [int(width) for width in widths], "forms": [int(form.rows) for form in forms], "selections": selections}


def _scalar_uint32(mesh, value: int):
    return ttnn.from_torch(
        torch.full((1, 1, 1, 1), int(value), dtype=torch.int64).to(torch.uint32),
        dtype=ttnn.uint32,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
    )


def _scalar_fp32(mesh, value: float):
    return ttnn.from_torch(
        torch.full((1, 1, 1, 1), float(value)),
        dtype=ttnn.float32,
        layout=ttnn.TILE_LAYOUT,
        device=mesh,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
    )


# T1 (lab note "2026-11-25 - q38fn rowgroup schedule"): the row-group schedule. Consecutive full-size slab passes
# (``MAX_SLAB_ROWS`` rows each, padded or not) form row groups of these sizes (largest first); per layer a row group
# runs its attention per pass and its stateless sections (both gated residuals, the MoE) once over its rows
# (``Qwen38TTNNDecoderLayer.forward_row_group``), bitwise the per-pass bodies. ``QWEN38_ROW_GROUPS``: the sizes
# (comma-separated multiples of the slab rows), ``0`` / ``off`` the per-pass schedule (kept until T8). TP2 only by
# default (the speed target); TP1 keeps the per-pass schedule.
ROW_GROUP_ENV = "QWEN38_ROW_GROUPS"
# TP2 16384 since the grouped routed form (T2): its gain grows with the group's rows.
ROW_GROUP_SIZES_DEFAULT: dict[int, tuple[int, ...]] = {1: (), 2: (16384, 8192, 4096), 4: ()}


def parse_row_group_sizes(value: str | None, *, tp: int | None = None) -> tuple[int, ...]:
    """The row-group sizes of a ``QWEN38_ROW_GROUPS`` value (None or empty: the default for ``tp``), largest first."""

    tp = TP_SIZE if tp is None else tp
    if value is None or not value.strip():
        return ROW_GROUP_SIZES_DEFAULT.get(tp, ())
    text = value.strip().lower()
    if text in ("0", "off", "none"):
        return ()
    sizes = []
    for token in text.split(","):
        token = token.strip()
        if not token.isdigit():
            raise ValueError(f"{ROW_GROUP_ENV} takes comma-separated row counts or 0/off, got {value!r}")
        rows = int(token)
        if rows % MAX_SLAB_ROWS or not MAX_SLAB_ROWS < rows <= MAX_ROW_GROUP_ROWS:
            raise ValueError(
                f"{ROW_GROUP_ENV}: a row group is 2..{MAX_ROW_GROUP_ROWS // MAX_SLAB_ROWS} slabs of {MAX_SLAB_ROWS} "
                f"rows, got {rows}"
            )
        sizes.append(rows)
    return tuple(sorted(set(sizes), reverse=True))


def row_group_sizes_from_env(*, tp: int | None = None) -> tuple[int, ...]:
    return parse_row_group_sizes(os.environ.get(ROW_GROUP_ENV), tp=tp)


def planner_row_groups(
    sizes: Sequence[int], ready: bool, slab_traces: Any | None = None, *, tp: int | None = None
) -> dict[int, float] | None:
    """The planner's row-group prices (``plan_passes(row_groups=)``) for a runner that runs ``sizes`` once ``ready``:
    ``{size: seconds per slab}`` from :data:`ROW_GROUP_SLAB_COSTS` when the row-group schedule runs (sizes set, warmed)
    and the TP has a table, else None (every pass priced alone).  The captured slab bodies (``slab_traces``) do not
    change it since Q4c: they replace only a pass that runs alone, never a row group."""

    del slab_traces  # Q4c: the row groups run with or without the bodies
    table = ROW_GROUP_SLAB_COSTS.get(TP_SIZE if tp is None else tp)
    if not sizes or not ready or not table:
        return None
    return {int(size): row_group_slab_cost(table, int(size)) for size in sizes}


def row_group_split(slabs: int, sizes: Sequence[int]) -> list[int]:
    """The slab counts of the units a run of ``slabs`` consecutive full-size slab passes splits into: greedily the
    largest row group of ``sizes`` that fits, then a remainder of one slab (a per-pass unit)."""

    counts = sorted({int(size) // MAX_SLAB_ROWS for size in sizes} - {0}, reverse=True)
    units: list[int] = []
    left = int(slabs)
    while left:
        count = next((count for count in counts if count <= left), 1)
        units.append(count)
        left -= count
    return units


def row_group_units(passes: Sequence[Qwen38StreamedPass], sizes: Sequence[int]) -> list[tuple[int, ...]]:
    """The units of a group of passes, in plan order: each run of consecutive ``MAX_SLAB_ROWS``-row slab passes split
    greedily into row groups of ``sizes`` (largest first), every other pass (and a run's remainder) a unit of one."""

    sizes = sorted({int(size) for size in sizes}, reverse=True)
    units: list[tuple[int, ...]] = []
    run: list[int] = []

    def flush() -> None:
        at = 0
        for count in row_group_split(len(run), sizes):
            units.append(tuple(run[at : at + count]))
            at += count
        run.clear()

    for index, item in enumerate(passes):
        if item.kind == "slab" and item.rows == MAX_SLAB_ROWS:
            run.append(index)
        else:
            flush()
            units.append((index,))
    flush()
    return units


class Qwen38StreamedPrefill:
    """One prompt's layer-major prefill with the offloaded MoE layers streamed (see the module docstring).

    Same constructor arguments as the chunked driver (``Qwen38ChunkPrefill``) for the eager forms -- the generic
    ``state``, the 32-row ``chunk_state`` (required: the tail and the hand-off), optional ``long_chunk_state`` and
    ``slab_state`` (allocated beside it with ``base=chunk_state``; here also a sequence of slab states of different
    row counts, the largest run first), ``forced_step`` for the alignment steps -- plus
    ``streamer`` (``bf4.Qwen38BF4PrefillStreamer``).  ``mtp`` / ``long_mtp`` are the MTP-drafting chain's chunk
    extensions (``mtp_v2.Qwen38TTNNMTPChunkExtension``: the 32-row one and its 128-row twin, with the slab form when
    there is a slab).  No traces or lanes (TP4 features).  ``images`` (T14 / T15: the runner's ``stream_images``) takes
    image prompts' feature rows: each pass's pads get their rows through ``prepare_chunk_inputs(features=)`` and the
    pass form's feature rows, spliced by its embedding; the MTP layer's rows get those of the tokens one ahead.

    ``group_rows`` caps the prompt rows held between layers (None: the whole prompt when the free DRAM holds its
    residual rows, else groups sized from it); ``profile`` synchronizes around every layer and upload to time them
    separately (slower: no overlap).
    """

    def __init__(
        self,
        model: Any,
        mesh: Any,
        state: Any,
        chunk_state: Any,
        *,
        streamer: Any,
        forced_step: Callable[[int, tuple[int, int] | None], tuple[int, int] | None],
        long_chunk_state: Any | None = None,
        slab_state: Any | None = None,
        pad_token_id: int = CHUNK_PAD_TOKEN_ID,
        group_rows: int | None = None,
        profile: bool = False,
        mtp: Any | None = None,
        long_mtp: Any | None = None,
        pass_costs: dict[int, float] | None = None,
        cover_forms: bool = False,
        slab_traces: Any | None = None,
        row_group_sizes: Sequence[int] = (),
        row_groups_ready: bool = False,
        images: bool = False,
    ) -> None:
        if chunk_state is None or int(chunk_state.rows) != CHUNK_ROWS:
            raise ValueError(f"the streamed prefill needs the {CHUNK_ROWS}-row chunk state (the tail and the hand-off)")
        if long_chunk_state is not None and int(long_chunk_state.rows) != LONG_CHUNK_ROWS:
            raise ValueError(f"the long chunk state must hold {LONG_CHUNK_ROWS} rows, got {long_chunk_state.rows}")
        _slab_forms(slab_state)  # one slab state or several of distinct row counts
        if slab_state is not None and long_chunk_state is None:
            raise ValueError("a slab needs the 128-row chunk state (its remainder)")
        if group_rows is not None and (type(group_rows) is not int or group_rows <= 0):
            raise ValueError(f"group_rows must be a positive int or None, got {group_rows!r}")
        if streamer is None or not callable(getattr(streamer, "layer", None)):
            raise ValueError("the streamed prefill needs a prefill streamer (bf4.Qwen38BF4PrefillStreamer)")
        if mtp is not None:
            if int(mtp.rows) != CHUNK_ROWS:
                raise ValueError(f"the MTP chunk extension must be the {CHUNK_ROWS}-row one, got {mtp.rows} rows")
            if long_chunk_state is not None and (long_mtp is None or int(long_mtp.rows) != LONG_CHUNK_ROWS):
                raise ValueError("a long chunk state with MTP drafting needs the 128-row MTP chunk extension")
            largest_slab = max((int(form.rows) for form in _slab_forms(slab_state)), default=0)
            if largest_slab and int(getattr(long_mtp, "slab_rows", 0)) < largest_slab:
                raise ValueError(
                    f"a {largest_slab}-row slab with MTP drafting needs the 128-row twin's slab form of at least that "
                    f"many rows, got {getattr(long_mtp, 'slab_rows', None)!r}"
                )
        elif long_mtp is not None:
            raise ValueError("the 128-row MTP chunk extension needs the 32-row one")
        self.mtp = mtp
        self.long_mtp = long_mtp
        self._mtp_ahead: list[int] | None = None
        self.images = bool(images)  # T14 / T15: feature rows (image pads) taken; else refused (VS4)
        # T14: the prompt's feature rows (one per image pad of the streamed rows, in order) and the pads before each
        # row of the passes' tokens / of the MTP layer's tokens one ahead; None for text
        self._features: torch.Tensor | None = None
        self._pads_before: list[int] | None = None
        self._mtp_features: torch.Tensor | None = None
        self._mtp_pads_before: list[int] | None = None
        self.model = model
        self.mesh = mesh
        self.state = state
        self.chunk_state = chunk_state
        self.long_chunk_state = long_chunk_state
        self.slab_state = slab_state
        self.streamer = streamer
        self.forced_step = forced_step
        self.pad_token_id = pad_token_id
        self.group_rows = group_rows
        self.profile = bool(profile)
        # The planner's cost table (None: the chunked driver's plan, no padded long pass); ``cover_forms`` runs the
        # warm plan over every full and padded form instead (``plan_cover_passes``: the chain's warm pass at open).
        self.pass_costs = pass_costs
        self.cover_forms = bool(cover_forms)
        # Forces every slab pass's score width (``_score_blocks``): set only by the chain's open, which warms each
        # width of ``qsa.slab_score_widths`` (the position-bounded slab selection) before the decode captures.
        self.score_blocks_override: int | None = None
        # W25: the chain's captured slab bodies (slab_traces.Qwen38SlabTraces) or None (every body eager)
        self.slab_traces = slab_traces
        self._body_counts = [0, 0]  # traced, eager slab bodies of the current prefill
        self.last_stats: Qwen38StreamedPrefillStats | None = None
        # T1: the row-group sizes (row_group_units). They run only once their programs are compiled (``ready``: the
        # chain's cover warm ran ``warm_row_group`` for each, see ``row_groups_warmed``) and never with slab traces
        # (their bodies are per pass). The cover warm itself runs no row group: it compiles them.
        self.row_group_sizes = tuple(int(size) for size in row_group_sizes)
        self.row_groups_ready = bool(row_groups_ready)
        self.row_groups_warmed: tuple[int, ...] = ()
        self._row_group_rows: list[int] = []
        self._row_group_bodies = 0

    # ------------------------------------------------------------------ sizing

    def max_group_rows(self) -> int | None:
        """The prompt rows whose residual rows the free DRAM holds beside a pass's transients (None: no cap asked)."""

        if self.group_rows is not None:
            return self.group_rows
        view = ttnn.get_memory_view(self.mesh, ttnn.BufferType.DRAM)
        free = int(view.num_banks) * int(view.total_bytes_free_per_bank)
        rows = (free - GROUP_DRAM_RESERVE_BYTES) // RESIDUAL_BYTES_PER_ROW
        forms = (self.chunk_state, self.long_chunk_state, *_slab_forms(self.slab_state))
        largest = max(int(form.rows) for form in forms if form is not None)
        return max(largest, int(rows))

    # ------------------------------------------------------------------ run

    def run(
        self,
        token_ids: Sequence[int],
        *,
        start_position: int,
        ple_context: tuple[int, int] | None,
        time_each_chunk: bool = False,
        following_token: int | None = None,
        should_stop: Callable[[], str | None] | None = None,
        between_chunks: Callable[[int, int], None] | None = None,
        positions: mrope.Qwen38MRoPEPositions | None = None,
        features: torch.Tensor | None = None,
        window: tuple[int, int] | None = None,
    ) -> Qwen38PrefillResult:
        """Prefill ``token_ids`` at ``start_position ..`` (the caller's first decode step consumes the token after
        them); returns the position after the prefill and the n-gram context, as the chunked driver does.
        ``window = (origin, count)``: run the passes a ``count``-row prefill from ``origin`` runs over these tokens
        (:func:`plan_passes`; a prefix-cache split of that prefill).

        ``should_stop`` is polled before the device work and after the hand-off: a layer-major prefill has no pass
        boundary to stop at, so a stop asked during the layer loop takes effect after the whole prompt is committed
        (``stopped`` set, the position the full prompt's).  ``following_token`` is the MTP layer's token after the
        last prefilled one (required with ``mtp``).  ``between_chunks`` (lanes) is a TP4 feature and refused.

        ``features`` (with ``images``; refused otherwise): the tower's row of every image pad of ``token_ids`` in
        order, then, when ``following_token`` is a pad (a piece of an interleaved image prompt that stops inside an
        image; required with ``mtp``), that pad's row.  ``positions`` (the prompt's rotary positions) comes with them;
        pads never take the alignment steps."""

        del time_each_chunk  # a pass-major option: no per-chunk replays here
        if between_chunks is not None:
            raise ValueError("the streamed prefill runs no lanes admission (between_chunks is a TP4 lanes hook)")
        if features is not None and not self.images:
            raise ValueError("the streamed prefill takes text prompts only (T14: images=True streams feature rows)")
        tokens = [int(token) for token in token_ids]
        if features is not None and not int(features.shape[0]):
            features = None
        pads = sum(1 for token in tokens if token == mrope.IMAGE_TOKEN_ID)
        # T15: a piece of an interleaved image prompt may stop inside an image: its following token is then a pad, and
        # ``features`` carries that pad's row last (the MTP layer's last row reads it)
        following_pad = following_token is not None and int(following_token) == mrope.IMAGE_TOKEN_ID
        rows = 0 if features is None else int(features.shape[0])
        if rows != pads + int(following_pad and self.mtp is not None) and not (following_pad and rows == pads + 1):
            raise ValueError(
                f"{pads} image pads in the prefill{' and a pad following it' if following_pad else ''} vs {rows} "
                "feature rows"
            )
        if rows and positions is None:
            raise ValueError("image pads need the prompt's rotary positions (mrope) and their feature rows")
        if self.mtp is not None and following_token is None:
            raise ValueError("an MTP-drafting chain's prefill needs the token following the prefilled ones")
        if isinstance(start_position, bool) or type(start_position) is not int or start_position < 0:
            raise ValueError(f"start position must be a non-negative int, got {start_position!r}")
        if start_position + len(tokens) > self.model.allocated_context:
            raise ValueError(
                f"prefill of {len(tokens)} tokens from position {start_position} exceeds the allocated context "
                f"{self.model.allocated_context}"
            )
        if positions is not None and positions.length < start_position + len(tokens):
            raise ValueError(f"{positions.length} rotary positions for a prefill ending at {start_position + len(tokens)}")
        started_ns = time.perf_counter_ns()
        aligned = alignment_steps(start_position, len(tokens))
        if pads and any(token == mrope.IMAGE_TOKEN_ID for token in tokens[:aligned]):
            raise ValueError(
                f"image pads in the {aligned} alignment steps from position {start_position}: an image prompt's pads "
                "never take 1-row steps"
            )
        for token in tokens[:aligned]:
            ple_context = self.forced_step(token, ple_context)
        position = start_position + aligned
        remaining = tokens[aligned:]
        self._features = self._pads_before = self._mtp_features = self._mtp_pads_before = None
        if rows:
            # the alignment steps hold no pads: the features are the streamed rows' own, in order (then the following
            # pad's row, when the prefill stops inside an image)
            if pads:
                self._features = features[:pads]
                self._pads_before = _pad_prefix(remaining)
            if self.mtp is not None:
                # the MTP layer's tokens one ahead (remaining[1:] + following): the pads of remaining[1:] and of the
                # following token (a pad only when this prefill is a piece that stops inside an image)
                first_pad = int(remaining[0] == mrope.IMAGE_TOKEN_ID) if remaining else 0
                self._mtp_features = features[first_pad:]
                ahead = remaining[1:] + [int(following_token)]
                self._mtp_pads_before = _pad_prefix(ahead)
        if self.cover_forms:
            passes = plan_cover_passes(
                remaining,
                position,
                chunk_state=self.chunk_state,
                long_chunk_state=self.long_chunk_state,
                slab_state=self.slab_state,
                pad_token_id=self.pad_token_id,
            )
        else:
            passes = plan_passes(
                remaining,
                position,
                chunk_state=self.chunk_state,
                long_chunk_state=self.long_chunk_state,
                slab_state=self.slab_state,
                pad_token_id=self.pad_token_id,
                pass_costs=self.pass_costs,
                context_end=self.model.allocated_context,
                window=window,
                row_groups=self.planner_row_groups(),
            )
        stopped = None
        handoff_ms = 0.0
        if passes:
            if position % CHUNK_ROWS:
                raise AssertionError(f"passes must start at P % {CHUNK_ROWS} == 0, got P = {position}")
            # the padded tail chunk, or a padded long pass, writes rows (KV, compressed blocks) past the prompt
            end = max(item.position + item.rows for item in passes)
            if end > self.model.allocated_context:
                raise ValueError(
                    f"the padded passes end at {end}, past the allocated context {self.model.allocated_context}"
                )
            stopped = None if should_stop is None else should_stop()
            if stopped is None:
                # The MTP layer's tokens sit one position ahead: the rows shifted by one, then the following token.
                self._mtp_ahead = None if self.mtp is None else remaining[1:] + [int(following_token)]
                ple_context, handoff_ms = self._prefill(passes, ple_context, positions)
                position += len(remaining)
                stopped = None if should_stop is None else should_stop()
        stats = self.last_stats
        kinds = [item.kind for item in passes] if stopped is None or position > start_position + aligned else []
        timing = Qwen38PrefillTiming(
            alignment_steps=aligned,
            chunks=kinds.count("short"),
            tail_rows=(position - start_position - aligned) % CHUNK_ROWS,
            chunk_replay_ms=(),
            chunk_host_ms=(),
            verify_ms=None,
            handoff_ms=handoff_ms,
            wall_ms=(time.perf_counter_ns() - started_ns) / 1e6,
            traced=False,
            long_chunks=kinds.count("long"),
            slabs=kinds.count("slab"),
            slab_rows=max((int(form.rows) for form in _slab_forms(self.slab_state)), default=0),
        )
        return Qwen38PrefillResult(position, ple_context, timing, stopped, streamed=stats if passes else None)

    # ------------------------------------------------------------------ the layer-major body

    def _prepare(self, passes, ple_context, positions):
        """The host half of every pass (n-gram lookups and row packing), in plan order; returns the prepared inputs and
        the context after the prompt's real rows.

        W39: with a model that offers ``prepare_ple_rows`` the n-gram rows of every pass are hashed here (their
        contexts) and read from the table in one batch on a background thread (``self._pending_ple``); the passes'
        ``embedding_rows`` are ``(pending, pass index)`` handles until the layer-1 copies convert them
        (:meth:`_ple_embedding_rows`), so the read overlaps the token / RoPE rows here and the first layer's enqueue.
        Same rows as the per-pass lookups."""

        prepare_rows = getattr(self.model, "prepare_ple_rows", None)
        pending = None
        if prepare_rows is not None and passes:
            pending = prepare_rows([(list(item.tokens), item.real_rows) for item in passes], ple_context)
        self._pending_ple = pending
        prepared = []
        for index, item in enumerate(passes):
            chunk_positions = Qwen38ChunkPrefill._chunk_positions(positions, item.position, item.tokens)
            extra = {} if pending is None else {"ple_contexts": pending.contexts[index]}
            pass_features = self._pass_features(item)
            if pass_features is not None:
                extra["features"] = pass_features
            inputs = self.model.prepare_chunk_inputs(
                item.chunk_state, list(item.tokens), ple_context=ple_context, positions=chunk_positions, **extra
            )
            ple_context = inputs.contexts[item.real_rows]
            if pending is not None:
                inputs = replace(inputs, embedding_rows=_PendingPLERows(pending, index))
            prepared.append(inputs)
        return prepared, ple_context

    def _pass_features(self, item):
        """T14: the feature rows of a pass's image pads (its real rows; the padding is the pad token), None for text."""

        if self._features is None:
            return None
        first = self._pads_before[item.start]
        last = self._pads_before[item.start + item.real_rows]
        return self._features[first:last] if last > first else None

    def _mtp_pass_features(self, item):
        """T14: the feature rows of the MTP layer's tokens one ahead of a pass's real rows, None for text."""

        if self._mtp_features is None:
            return None
        first = self._mtp_pads_before[item.start]
        last = self._mtp_pads_before[item.start + item.real_rows]
        return self._mtp_features[first:last] if last > first else None

    def _ple_embedding_rows(self, inputs):
        """A pass's host PLE rows: prepared with its inputs, or (W39) converted from the background read."""

        rows = inputs.embedding_rows
        if isinstance(rows, _PendingPLERows):
            rows = self.model.host_ple_embedding_rows(rows.pending.rows(rows.index))
        return rows

    def _prefill(self, passes, ple_context, positions):
        model, mesh, state, streamer = self.model, self.mesh, self.state, self.streamer
        prepare_started = time.perf_counter_ns()
        try:
            prepared, ple_context = self._prepare(passes, ple_context, positions)
        except BaseException:
            self._finish_pending_ple()
            raise
        prepare_ms = (time.perf_counter_ns() - prepare_started) / 1e6

        ttnn.synchronize_device(mesh)
        # The forms this prompt uses, the 32-row one first (it seeds the GDN / PLE histories the others share).
        forms = [self.chunk_state]
        if any(item.kind in ("long", "slab") for item in passes) and self.long_chunk_state is not None:
            forms.append(self.long_chunk_state)
        for item in passes:
            if item.kind == "slab" and all(item.chunk_state is not form for form in forms):
                forms.append(item.chunk_state)
        for form in forms:
            model.reset_chunk_state_inplace(state, form)
        if self.mtp is not None:
            self.mtp.reset_chunk()
            if self.long_mtp is not None and len(forms) > 1:
                self.long_mtp.reset_chunk()

        groups = group_passes(passes, self.max_group_rows())
        self._body_counts = [0, 0]
        self._row_group_rows = []
        self._row_group_bodies = 0
        layer_timings: list[Qwen38StreamedLayerTiming] = []
        uploads = []
        inputs_ms = loop_ms = 0.0
        layers = list(model.layers) + ([] if self.mtp is None else [self.mtp.alignment.layer])
        originals = [layer.expert_streamer for layer in layers]
        processed = 0
        try:
            for layer in layers:
                layer.expert_streamer = streamer
            index = 0
            for group in groups:
                timings, group_uploads, group_inputs_ms, group_loop_ms = self._run_group(
                    group, prepared[index : index + len(group)]
                )
                index += len(group)
                layer_timings += timings
                uploads += group_uploads
                inputs_ms += group_inputs_ms
                loop_ms += group_loop_ms
                processed += 1
        except BaseException as error:
            model._mark_poisoned("streamed prefill", processed, error)
        finally:
            for layer, original in zip(layers, originals):
                layer.expert_streamer = original
            ple_wait_ms = self._finish_pending_ple()

        drain_started = time.perf_counter_ns()
        ttnn.synchronize_device(mesh)
        drain_ms = (time.perf_counter_ns() - drain_started) / 1e6
        handoff_started = time.perf_counter_ns()
        prefilled = passes[-1].start + passes[-1].real_rows + passes[0].position
        rope_shift = 0 if positions is None else min(positions.shift_at(prefilled), prefilled & ~3)
        model.finish_prefill(state, self.chunk_state, prefilled, rope_shift=rope_shift)
        if self.mtp is not None:
            self.mtp.finish_chunk(model, prefilled=prefilled)  # the MTP layer's hand-off (the driver's)
        ttnn.synchronize_device(mesh)
        handoff_ms = (time.perf_counter_ns() - handoff_started) / 1e6
        resident = sum(1 for timing in layer_timings[:BACKBONE_LAYERS] if timing.resident)
        self.last_stats = Qwen38StreamedPrefillStats(
            passes=len(passes),
            pass_rows=tuple(item.rows for item in passes),
            groups=len(groups),
            resident_layers=resident,
            uploads=len(uploads),
            upload_bytes_per_device=uploads[0].bytes_per_device if uploads else 0,
            upload_host_ms=sum(upload.host_ms for upload in uploads),
            prepare_ms=prepare_ms,
            inputs_ms=inputs_ms,
            loop_ms=loop_ms,
            drain_ms=drain_ms,
            handoff_ms=handoff_ms,
            layers=tuple(layer_timings),
            profile=self.profile,
            traced_bodies=self._body_counts[0],
            eager_slab_bodies=self._body_counts[1],
            ple_wait_ms=ple_wait_ms,
            row_groups=tuple(self._row_group_rows),
            row_group_bodies=self._row_group_bodies,
        )
        return ple_context, handoff_ms

    def _finish_pending_ple(self) -> float:
        """Drop the background PLE read of this prefill (waiting for it, never raising); its wait time."""

        pending, self._pending_ple = getattr(self, "_pending_ple", None), None
        if pending is None:
            return 0.0
        pending.wait()
        return pending.wait_ms

    def _group_inputs(self, group, prepared):
        """A group's per-pass device inputs: the embedded residual rows, the RoPE rows, the position scalar and the
        32-row form's selectors (the chunk state's accept scalar stays at a full chunk: a tail's selectors are built
        from a scalar of its own)."""

        model, mesh = self.model, self.mesh
        owned: list[Any] = []
        residuals, ropes, scalars, selectors, paddings = [], [], [], [], []
        full_selectors = None
        try:
            for item, inputs in zip(group, prepared):
                form = item.chunk_state
                ttnn.copy_host_to_device_tensor(inputs.token_rows, form.token_row)
                model.write_chunk_feature_rows(form.feature_rows, getattr(inputs, "feature_rows", None))
                residuals.append(
                    model._embed_residual_rows_from_device_token(form.token_row, feature_rows=form.feature_rows.tensor)
                )
                # Q4c: a position-0 slab pass of a form with QSA start bodies writes its RoPE rows into the form's
                # persistent ones (the start bodies read them; not owned)
                rope = None
                if self.slab_traces is not None and getattr(self, "score_blocks_override", None) is None:
                    rope = self.slab_traces.rope_for(item, inputs.rope_rows)
                if rope is None:
                    rope_tensors = [
                        ttnn.to_device(host, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG) for host in inputs.rope_rows
                    ]
                    owned.extend(rope_tensors)
                    rope = Qwen38TTNNRoPEInputs(None, *rope_tensors)  # released through ``owned``
                ropes.append(rope)
                scalar = _scalar_uint32(mesh, item.position)
                owned.append(scalar)
                scalars.append(scalar)
                # a padded long pass's masks and history selects (host images: no device program); Q4c: written into
                # the form's persistent padding when the slab traces hold its padded bodies
                padding = None
                if item.padded and self.slab_traces is not None:
                    padding = self.slab_traces.padding_for(item)
                if padding is None and item.padded:
                    padding = gdn_module.build_rows_padding(mesh, item.real_rows, item.rows)
                paddings.append(padding)
                if item.kind != "short":
                    selectors.append(None)
                elif item.accepted == CHUNK_ROWS - 1:
                    if full_selectors is None:
                        full_selectors = gdn_module.build_rows_selectors(form.accepted, form.rows_constants)
                    selectors.append(full_selectors)
                else:
                    accepted = _scalar_fp32(mesh, item.accepted)
                    owned.append(accepted)
                    selectors.append(gdn_module.build_rows_selectors(accepted, form.rows_constants))
        except BaseException:
            for residual in residuals:
                ttnn.deallocate(residual)
            for tensor in owned:
                ttnn.deallocate(tensor)
            for padding in paddings:
                if padding is not None:
                    padding.deallocate()
            raise
        return residuals, ropes, scalars, selectors, paddings, owned

    def planner_row_groups(self) -> dict[int, float] | None:
        """The planner's row-group prices for this prefill (:func:`planner_row_groups`; None for the cover warm)."""

        if self.cover_forms:
            return None
        return planner_row_groups(self.row_group_sizes, self.row_groups_ready, self.slab_traces)

    def _units(self, group, traces) -> list[tuple[int, ...]]:
        """The group's units (row_group_units) when the row-group schedule runs, else one unit per pass.  Q4c: the
        slab bodies (``traces``) no longer turn the row groups off; they replay only for a unit of one pass."""

        del traces
        if not self.row_group_sizes or not self.row_groups_ready or self.cover_forms:
            return [(index,) for index in range(len(group))]
        return row_group_units(group, self.row_group_sizes)

    def _warm_pass(self, group) -> int | None:
        """The cover warm's full-size slab pass whose form and rows warm the row groups (None: no such pass)."""

        if not self.cover_forms or not self.row_group_sizes:
            return None
        for index, item in enumerate(group):
            if item.kind == "slab" and item.rows == MAX_SLAB_ROWS and not item.padded:
                return index
        return None

    def _row_group_pass(self, model, layer_index, item, form, index, prepared, rope, scalar, padding, qsa):
        """One pass of a row group for ``layer_index``: its PLE loader (layer 1) and QSA chunk factory bind its own
        inputs, run when the layer reaches the pass."""

        ple_load = None
        if layer_index == PLE_LAYER:

            def ple_load(form=form, inputs=prepared[index]):
                ttnn.copy_host_to_device_tensor(self._ple_embedding_rows(inputs), form.ple_rows.embedding_rows)
                return form.ple_rows

        qsa_chunk = None
        if qsa:

            def qsa_chunk(item=item, scalar=scalar, form=form):
                return qsa_module.derive_qsa_chunk_inputs(
                    scalar,
                    model.qsa_position_constants,
                    form.qsa_chunk_constants,
                    score_blocks=_score_blocks(model, item, getattr(self, "score_blocks_override", None)),
                    kv_valid_rows=int(item.position) + item.rows,
                )

        return ple_load, qsa_chunk

    def _run_group(self, group, prepared):
        model, mesh, state, streamer = self.model, self.mesh, self.state, self.streamer
        inputs_started = time.perf_counter_ns()
        residuals, ropes, scalars, selectors, paddings, owned = self._group_inputs(group, prepared)
        keys = [(layer.namespace.value, layer.layer_index) for layer in model.layers]
        mtp_layer = None if self.mtp is None else self.mtp.alignment.layer
        if mtp_layer is not None:
            keys.append((mtp_layer.namespace.value, mtp_layer.layer_index))  # the 49th layer: ("mtp", 0)
        traces = self.slab_traces
        if traces is not None and not (traces.bodies or traces.padded_bodies):
            traces = None
        # T1: the units (a pass, or a row group of consecutive full slabs); a row group holds its rows in one tensor
        units = self._units(group, traces)
        held: list[Any] = [None] * len(units)  # a row group's [1,4,R,H/TP] rows (residuals[i] of its passes: None)
        starts: dict[int, int] = {}  # a row-group pass's first row in its group
        try:
            for unit_index, unit in enumerate(units):
                if len(unit) == 1:
                    continue
                held[unit_index] = row_group_rows([residuals[index] for index in unit])
                offset = 0
                for index in unit:
                    ttnn.deallocate(residuals[index])
                    residuals[index] = None
                    starts[index] = offset
                    offset += group[index].rows
                self._row_group_rows.append(offset)
        except BaseException:
            for tensor in [*held, *residuals]:
                if tensor is not None:
                    ttnn.deallocate(tensor)
            for tensor in owned:
                ttnn.deallocate(tensor)
            raise
        warm_index = self._warm_pass(group)
        inputs_ms = (time.perf_counter_ns() - inputs_started) / 1e6
        # the traced bodies bind the k-th offloaded layer to slot set k % 2 (slab_traces): pin the first set when a
        # pass that runs alone has bodies (Q4c: a group of row groups only keeps the streamer's own choice)
        pin = traces is not None and any(len(unit) == 1 and traces.covers(group[unit[0]]) for unit in units)
        streamer.begin(keys, **({"first_set": 0} if pin else {}))
        resident = streamer.resident_keys()
        timings: list[Qwen38StreamedLayerTiming] = []
        loop_started = time.perf_counter_ns()
        try:
            for layer_index, layer in enumerate(model.layers):
                key = keys[layer_index]
                is_resident = key in resident
                uploads_before = len(streamer.uploads)
                upload_ms = 0.0
                device_ms = None
                if self.profile:
                    ttnn.synchronize_device(mesh)
                    if not is_resident:
                        streamer.stage(layer.layer_index, namespace=key[0])
                        ttnn.synchronize_device(mesh)
                layer_started = time.perf_counter_ns()
                qsa = layer.layer_type is Qwen38TTNNLayerType.QSA
                for unit_index, unit in enumerate(units):
                    if len(unit) > 1:
                        passes = []
                        for index in unit:
                            item = group[index]
                            form = item.chunk_state
                            ple_load, qsa_chunk = self._row_group_pass(
                                model, layer_index, item, form, index, prepared, ropes[index], scalars[index],
                                paddings[index], qsa,
                            )
                            passes.append(
                                Qwen38TTNNRowGroupPass(
                                    form.layers[layer_index],
                                    starts[index],
                                    prepared_ple_rows=ple_load,
                                    rope_rows=ropes[index],
                                    qsa_chunk=qsa_chunk,
                                    qsa_chunk_constants=form.qsa_chunk_constants,
                                    padding=paddings[index],
                                )
                            )
                            self._body_counts[1] += 1
                        rows, held[unit_index] = held[unit_index], None
                        held[unit_index] = layer.forward_row_group(rows, state.layers[layer_index], tuple(passes))
                        self._row_group_bodies += 1
                        continue
                    index = unit[0]
                    item = group[index]
                    form = item.chunk_state
                    ple_rows = None
                    if layer_index == PLE_LAYER:
                        ttnn.copy_host_to_device_tensor(
                            self._ple_embedding_rows(prepared[index]), form.ple_rows.embedding_rows
                        )
                        ple_rows = form.ple_rows
                    body = None if traces is None else traces.body(layer_index, item)
                    if body is not None and getattr(body, "start", False) and (
                        getattr(self, "score_blocks_override", None) is not None
                        or ropes[index] is not traces.rope_for_view(item)
                    ):
                        body = None  # a start body needs the pass's RoPE rows in the persistent inputs
                    if body is not None and body.slot_set is not None:
                        if streamer.slot_set_of(layer.layer_index, namespace=key[0]) != body.slot_set:
                            body = None  # not the captured slot set: eager
                        else:
                            streamer.stage(layer.layer_index, namespace=key[0])  # no upload inside the replay
                    if body is not None:
                        # the held rows through the trace, in place (the same tensor comes back)
                        residuals[index] = traces.replay(body, residuals[index])
                        self._body_counts[0] += 1
                        continue
                    if item.kind == "slab":
                        self._body_counts[1] += 1
                    qsa_chunk = (
                        qsa_module.derive_qsa_chunk_inputs(
                            scalars[index],
                            model.qsa_position_constants,
                            form.qsa_chunk_constants,
                            score_blocks=_score_blocks(model, item, getattr(self, "score_blocks_override", None)),
                            kv_valid_rows=int(item.position) + item.rows,
                        )
                        if qsa
                        else None
                    )
                    residuals[index] = layer.forward_chunk_generic(
                        residuals[index],
                        state.layers[layer_index],
                        form.layers[layer_index],
                        prepared_ple_rows=ple_rows,
                        rope_rows=ropes[index],
                        qsa_chunk=qsa_chunk,
                        qsa_chunk_constants=form.qsa_chunk_constants,
                        selectors=selectors[index],
                        padding=paddings[index],
                    )
                    if qsa_chunk is not None:
                        qsa_chunk.deallocate()
                if warm_index is not None:
                    self._warm_row_groups(
                        layer, layer_index, group[warm_index], residuals[warm_index], ropes[warm_index]
                    )
                streamer.layer_done(layer.layer_index, namespace=key[0])
                if not self.profile:
                    # The next offloaded layer uploads now if its slot set is free: cq0 runs this layer meanwhile.
                    streamer.prefetch(layer.layer_index, namespace=key[0])
                elapsed = (time.perf_counter_ns() - layer_started) / 1e6
                for upload in streamer.uploads[uploads_before:]:
                    upload_ms += upload.host_ms
                if self.profile:
                    ttnn.synchronize_device(mesh)
                    device_ms = (time.perf_counter_ns() - layer_started) / 1e6
                timings.append(
                    Qwen38StreamedLayerTiming(layer.layer_index, is_resident, elapsed - upload_ms, upload_ms, device_ms)
                )
            if warm_index is not None:
                self.row_groups_warmed = tuple(self.row_group_sizes)
            if mtp_layer is not None:
                key = keys[-1]
                uploads_before = len(streamer.uploads)
                layer_started = time.perf_counter_ns()
                for unit_index, unit in enumerate(units):
                    for index in unit:
                        item = group[index]
                        if held[unit_index] is None:
                            self._mtp_rows(
                                item, residuals[index], ropes[index], scalars[index], selectors[index], paddings[index]
                            )
                            continue
                        rows = row_group_pass_rows(held[unit_index], starts[index], item.rows)
                        try:
                            self._mtp_rows(item, rows, ropes[index], scalars[index], selectors[index], paddings[index])
                        finally:
                            ttnn.deallocate(rows)
                streamer.layer_done(mtp_layer.layer_index, namespace=key[0])
                elapsed = (time.perf_counter_ns() - layer_started) / 1e6
                upload_ms = sum(upload.host_ms for upload in streamer.uploads[uploads_before:])
                if self.profile:
                    ttnn.synchronize_device(mesh)
                timings.append(
                    Qwen38StreamedLayerTiming(BACKBONE_LAYERS, key in resident, elapsed - upload_ms, upload_ms, None)
                )
        finally:
            loop_ms = (time.perf_counter_ns() - loop_started) / 1e6
            for residual in [*residuals, *held]:
                if residual is not None:
                    ttnn.deallocate(residual)
            done = set()
            for item_selectors in selectors:
                if item_selectors is not None and id(item_selectors) not in done:
                    done.add(id(item_selectors))
                    item_selectors.deallocate()
            for tensor in owned:
                ttnn.deallocate(tensor)
            for padding in paddings:
                if padding is not None:
                    padding.deallocate()
        return timings, list(streamer.end()), inputs_ms, loop_ms

    def _warm_row_groups(self, layer, layer_index: int, item, residual, rope=None) -> None:
        """The cover warm's row-group compile for one layer (``Qwen38TTNNDecoderLayer.warm_row_group``): per row-group
        size, the full-size slab pass's residual rows (borrowed) repeated to the size, on its form's layer state (and,
        T9, its RoPE rows and QSA chunk constants: the QSA row-group body's per-pass tails)."""

        form = item.chunk_state
        for size in self.row_group_sizes:
            count = size // MAX_SLAB_ROWS
            rows = row_group_rows([residual] * count)
            passes = tuple(
                Qwen38TTNNRowGroupPass(
                    form.layers[layer_index],
                    slab * MAX_SLAB_ROWS,
                    rope_rows=rope,
                    qsa_chunk_constants=form.qsa_chunk_constants,
                )
                for slab in range(count)
            )
            layer.warm_row_group(rows, passes)

    def _mtp_rows(self, item, residual, rope, scalar, selectors, padding=None) -> None:
        """The MTP layer's rows of one pass on its layer-47 residual rows (not consumed): the tokens one position
        ahead, the extension of the pass's form (a slab: the 128-row twin's whole-slab form when it holds a state of
        the slab's rows, one pass of the layer on the slab state's buffers; else its slab form, 128-row slices).

        D2: the whole-slab and 128-row chunk calls take the pass's ``kv_valid_rows`` (P + rows) as the backbone's QSA
        layers do, so the MTP layer's sparse_sdpa runs the program the backbone ran on the same pass (same rows, same
        L1 staging window): covered at any depth. The 128-row slices of a slab without a whole-slab state keep the
        unhinted form (the backbone's pass there is the slab, not 128 rows); 32-row chunks never stage."""

        model = self.model
        ahead = self._mtp_ahead[item.start : item.start + item.real_rows]
        # the padded tail and a padded long pass pad their MTP tokens too
        ahead = ahead + [self.pad_token_id] * (item.rows - len(ahead))
        mtp_features = self._mtp_pass_features(item)
        feature_kwargs = {} if mtp_features is None else {"features": mtp_features}
        whole = getattr(self.long_mtp, "has_slab_layer_state", None)
        if item.kind == "slab" and callable(whole) and whole(item.rows):
            self.long_mtp.write_whole_slab_tokens(model, item.chunk_state, ahead, **feature_kwargs)
            self.long_mtp.forward_slab(
                model,
                residual,
                slab_state=item.chunk_state,
                rope_rows=rope,
                position_scalar=scalar,
                padding=padding,
                score_blocks=_score_blocks(model, item, getattr(self, "score_blocks_override", None)),
                kv_valid_rows=int(item.position) + item.rows,
            )
            return
        if item.kind == "slab":
            # a padded slab runs the 128-row slices that hold real rows only (the MTP layer is a QSA layer)
            slices = -(-item.real_rows // LONG_CHUNK_ROWS)
            self.long_mtp.write_slab_tokens(model, ahead[: slices * LONG_CHUNK_ROWS], **feature_kwargs)
            self.long_mtp.forward_slab_rows(
                model,
                residual,
                rope_rows=rope,
                position_scalar=scalar,
                **({"real_rows": item.real_rows} if item.padded else {}),
            )
            return
        extension = self.mtp if item.kind == "short" else self.long_mtp
        extension.write_tokens(model, ahead, **feature_kwargs)
        constants = item.chunk_state.qsa_chunk_constants
        qsa_chunk = qsa_module.derive_qsa_chunk_inputs(
            scalar, model.qsa_position_constants, constants, kv_valid_rows=int(item.position) + item.rows
        )
        extension.forward_chunk_rows(
            model, residual, rope_rows=rope, qsa_chunk=qsa_chunk, qsa_chunk_constants=constants, selectors=selectors
        )
        qsa_chunk.deallocate()


# Below these prompt rows (after the alignment steps) the streamed prefill hands the prompt to the eager pass-major
# chunk driver with the offloaded layers' routed experts on the CPU: streaming every offloaded layer costs a fixed
# ~0.3 s at TP2 (15 layers x 21.6 ms) and ~1.5 s at TP1 (36 x 42 ms) of host-blocking writes per prompt, more than
# the CPU's routed experts cost on a short prompt.  Measured (eager, slab forms 2048 + 512): 300 rows CPU 2.4 / 2.8 s
# vs streamed 3.0 / 4.4 s (TP2 / TP1); 600 rows CPU 3.9 / 5.8 s vs streamed 1.8 / 3.5 s.
# ``STREAM_MIN_ROWS`` is the cutoff with the chunk pipeline off (QWEN38_CHUNK_PIPELINE=0): the chunk driver loses to
# streaming from ~1000 rows there (U20: chunk 2.21 s vs streamed 1.91 s at 1000, TP2).
# Q4c (TP2, both models, after the traced padded slab bodies; lab note "2026-12-06 - q4a3b q4c short prompt prefill"):
# the bench's cutoff sweep (MTP 4 chain, TTFT s, chunk / streamed, load 1-5) crosses at ~430-440 rows on both the
# first model (pipeline on: 384 0.91 / 0.94, 416 0.88 / 0.92, 448 0.98 / 0.93, 512 1.12 / 0.89) and the second
# (pipeline off: 384 0.41 / 0.39-0.44, 416 0.38 / 0.39, 448 0.43 / 0.43, 480 0.47 / 0.42, 512 0.52 / 0.39);
# 448 is the shortest length from which streaming won in every sweep; the served second model (pipeline off, every
# prompt streamed vs chunk, TTFT s) agrees: 384 0.44 / 0.47, 448 0.46 / 0.46, 512 0.55 / 0.46, 640 0.65 / 0.53.
STREAM_MIN_ROWS = {1: 512, 2: 448, 4: 0}
# U21: the cutoff with the chunk pipeline on (the default).  U20 at TP2: chunk vs streamed TTFT 1.07 / 1.83 s at 700,
# 1.51 / 1.78 s at 1000, 2.10 / 2.24 s at 1500, 2.82 / 2.17 s at 2048 (the crossover ~1600); 1024 is the user's choice
# (2026-11-21) with margin for load.  The crossover follows the host CPU's routed-expert speed (the chunk driver's
# critical path): a slower host wants a lower cutoff -- QWEN38_STREAM_MIN_ROWS overrides it without code edits
# (docs/PREFILL.md#Choosing the streamed cutoff, the bench's ``cutoff`` phase).
# Q4c: 672 at TP2, from the served first model (vLLM, MTP 4, expert cache on by default: 36 offloaded layers to
# stream, twice the bench's 18), every prompt streamed vs every prompt on the chunk driver, TTFT s, load 1-2:
# 512 1.18 / 1.33, 640 1.37 / 1.43, 768 1.56 / 1.42, 1024 1.98 / 1.43 (crossover ~680). The bench above (cache
# off) crosses at ~440; serving is what the default is for.
STREAM_MIN_ROWS_PIPELINED = {1: 1024, 2: 672, 4: 0}
STREAM_MIN_ROWS_ENV = "QWEN38_STREAM_MIN_ROWS"


@dataclass(frozen=True)
class Qwen38StreamCutoff:
    """The effective streamed-prefill cutoff: a prompt of ``rows`` or more rows past the alignment steps streams
    (0: every prompt streams), and where the value came from (``argument``, ``env QWEN38_STREAM_MIN_ROWS``,
    ``default (chunk pipeline on)`` or ``default (chunk pipeline off)``)."""

    rows: int
    source: str

    def describe(self) -> str:
        return f"streamed prefill cutoff {self.rows} rows ({self.source})"


def parse_stream_min_rows(value: Any, *, name: str = STREAM_MIN_ROWS_ENV) -> int:
    """A cutoff value: an integer of 0 or more (0 streams every prompt); a string is stripped and parsed in base 10.
    Anything else (negative, fractional, empty, a bool) raises ``ValueError`` naming ``name``."""

    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
    if isinstance(value, int):
        rows = value
    elif isinstance(value, str):
        text = value.strip().replace("_", "")
        if not text or not (text.isdigit() or (text[0] in "+-" and text[1:].isdigit())):
            raise ValueError(f"{name} must be an integer >= 0 (0: always stream), got {value!r}")
        rows = int(text)
    else:
        raise ValueError(f"{name} must be an integer >= 0, got {value!r}")
    if rows < 0:
        raise ValueError(f"{name} must be an integer >= 0 (0: always stream), got {value!r}")
    return rows


def stream_min_rows_from_env() -> int | None:
    """``QWEN38_STREAM_MIN_ROWS`` parsed (None when unset or empty)."""

    value = os.environ.get(STREAM_MIN_ROWS_ENV)
    if value is None or not value.strip():
        return None
    return parse_stream_min_rows(value)


def resolve_stream_min_rows(
    min_rows: Any = None, *, tp: int | None = None, pipelined: bool | None = None
) -> Qwen38StreamCutoff:
    """The one place the streamed cutoff is decided (the runner, the chat server, the chain build): ``min_rows`` when
    given (a caller's explicit value: CLI flag, chain config, a bench's forced runner), else ``QWEN38_STREAM_MIN_ROWS``,
    else the default for ``tp`` (default this process's TP) -- ``STREAM_MIN_ROWS_PIPELINED`` when the chunk driver
    pipelines (``pipelined``; None: ``QWEN38_CHUNK_PIPELINE``), else ``STREAM_MIN_ROWS``."""

    if min_rows is not None:
        return Qwen38StreamCutoff(parse_stream_min_rows(min_rows, name="min_rows"), "argument")
    from_env = stream_min_rows_from_env()
    if from_env is not None:
        return Qwen38StreamCutoff(from_env, f"env {STREAM_MIN_ROWS_ENV}")
    if pipelined is None:
        from models.demos.blackhole.qwen38_flash_next.ttnn.chunk_pipeline import chunk_pipeline_from_env

        pipelined = chunk_pipeline_from_env()
    tp = TP_SIZE if tp is None else tp
    table = STREAM_MIN_ROWS_PIPELINED if pipelined else STREAM_MIN_ROWS
    return Qwen38StreamCutoff(table.get(tp, 0), f"default (chunk pipeline {'on' if pipelined else 'off'})")


def recommend_stream_min_rows(chunk_seconds: dict[int, float], streamed_seconds: dict[int, float], *, step: int = 128):
    """The cutoff a host's measurements suggest (the bench's ``cutoff`` phase): per prompt length the chunk driver's
    and the streamed path's TTFT (seconds, e.g. the min over reps).  The crossover is interpolated linearly between the
    last length where the chunk driver wins and the next one where streaming wins, then rounded down to ``step`` rows
    (the cutoff streams at that length: rounding down favours streaming, whose cost is flat in the host CPU).  Returns
    ``(rows, note)``: when streaming wins at every measured length, rows is the shortest length rounded down (measure
    shorter prompts to place it); when the chunk driver wins at every length, rows is the longest length rounded up
    (measure longer prompts); a ragged result (the winner flips more than once: noise or load) uses the first length
    from which streaming always wins."""

    lengths = sorted(set(chunk_seconds) & set(streamed_seconds))
    if not lengths:
        raise ValueError("no prompt length was measured on both paths")
    margin = {length: chunk_seconds[length] - streamed_seconds[length] for length in lengths}  # > 0: streaming wins
    first_stream = next(
        (index for index in range(len(lengths)) if all(margin[length] > 0 for length in lengths[index:])), None
    )
    if first_stream is None:
        rows = -(-lengths[-1] // step) * step
        return rows, f"the chunk driver wins at every measured length (up to {lengths[-1]}): measure longer prompts"
    if first_stream == 0:
        rows = lengths[0] // step * step
        return rows, f"streaming wins at every measured length (from {lengths[0]}): measure shorter prompts"
    low, high = lengths[first_stream - 1], lengths[first_stream]
    lose, win = margin[low], margin[high]  # lose <= 0 < win
    crossover = low + (high - low) * (-lose) / (win - lose)
    rows = int(crossover) // step * step
    flips = sum(1 for a, b in zip(lengths, lengths[1:]) if (margin[a] > 0) != (margin[b] > 0))
    note = f"chunk driver wins at {low}, streaming at {high}: crossover ~{crossover:.0f} rows"
    if flips > 1:
        note += " (the winner flips more than once: noisy, re-measure on a quiet host)"
    return rows, note


def _plan_window(tokens, position, window, **plan) -> list[Qwen38StreamedPass]:
    origin, count = (int(value) for value in window)
    aligned = alignment_steps(origin, count)  # the forced steps before the plan's first pass
    origin, count = origin + aligned, count - aligned
    tokens = [int(token) for token in tokens]
    end = position + len(tokens)
    if not origin <= position <= end <= origin + count:
        raise ValueError(f"window [{position}, {end}) is outside the planned prefill [{origin}, {origin + count})")
    whole = plan_passes([0] * count, origin, **plan)
    inside = [item for item in whole if position <= item.position < end]
    covered = sum(item.real_rows for item in inside)
    if not inside or inside[0].position != position or covered != len(tokens):
        raise ValueError(
            f"window [{position}, {end}) does not fall on pass boundaries of the {count}-row plan from {origin}"
        )
    passes = []
    for item in inside:
        offset = item.position - position
        real = tuple(tokens[offset : offset + item.real_rows])
        padded = real + (plan["pad_token_id"],) * (len(item.tokens) - item.real_rows)
        passes.append(replace(item, tokens=padded, start=offset))
    return passes


def streamed_prefill_runner(
    streamer,
    *,
    group_rows: int | None = None,
    profile: bool = False,
    min_rows: int | None = None,
    pass_costs: dict[int, float] | None | str = "default",
    pipelined: bool | None = None,
    row_group_sizes: Sequence[int] | None = None,
):
    """The eager hybrid chain's ``prefill_runner`` (``Qwen38TracedChain.chunk_prefill`` calls it at TP1 / TP2):
    ``runner(chain, token_ids, start_position=, ple_context=, forced_step=, following_token=, should_stop=,
    between_chunks=, event_rows=, positions=, features=) -> Qwen38PrefillResult``.

    It runs :class:`Qwen38StreamedPrefill` on the chain's model, generic state and chunk states (``chain.chunk_state``,
    ``chain.long_chunk_state`` and ``chain.slab_states`` / ``chain.slab_state`` when present) with ``streamer`` (a
    ``bf4.Qwen38BF4PrefillStreamer`` built once at chain open, ``resident=`` the chain's expert owner).  A prompt of
    fewer than ``min_rows`` rows past the alignment steps runs the eager pass-major chunk driver instead (the chain's
    own experts: the offloaded layers' routed experts on the CPU), as does every prompt with feature rows (image pads:
    the streamed body refuses ``features``; VS4); ``min_rows`` None takes
    :func:`resolve_stream_min_rows` (``QWEN38_STREAM_MIN_ROWS``, else ``STREAM_MIN_ROWS_PIPELINED[TP]`` when the chunk
    driver pipelines -- ``pipelined``, None: ``QWEN38_CHUNK_PIPELINE`` -- else ``STREAM_MIN_ROWS[TP]``); the decision
    is on ``runner.cutoff`` (rows and source).  The last
    streamed run's statistics are on ``runner.last_stats`` and on the result (``result.streamed``).

    ``pass_costs`` is the planner's cost table (default ``PASS_COSTS[TP]``: a remainder may run as one padded long
    pass; None: the chunked driver's plan).  ``runner.cover_forms = True`` makes the next streamed prompts run the
    warm plan over every full and padded form (:func:`plan_cover_passes`; the chain's warm pass at open)."""

    cutoff = resolve_stream_min_rows(min_rows, pipelined=pipelined)
    threshold = cutoff.rows
    costs = PASS_COSTS.get(TP_SIZE) if pass_costs == "default" else pass_costs

    def runner(
        chain,
        token_ids,
        *,
        start_position: int,
        ple_context,
        forced_step,
        following_token: int | None = None,
        should_stop=None,
        between_chunks=None,
        event_rows: int | None = None,
        positions=None,
        features=None,
        window: tuple[int, int] | None = None,
    ) -> Qwen38PrefillResult:
        del event_rows  # the lanes' event cadence: no lanes at TP1 / TP2
        cache = getattr(getattr(streamer, "resident", None), "expert_cache", None)
        if cache is not None:
            cache.note_prompt()  # M5 C2 dynamic cache: reset mode resets before the prompt reads the cache
        rows = runner.planned_rows(token_ids, start_position, window)
        if features is not None and not int(features.shape[0]):
            features = None  # an image prompt's extension without pads: its rotary positions alone stream
        # T15 (runner.stream_images, default on): feature rows (image pads) stream like text, from the same cutoff;
        # QWEN38_STREAMED_IMAGES=0: VS4's route, the chunk driver (which splices them) for every image prompt.
        if rows < threshold or (features is not None and not runner.stream_images):
            runner.last_stats = None
            # the chain's segmented chunk traces when it captured them (TP1 / TP2 traced decode), else eager bodies
            chain_mtp = getattr(chain, "mtp", None)
            return Qwen38ChunkPrefill(
                chain.built_target.model,
                chain.mesh,
                chain.state,
                chain.chunk_state,
                getattr(chain, "chunk_trace_id", None),
                forced_step=forced_step,
                verify_allocations=False,
                long_chunk_state=getattr(chain, "long_chunk_state", None),
                long_chunk_trace_id=getattr(chain, "long_chunk_trace_id", None),
                # U6: the MTP-drafting chain's chunk extensions (the MTP layer's rows of every chunk)
                mtp=None if chain_mtp is None else chain_mtp.chunk_extension,
                long_mtp=None if chain_mtp is None else chain_mtp.long_chunk_extension,
            ).run(
                token_ids,
                start_position=start_position,
                ple_context=ple_context,
                following_token=following_token,
                should_stop=should_stop,
                positions=positions,
                features=features,
                **({} if between_chunks is None else {"between_chunks": between_chunks}),
            )
        prefill = Qwen38StreamedPrefill(
            chain.built_target.model,
            chain.mesh,
            chain.state,
            chain.chunk_state,
            streamer=streamer,
            forced_step=forced_step,
            long_chunk_state=getattr(chain, "long_chunk_state", None),
            # ``chain.slab_states`` (several slab forms, largest first) when the chain holds more than one
            slab_state=getattr(chain, "slab_states", None) or getattr(chain, "slab_state", None),
            group_rows=group_rows,
            profile=profile,
            mtp=None if getattr(chain, "mtp", None) is None else chain.mtp.chunk_extension,
            long_mtp=None if getattr(chain, "mtp", None) is None else chain.mtp.long_chunk_extension,
            pass_costs=runner.pass_costs,  # read per call: the chain's open may turn padding off
            cover_forms=runner.cover_forms,
            # W25: the chain's captured slab bodies (none while the open warms: captured after its warm passes)
            slab_traces=getattr(chain, "slab_traces", None),
            # T1: the row-group schedule once the chain's cover warm compiled it (runner.row_groups_ready)
            row_group_sizes=runner.row_group_sizes,
            row_groups_ready=runner.row_groups_ready,
            images=runner.stream_images,
        )
        prefill.score_blocks_override = getattr(runner, "score_blocks_override", None)  # the open's width warm (W24)
        result = prefill.run(
            token_ids,
            start_position=start_position,
            ple_context=ple_context,
            following_token=following_token,
            should_stop=should_stop,
            between_chunks=between_chunks,
            positions=positions,
            features=features,
            window=window,
        )
        runner.last_stats = prefill.last_stats
        if prefill.row_groups_warmed and prefill.row_groups_warmed == runner.row_group_sizes:
            runner.row_groups_ready = True  # the cover warm compiled every row-group size
        return result

    def planned_rows(token_ids, start_position: int, window: tuple[int, int] | None = None) -> int:
        """The rows past the alignment steps that pick the path: the prompt's own, or with ``window = (origin,
        count)`` (a piece of a split prefill) the whole prefill's, so every piece takes the path the unsplit prompt
        takes (the chunk driver routes the offloaded experts on the CPU: its tokens are not the streamed path's)."""

        if window is None:
            return len(token_ids) - alignment_steps(start_position, len(token_ids))
        origin, count = (int(value) for value in window)
        return count - alignment_steps(origin, count)

    def pass_boundaries(chain, origin: int, count: int) -> frozenset[int] | None:
        """The positions a ``count``-token prefill from ``origin`` on ``chain`` can be split at without changing its
        passes (``window=(origin, count)`` runs each piece): the alignment steps' and every streamed pass's starts and
        the end.  None when that prefill takes the chunk driver."""

        if planned_rows((), origin, (origin, count)) < threshold:
            return None
        aligned = alignment_steps(origin, count)
        passes = plan_passes(
            [0] * (count - aligned),
            origin + aligned,
            chunk_state=chain.chunk_state,
            long_chunk_state=getattr(chain, "long_chunk_state", None),
            slab_state=getattr(chain, "slab_states", None) or getattr(chain, "slab_state", None),
            pass_costs=runner.pass_costs,
            context_end=chain.built_target.model.allocated_context,
            # the plan the run makes: the row-group prices when the chain's row groups run (Qwen38StreamedPrefill)
            row_groups=planner_row_groups(
                runner.row_group_sizes, runner.row_groups_ready, getattr(chain, "slab_traces", None)
            ),
        )
        return frozenset([*range(origin, origin + aligned + 1), *(item.position for item in passes), origin + count])

    runner.planned_rows = planned_rows
    runner.pass_boundaries = pass_boundaries
    runner.last_stats = None
    runner.streamer = streamer
    runner.min_rows = threshold
    runner.cutoff = cutoff
    runner.pass_costs = costs
    runner.cover_forms = False
    runner.stream_images = streamed_images_from_env()  # T15: QWEN38_STREAMED_IMAGES (default on)
    runner.score_blocks_override = None
    # T1: the row-group sizes (QWEN38_ROW_GROUPS; empty: the per-pass schedule) and whether the chain's cover warm
    # compiled them (set by the first cover warm prefill; a chain that never ran one keeps the per-pass schedule)
    runner.row_group_sizes = row_group_sizes_from_env() if row_group_sizes is None else tuple(row_group_sizes)
    runner.row_groups_ready = False
    return runner


def attach_streamed_prefill(
    chain, *, group_rows: int | None = None, upload_cq: int = 1, min_rows: int | None = None
):
    """Give an eager hybrid chain (TP1 / TP2, ``Qwen38TracedChain`` with ``prefill_runner``) the streamed prefill: the
    prefill streamer over the chain's expert owner (``chain.construction.builder.expert_streamer``, placed: its
    ``resident_layers`` stay resident) and ``chain.prefill_runner``.  Call it once after the residency is placed (the
    two slot sets are allocated here, in the DRAM the residency budget left for them); the mesh must have two command
    queues (``open_partition_b_mesh(..., command_queues=2)``) unless ``upload_cq=0`` (uploads then serialize with the
    compute).  ``min_rows``: the streamed cutoff (None: :func:`resolve_stream_min_rows` -- QWEN38_STREAM_MIN_ROWS, else
    the default for the chain's chunk pipeline); the effective value and its source are logged and kept on
    ``chain.prefill_runner.cutoff``.  Returns the streamer; :func:`detach_streamed_prefill` releases it before the
    chain closes."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import Qwen38BF4PrefillStreamer

    builder = chain.construction.builder
    owner = builder.expert_streamer
    if getattr(owner, "all_resident", False):
        # every layer resident (ttnn/resident_experts.py): the layer-major prefill with no slot sets and no uploads
        from models.demos.blackhole.qwen38_flash_next.ttnn.resident_experts import Qwen38ResidentPrefillStreamer

        streamer = Qwen38ResidentPrefillStreamer(owner)
    else:
        # PU1b: cq1 uploads non-blocking unless QWEN38_STREAM_UPLOAD_ASYNC=0 (ttnn/stream_upload.py)
        from models.demos.blackhole.qwen38_flash_next.ttnn.stream_upload import async_upload_streamer

        streamer = async_upload_streamer(Qwen38BF4PrefillStreamer)(
            owner.cache, builder.mesh_device, builder.mesh_contract, resident=owner, upload_cq=upload_cq
        )
    # the chain's chunk traces pipeline when the chain open planned a split (chain.chunk_pipeline, U20)
    pipelined = None
    if hasattr(chain, "chunk_pipeline"):
        pipelined = chain.chunk_pipeline is not None
    chain.prefill_runner = streamed_prefill_runner(
        streamer, group_rows=group_rows, min_rows=min_rows, pipelined=pipelined
    )
    logger.info(f"qwen38: {chain.prefill_runner.cutoff.describe()}")
    return streamer


def detach_streamed_prefill(chain) -> None:
    """Release the streamed prefill's slot sets (after a synchronize) and drop the chain's runner."""

    runner = getattr(chain, "prefill_runner", None)
    streamer = getattr(runner, "streamer", None)
    if streamer is None:
        return
    ttnn.synchronize_device(chain.mesh)
    streamer.close()
    chain.prefill_runner = None


__all__ = [
    "COVER_TAIL_ROWS",
    "GROUP_DRAM_RESERVE_BYTES",
    "PASS_COSTS",
    "ROW_GROUP_SLAB_COSTS",
    "PASS_COST_TIE_SECONDS",
    "ROW_GROUP_ENV",
    "ROW_GROUP_SIZES_DEFAULT",
    "parse_row_group_sizes",
    "row_group_sizes_from_env",
    "row_group_units",
    "row_group_split",
    "row_group_slab_cost",
    "slab_run_cost",
    "planner_row_groups",
    "Qwen38PassLayout",
    "STREAM_MIN_ROWS",
    "STREAM_MIN_ROWS_ENV",
    "STREAM_MIN_ROWS_PIPELINED",
    "Qwen38StreamCutoff",
    "parse_stream_min_rows",
    "recommend_stream_min_rows",
    "resolve_stream_min_rows",
    "stream_min_rows_from_env",
    "RESIDUAL_BYTES_PER_ROW",
    "Qwen38StreamedLayerTiming",
    "Qwen38StreamedPass",
    "Qwen38StreamedPrefill",
    "Qwen38StreamedPrefillStats",
    "attach_streamed_prefill",
    "cheapest_layout",
    "cover_warm_rows",
    "detach_streamed_prefill",
    "group_passes",
    "pass_cost",
    "plan_cover_passes",
    "plan_passes",
    "streamed_prefill_runner",
    "slab_width_warm_targets",
    "warm_slab_score_widths",
]
