# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``mtp_spec_accept`` (D26): the sampled MTP pass decided on the device with speculative sampling over D21's drafts.

One program per lane on one core (a batch runs its lanes' programs on cores ``(u, 0)`` of one program). It reads the
split head's readback row (the device's greedy verdict, the rows' argmaxes and the verify candidate rows: p), the lane's
draft lanes, the q candidate rows D21's draft sampler drew the incoming drafts from (the wide row the last draft landed:
source A the lane's own, source B the batch's), the draft sampler's policy row and weight table, and a host-written
control row; it writes the split verify's decision buffers exactly as ``write_verify_decision`` would, the statistics
row, and (sampled modes) the draft sampler's uniforms row and its ``q_index``. Modes (control lane 0):

* ``0`` greedy copy: the head's ``(a, t')`` and its argmax lanes (bitwise :func:`mtp_v2.decide_greedy`'s writes);
* ``1`` point mass under the device law (``fused/mtp_accept``'s rule; drafts not drawn by the sampler);
* ``2`` / ``3`` speculative with q from source A / B: each draft re-derived from its q row and its uniform (a miss: the
  whole pass takes mode 1), then accept ``d`` iff ``n * S_p * c < w * 2**48`` (``u = n 2**-24 < p/q`` exactly, ``p = w /
  S_p`` the device law, ``q = c / 2**24`` the exact draw count), the first rejection drawing from the exact integer
  residual ``max(0, w_x 2**24 - c_x S_p)`` at ``floor(n_v R / 2**24)``; full acceptance draws the bonus row (theta rule).

The host mirror is :func:`spec_accept_reference` (``mtp_accept.row_kept_set`` for the kept sets, D21's
``_theta_below`` for the counts: the same fp32 products).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

import ttnn

from .. import program as fp
from ..mtp_accept import (
    ADMITTED_LANES,
    MAX_TOP_K,
    SHARD_LANES,
    TABLE_SIZE,
    UNIFORM_BITS,
    RowKeptSet,
    lanes_of_row,
    row_kept_set,
    theta_draw,
)
from ..registry import BITWISE, FusedKernel, register

NAME = "mtp_spec_accept"
KERNEL = fp.kernel_source(NAME, "accept.cpp")
CB_STAGE = 0
MIN_DRAFTS, MAX_DRAFTS = 1, 5
TOKEN_LANES = 32
CONTROL_SHAPE = (1, 1, 1, TOKEN_LANES)
CTL_MODE, CTL_ACCEPT, CTL_PREVIOUS, CTL_NEXT, NEXT_LANES = 0, 1, 8, 16, 16
MODE_GREEDY, MODE_POINT_MASS, MODE_SPEC_A, MODE_SPEC_B = 0, 1, 2, 3
STATS_LANES = 16
STATS_SHAPE = (1, 1, 1, STATS_LANES)
(
    STAT_MODE,
    STAT_REQUESTED,
    STAT_ACCEPTED,
    STAT_TOKEN,
    STAT_RESAMPLED,
    STAT_MISS,
    STAT_GUARD,
    STAT_KEPT,
    STAT_RATIO,
) = range(9)
STAT_DRAWS = 13
HEAD_FIXED = 2 + 32
UNIFORM_SCALE = 1 << UNIFORM_BITS
GRAIN = 64
TILE_BYTES = 4096


def _round(n: int) -> int:
    return -(-n // GRAIN) * GRAIN


def head_words(rows: int, lanes: int) -> int:
    return HEAD_FIXED + rows * 2 * lanes


def stage_bytes(rows: int, lanes: int) -> int:
    """The kernel's L1 stage (must match accept.cpp's stage_bytes)."""

    row_words = 2 * lanes
    q_words = (rows - 1) * row_words
    span = lambda words: _round(GRAIN + words * 4)  # noqa: E731
    fixed = TILE_BYTES + span(head_words(rows, lanes)) + 2 * span(q_words) + 128 + 64 + 128 + 128 + 64 * 4
    fixed += _round(row_words * 4) + MAX_TOP_K * GRAIN
    work = 3 * lanes + MAX_TOP_K + 2 * 4 * MAX_TOP_K + MAX_TOP_K + 1 + 2 * MAX_TOP_K
    return fixed + work * 4


# --- the control row ----------------------------------------------------------------------------------------------


def _check_uniform(u: float) -> float:
    u = float(u)
    if not 0 <= u < 1 or u * UNIFORM_SCALE != int(u * UNIFORM_SCALE):
        raise ValueError(f"uniform must be a multiple of 2**-{UNIFORM_BITS} in [0, 1), got {u!r}")
    return u


def control_row(
    mode: int,
    *,
    drafts: int,
    accept_uniforms: Sequence[float] = (),
    previous_uniforms: Sequence[float] = (),
    next_uniforms: Sequence[float] = (),
) -> torch.Tensor:
    """The host-written control row fp32 ``[1,1,1,32]`` (lanes as accept.cpp reads them)."""

    if mode not in (MODE_GREEDY, MODE_POINT_MASS, MODE_SPEC_A, MODE_SPEC_B):
        raise ValueError(f"mode must be 0..3, got {mode!r}")
    if not MIN_DRAFTS <= drafts <= MAX_DRAFTS:
        raise ValueError(f"a pass proposes {MIN_DRAFTS}..{MAX_DRAFTS} drafts, got {drafts}")
    row = torch.zeros(CONTROL_SHAPE, dtype=torch.float32)
    row[..., CTL_MODE] = float(mode)
    if mode != MODE_GREEDY:
        if len(accept_uniforms) != drafts + 1:
            raise ValueError(f"{drafts} drafts take {drafts + 1} acceptance uniforms, got {len(accept_uniforms)}")
        if len(next_uniforms) > NEXT_LANES:
            raise ValueError(f"at most {NEXT_LANES} next-draft uniforms, got {len(next_uniforms)}")
        for i, u in enumerate(accept_uniforms):
            row[..., CTL_ACCEPT + i] = _check_uniform(u)
        for i, u in enumerate(next_uniforms):
            row[..., CTL_NEXT + i] = _check_uniform(u)
    if mode in (MODE_SPEC_A, MODE_SPEC_B):
        if len(previous_uniforms) != drafts:
            raise ValueError(f"a speculative pass needs the {drafts} uniforms its drafts were drawn with")
        for i, u in enumerate(previous_uniforms):
            row[..., CTL_PREVIOUS + i] = _check_uniform(u)
    return row


# --- the host mirror ----------------------------------------------------------------------------------------------


def _f32(value) -> np.float32:
    return np.float32(value)


def _n(u: float) -> int:
    return int(float(u) * UNIFORM_SCALE)


def q_intervals(row: RowKeptSet) -> list[tuple[int, int]]:
    """Each kept lane's draw interval ``[start, end)`` of ``n`` under the sampler's theta rule (D21's counts)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.mtp_draft_sampling import _theta_below

    kept = row.kept
    inclusive = np.cumsum(np.asarray(row.weights[:kept], dtype=np.int64))
    below = np.zeros(kept + 1, dtype=np.int64)
    if kept > 1:
        below[1:kept] = _theta_below(inclusive[: kept - 1], row.total)
    below[kept] = UNIFORM_SCALE
    return [(int(below[i]), int(below[i + 1])) for i in range(kept)]


@dataclass(frozen=True)
class SpecAcceptReference:
    mode: int
    accepted: int
    token: int
    alignment: tuple[int, ...]  # 32 lanes
    miss_mask: int
    guard_mask: int
    resampled: bool
    kept: int
    ratios: tuple[float, ...]  # per evaluated row: fp32 min(1, p/q) or p
    draws: int
    sampler_uniforms: tuple[float, ...] | None  # 16 lanes written (sampled modes)
    q_index: tuple[int, ...] | None  # row_words lanes written (sampled modes)
    requested: int

    def statistics_row(self) -> torch.Tensor:
        row = torch.zeros(STATS_LANES, dtype=torch.float32)
        row[STAT_RATIO : STAT_RATIO + 5] = -1.0
        row[STAT_MODE] = self.mode
        row[STAT_REQUESTED] = self.requested
        row[STAT_ACCEPTED] = self.accepted
        row[STAT_TOKEN] = float(self.token)
        row[STAT_RESAMPLED] = 1.0 if self.resampled else 0.0
        row[STAT_MISS] = self.miss_mask
        row[STAT_GUARD] = self.guard_mask
        row[STAT_KEPT] = self.kept
        for j, ratio in enumerate(self.ratios):
            row[STAT_RATIO + j] = ratio
        row[STAT_DRAWS] = self.draws
        return row


def _row_set(row: torch.Tensor, policy, table) -> RowKeptSet:
    lanes = lanes_of_row(int(row.numel()))
    packs = row.reshape(lanes // SHARD_LANES, 2, SHARD_LANES)
    values = packs[:, 0].reshape(lanes).to(torch.float32)
    ids = packs[:, 1].reshape(lanes).to(torch.int64)
    return row_kept_set(values, ids, policy, table)


def _lane(row: RowKeptSet, token: int) -> int | None:
    return next((i for i in range(row.kept) if row.ids[i] == int(token)), None)


def spec_accept_reference(
    head: torch.Tensor,
    drafts: Sequence[int],
    q_rows: torch.Tensor | None,
    policy,
    control: torch.Tensor,
    *,
    table=None,
    sentinel: int,
) -> SpecAcceptReference:
    """The kernel's decision on the host. ``head`` fp32 ``[34 + (k+1) * 2 * lanes]`` (the lane's head readback row),
    ``q_rows`` fp32 ``[k, 2 * lanes]`` (the selected source; modes 2 / 3), ``control`` fp32 ``[32]``."""

    k = len(drafts)
    if not MIN_DRAFTS <= k <= MAX_DRAFTS:
        raise ValueError(f"a pass proposes {MIN_DRAFTS}..{MAX_DRAFTS} drafts, got {k}")
    head = head.reshape(-1).to(torch.float32)
    control = control.reshape(-1).to(torch.float32)
    rows = k + 1
    width = (head.numel() - HEAD_FIXED) // rows
    if HEAD_FIXED + rows * width != head.numel():
        raise ValueError(f"head row of {head.numel()} lanes for {rows} rows")
    lanes_of_row(width)
    requested = int(control[CTL_MODE])
    mode = requested if requested in (0, 1, 2, 3) else MODE_POINT_MASS
    alignment = [int(sentinel)] * TOKEN_LANES
    if mode == MODE_GREEDY:
        accepted, token = int(head[0]), int(head[1])
        for i in range(rows):
            alignment[i] = int(head[2 + i])
        return SpecAcceptReference(
            0, accepted, token, tuple(alignment), 0, 0, False, 0, (), 0, None, None, requested
        )
    if table is None:
        from models.demos.blackhole.qwen38_flash_next.ttnn.device_sampler import weight_table

        table = weight_table(policy.temperature)
    p_rows = head[HEAD_FIXED:].reshape(rows, width)
    uniforms = [float(control[CTL_ACCEPT + i]) for i in range(rows)]
    counts: list[int] = []
    miss_mask = 0
    if mode in (MODE_SPEC_A, MODE_SPEC_B):
        if q_rows is None:
            raise ValueError("a speculative mode needs the q rows")
        q_rows = q_rows.reshape(k, width).to(torch.float32)
        for j, draft in enumerate(drafts):
            q = _row_set(q_rows[j], policy, table)
            lane = _lane(q, draft)
            start = end = 0
            if lane is not None:
                start, end = q_intervals(q)[lane]
            drawn = _n(control[CTL_PREVIOUS + j])
            if lane is None or end <= start or not start <= drawn < end:
                miss_mask |= 1 << j
            counts.append(end - start)
        if miss_mask:
            mode = MODE_POINT_MASS
    guard_mask = 0
    ratios: list[float] = []
    accepted, token, resampled, kept = k, 0, False, 0
    v = uniforms[k]
    for j, draft in enumerate(drafts):
        p = _row_set(p_rows[j], policy, table)
        guard_mask |= int(p.guard_failed) << j
        lane = _lane(p, draft)
        w = p.weights[lane] if lane is not None else 0
        if mode == MODE_POINT_MASS:
            accept = float(_f32(uniforms[j]) * _f32(p.total)) < float(_f32(w))
            ratios.append(float(_f32(w) / _f32(p.total)))
        else:
            accept = _n(uniforms[j]) * p.total * counts[j] < (w << 48)
            ratio = (_f32(w) * _f32(16777216.0)) / (_f32(p.total) * _f32(counts[j]))
            ratios.append(float(min(ratio, _f32(1.0))))
        if accept:
            alignment[j] = int(draft)
            continue
        accepted, resampled = j, True
        if mode == MODE_POINT_MASS:
            token, _theta = theta_draw(p, v, skip=lane)
            kept = p.kept
        else:
            q = _row_set(q_rows[j], policy, table)
            intervals = q_intervals(q)
            residual = []
            for i in range(p.kept):
                m = _lane(q, p.ids[i])
                c = 0 if m is None else intervals[m][1] - intervals[m][0]
                residual.append(max(0, (p.weights[i] << 24) - c * p.total))
            total_r = sum(residual)
            theta = (_n(v) * total_r) >> 24
            running, chosen = 0, p.kept - 1
            for i, r in enumerate(residual):
                running += r
                if running > theta:
                    chosen = i
                    break
            token, kept = p.ids[chosen], p.kept
        break
    if accepted == k:
        p = _row_set(p_rows[k], policy, table)
        guard_mask |= int(p.guard_failed) << k
        token, _theta = theta_draw(p, v)
        kept = p.kept
    alignment[accepted] = int(token)
    sampler_uniforms = tuple(float(control[CTL_NEXT + i]) for i in range(NEXT_LANES))
    q_index = tuple(accepted * width + i for i in range(width))
    draws = accepted + 2 if resampled else k + 1
    return SpecAcceptReference(
        mode, accepted, int(token), tuple(alignment), miss_mask, guard_mask, resampled, kept, tuple(ratios), draws,
        sampler_uniforms, q_index, requested,
    )  # fmt: skip


def law_of_pass(
    p_rows: torch.Tensor, drafts: Sequence[int], q_rows: torch.Tensor, policy, *, table=None
) -> dict[int, float]:
    """The exact law of the first emitted token of a speculative pass over its acceptance uniforms (u_0, v) for fixed
    drafts (the gate's integration; the residual and the ratio as the kernel computes them, enumerated in closed form):
    ``{token: probability}``."""

    if table is None:
        from models.demos.blackhole.qwen38_flash_next.ttnn.device_sampler import weight_table

        table = weight_table(policy.temperature)
    p = _row_set(p_rows[0], policy, table)
    q = _row_set(q_rows[0], policy, table)
    d = int(drafts[0])
    lane = _lane(p, d)
    w = p.weights[lane] if lane is not None else 0
    qd = _lane(q, d)
    intervals = q_intervals(q)
    c = intervals[qd][1] - intervals[qd][0]
    # P(accept) = #{n : n S c < w 2**48} / 2**24
    a = p.total * c
    accepted_n = min(UNIFORM_SCALE, -(-(w << 48) // a))
    p_accept = accepted_n / UNIFORM_SCALE
    residual = []
    for i in range(p.kept):
        m = _lane(q, p.ids[i])
        cx = 0 if m is None else intervals[m][1] - intervals[m][0]
        residual.append(max(0, (p.weights[i] << 24) - cx * p.total))
    total_r = sum(residual)
    law: dict[int, float] = {d: p_accept}
    if total_r:
        bounds = np.cumsum(residual)
        # lane i drawn for theta in [B_{i-1}, B_i): #{n : floor(n R / 2**24) < B} = ceil(B 2**24 / R)
        prev = 0
        for i, b in enumerate(bounds.tolist()):
            upto = min(UNIFORM_SCALE, -(-(int(b) << 24) // total_r))
            law[p.ids[i]] = law.get(p.ids[i], 0.0) + (1 - p_accept) * (upto - prev) / UNIFORM_SCALE
            prev = upto
    return law


# --- the device side ----------------------------------------------------------------------------------------------


def _shape(tensor) -> tuple[int, ...]:
    return tuple(int(v) for v in tensor.shape)


def _expect(tensor, shape, dtype, layout, label: str) -> None:
    if _shape(tensor) != tuple(shape) or tensor.dtype != dtype or tensor.layout != layout:
        raise ValueError(f"{label} must be {dtype} {layout} {tuple(shape)}, got {tensor.dtype} {tensor.layout} {_shape(tensor)}")


def _row_major_f32(tensor, label: str) -> int:
    shape = _shape(tensor)
    if len(shape) != 4 or shape[:3] != (1, 1, 1) or tensor.dtype != ttnn.float32 or tensor.layout != ttnn.ROW_MAJOR_LAYOUT:
        raise ValueError(f"{label} must be fp32 ROW_MAJOR [1,1,1,W], got {tensor.dtype} {tensor.layout} {shape}")
    return shape[3]


@dataclass(frozen=True)
class SpecAcceptLane:
    """One lane's program: the head row and the lane's offset into it (floats), its draft lanes, the q sources A / B and
    their offsets (floats: the lane's first q row), the draft sampler's policy row, weight table, uniforms row and
    q_index, the control row, and the split's decision buffers and statistics row."""

    head: Any
    head_offset: int
    draft_lanes: Any
    q_a: Any
    q_a_offset: int
    q_b: Any
    q_b_offset: int
    policy_row: Any
    weight_table: Any
    control: Any
    accept_tile: Any
    accept_index: Any
    next_token: Any
    alignment_tokens: Any
    statistics: Any
    sampler_uniforms: Any
    q_index: Any


def validate_lane(lane: SpecAcceptLane, *, rows: int, lanes: int) -> None:
    if not MIN_DRAFTS + 1 <= rows <= MAX_DRAFTS + 1 or lanes not in ADMITTED_LANES:
        raise ValueError(f"rows {rows} / lanes {lanes} outside the program's forms")
    words = head_words(rows, lanes)
    if lane.head_offset < 0 or lane.head_offset + words > _row_major_f32(lane.head, "head row"):
        raise ValueError(f"head offset {lane.head_offset} + {words} lanes outside the head row")
    q_words = (rows - 1) * 2 * lanes
    for name, tensor, offset in (("q source A", lane.q_a, lane.q_a_offset), ("q source B", lane.q_b, lane.q_b_offset)):
        if offset < 0 or offset + q_words > _row_major_f32(tensor, name):
            raise ValueError(f"{name} offset {offset} + {q_words} lanes outside its row")
    _expect(lane.draft_lanes, (1, 1, 1, 32), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, "draft lanes")
    _expect(lane.control, CONTROL_SHAPE, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, "control row")
    _expect(lane.accept_tile, (1, 1, 1, 1), ttnn.float32, ttnn.TILE_LAYOUT, "accept tile")
    _expect(lane.accept_index, (1, 1, 1, 1), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "accept index")
    _expect(lane.next_token, (1, 1, 1, 1), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, "next token")
    _expect(lane.alignment_tokens, (1, 1, 1, 32), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, "alignment tokens")
    _expect(lane.statistics, STATS_SHAPE, ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, "statistics")
    _expect(lane.sampler_uniforms, (1, 1, 1, NEXT_LANES), ttnn.float32, ttnn.ROW_MAJOR_LAYOUT, "sampler uniforms")
    _expect(lane.q_index, (1, 1, 1, 2 * lanes), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT, "q_index")
    if _shape(lane.policy_row)[-1] < 3 or _shape(lane.weight_table)[-1] != TABLE_SIZE:
        raise ValueError("the draft sampler's policy row and weight table")


def mtp_spec_accept(lanes_: Sequence[SpecAcceptLane], *, rows: int, lanes: int):
    """One program: lane u's decision on core ``(u, 0)``. Writes every lane's buffers in place; returns lane 0's
    statistics row."""

    lanes_ = list(lanes_)
    if not lanes_:
        raise ValueError("no lane")
    for lane in lanes_:
        validate_lane(lane, rows=rows, lanes=lanes)
    kernels, cbs, io = [], [], []
    seen: set[int] = set()
    pages = -(-stage_bytes(rows, lanes) // TILE_BYTES)
    for index, lane in enumerate(lanes_):
        core = ttnn.CoreCoord(index, 0)
        one = ttnn.CoreRangeSet([ttnn.CoreRange(core, core)])
        accessed = [
            lane.head, lane.draft_lanes, lane.q_a, lane.q_b, lane.policy_row, lane.weight_table, lane.control,
            lane.accept_tile, lane.accept_index, lane.next_token, lane.alignment_tokens, lane.statistics,
            lane.sampler_uniforms, lane.q_index,
        ]  # fmt: skip
        kernels.append(
            fp.reader_kernel(
                KERNEL,
                one,
                [a for tensor in accessed for a in fp.accessor_args(tensor)],
                [(core, [tensor.buffer_address() for tensor in accessed])],
                named={
                    "cb_stage": CB_STAGE,
                    "rows": rows,
                    "lanes": lanes,
                    "table_size": TABLE_SIZE,
                    "head_offset": lane.head_offset,
                    "qa_offset": lane.q_a_offset,
                    "qb_offset": lane.q_b_offset,
                },
            )
        )
        cbs.append(fp.cb_descriptor(CB_STAGE, ttnn.float32, TILE_BYTES, pages, one))
        for tensor in accessed:
            key = int(tensor.buffer_address())
            if key not in seen:
                seen.add(key)
                io.append(tensor)
    # the last io tensor is what generic_op returns: lane 0's statistics
    io = [t for t in io if t.buffer_address() != lanes_[0].statistics.buffer_address()] + [lanes_[0].statistics]
    fp.run_program(io, fp.program_descriptor(kernels, cbs=cbs))
    for lane in lanes_:
        fp.stamp_topology(lane.statistics, lane.head)
    return lanes_[0].statistics


def decide_on_host_composed(*args, **kwargs):
    raise RuntimeError("mtp_spec_accept has no composed device form: with it off the host decides (accept_pass)")


register(
    FusedKernel(
        name=NAME,
        replaces="the sampled split pass's host stop (read_verify_head, accept_pass, write_verify_decision)",
        tolerance=BITWISE,
        fused=mtp_spec_accept,
        composed=decide_on_host_composed,
        gate=None,  # the device test against spec_accept_reference is the component gate
    )
)

__all__ = [
    "CONTROL_SHAPE",
    "MODE_GREEDY",
    "MODE_POINT_MASS",
    "MODE_SPEC_A",
    "MODE_SPEC_B",
    "NAME",
    "STATS_SHAPE",
    "SpecAcceptLane",
    "SpecAcceptReference",
    "control_row",
    "law_of_pass",
    "mtp_spec_accept",
    "q_intervals",
    "spec_accept_reference",
    "stage_bytes",
]
