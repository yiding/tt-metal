# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""D21: MTP drafts sampled on the device from the drafter's distribution q, for speculative-sampling acceptance.

``QWEN38_MTP_SAMPLED_DRAFTS`` (default on since D21b; ``=0`` turns it off) gives every split verify (the host-decided sampled form) a
:class:`Qwen38TTNNDraftSampler`. Its tail and its draft then draw each draft token with the one-program device sampler
(``fused/sampler_tail``) from the draft row's candidate row (``lm_head.sampling_candidates``): the alignment row ``a``
for ``d_1``, each draft row for ``d_2 .. d_k``. The host writes the policy (the request's temperature / top-k / top-p)
and one uniform per draw with the pass's decision (:meth:`Qwen38TTNNDraftSampler.write_decision`); the draft lands the
k candidate rows the draws read beside the pass row (one wide row, one read). Under the greedy policy the sampler copies
the greedy tile (bitwise the argmax drafts), so a greedy or vLLM-decided pass through the same captured form drafts
exactly as before.

The host's q is the device sampler's law, exactly: :func:`draft_law` counts, for every kept lane, the uniforms
``n * 2**-24`` (``n < 2**24``) whose draw lands on it under the sampler's arithmetic (integer table weights, exact
prefix sums, ``theta = fp32(u * S)``); ``q(lane) = count / 2**24``, exact in fp32. The same counts give the lane each
uniform draws, so the host re-derives every draft from its uniform and its row (:func:`check_draws`): a draft the law
does not predict (never expected) makes the pass fall back to the point-mass acceptance, which is exact for any
drafts. D25: :func:`draft_law` runs in numpy with N(c) in closed form (:func:`_theta_below_closed`) and the weight
table cached per temperature; :func:`draft_law_reference` (torch, the binary search :func:`_theta_below`) is the same
law, kept as the tests' reference and for device-side acceptance work.

The acceptance itself (``speculative_sampling.accept_speculative``: accept ``d_j`` w.p. ``min(1, p_j(d_j) / q_j(d_j))``,
else ``x ~ norm(max(0, p_j - q_j))``) stays in the host-decided split verify (``qwen38_sampling.accept_pass``).
"""

from __future__ import annotations

import dataclasses
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import replicate_tensor_2d_mesh_mapper
from models.demos.blackhole.qwen38_flash_next.ttnn.device_sampler import (
    DELTA_GRID,
    TABLE_SIZE,
    Qwen38DeviceSamplerPolicy,
    candidate_row_lanes,
    weight_table,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import (
    SAMPLING_CANDIDATE_ROW_SHAPE,
    SAMPLING_CANDIDATES_PER_DEVICE,
    TP_SIZE,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import UNIFORM_BITS, Qwen38RowDistribution

SAMPLED_DRAFTS_ENV = "QWEN38_MTP_SAMPLED_DRAFTS"
ROW_WIDTH = SAMPLING_CANDIDATE_ROW_SHAPE[3]  # one candidate row: [values | ids] per shard (128 lanes at TP2)
LANES = TP_SIZE * SAMPLING_CANDIDATES_PER_DEVICE
UNIFORM_LANES = 16  # sampler_tail's SCALAR_LANES: the uniforms row, one 64-byte page
UNIFORM_SCALE = 1 << UNIFORM_BITS
DRAFT_STREAM_SALT = 0xD21D_5A3B_9C4E_7F01  # the draft uniforms' splitmix64 stream: the request seed xor this


def sampled_drafts_from_env(environ: Mapping[str, str] | None = None) -> bool:
    """``QWEN38_MTP_SAMPLED_DRAFTS``: 1 / unset (the default since D21b) samples the split verify's drafts on the device
    (D21), 0 keeps the argmax drafts (the pre-D21 forms, bitwise). The default follows the draft sampler's program: where
    the active model does not admit ``fused/sampler_tail`` at this TP width (the second model) unset / empty is off; an
    explicit 1 there is refused when the sampler is allocated."""

    env = os.environ if environ is None else environ
    raw = env.get(SAMPLED_DRAFTS_ENV, "").strip()
    if raw not in ("0", "1", ""):
        raise ValueError(f"{SAMPLED_DRAFTS_ENV} must be 0 or 1, got {raw!r}")
    if raw:
        return raw == "1"
    return sampler_tail_admitted()


def sampler_tail_admitted() -> bool:
    """Whether the active model admits ``fused/sampler_tail`` (the draft sampler's program) at this TP width."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampler_tail
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused.registry import TP_ADMITTED

    return TP_SIZE in TP_ADMITTED.get(sampler_tail.NAME, frozenset())


def draft_stream_seed(seed: int) -> int:
    return (int(seed) ^ DRAFT_STREAM_SALT) & ((1 << 64) - 1)


# --------------------------------------------------------------------------- the host law (exact)


@dataclass(frozen=True)
class Qwen38DraftLaw:
    """The device sampler's distribution over one candidate row: the kept lanes in rank order (``tokens``), and per lane
    the number of the 2**24 uniforms that draw it (``counts``, summing to 2**24) and the first such ``n``
    (``starts``: lane j draws ``n`` in ``[starts[j], starts[j] + counts[j])``)."""

    tokens: torch.Tensor  # int64 [kept]
    counts: torch.Tensor  # int64 [kept]
    starts: torch.Tensor  # int64 [kept]

    def distribution(self) -> Qwen38RowDistribution:
        """q as a row distribution (probabilities ``count / 2**24``: exact in fp32 and fp64); zero-count lanes kept."""

        return Qwen38RowDistribution(self.tokens, self.counts.to(torch.float64) / float(UNIFORM_SCALE), False)

    def probability(self, token: int) -> float:
        hits = torch.nonzero(self.tokens == int(token))
        return 0.0 if hits.numel() == 0 else float(self.counts[int(hits[0])]) / float(UNIFORM_SCALE)

    def draw(self, uniform: float) -> int:
        """The token the device draws at ``uniform`` (a multiple of 2**-24)."""

        n = int(round(float(uniform) * UNIFORM_SCALE))
        if n * 1.0 != float(uniform) * UNIFORM_SCALE or not 0 <= n < UNIFORM_SCALE:
            raise ValueError(f"uniform must be a multiple of 2**-{UNIFORM_BITS} in [0, 1), got {uniform!r}")
        ends = (self.starts + self.counts).numpy()
        lane = int(np.searchsorted(ends, n, side="right"))
        return int(self.tokens[min(lane, self.tokens.numel() - 1)])


def _theta_below(thresholds: np.ndarray, total: int) -> np.ndarray:
    """``N(c) = #{n in [0, 2**24): fp32(n * 2**-24 * total) < c}`` per threshold ``c`` (theta is non-decreasing in n;
    the product ``n * total`` is exact in fp64 and the cast to fp32 rounds to nearest even, as the SFPU does)."""

    low = np.zeros(thresholds.shape, dtype=np.int64)  # theta(low - 1) < c (vacuous at 0)
    high = np.full(thresholds.shape, UNIFORM_SCALE, dtype=np.int64)  # theta(high) >= c (vacuous at 2**24)
    scale = float(total) / float(UNIFORM_SCALE)
    target = thresholds.astype(np.float32)
    while np.any(low < high):
        active = low < high
        mid = (low + high) // 2
        theta = (mid.astype(np.float64) * scale).astype(np.float32)
        below = theta < target
        low = np.where(below & active, mid + 1, low)
        high = np.where(~below & active, mid, high)
    return low


def _theta_below_closed(thresholds: np.ndarray, total: int) -> np.ndarray:
    """:func:`_theta_below` in closed form (D23 / D25). Every threshold ``c`` is an integer in ``[1, 2**24)`` (a prefix sum of
    integer table weights; ``total < 2**24``), so ``fp32(x) >= c`` iff ``x > m``, or ``x == m`` when ``c``'s mantissa is
    even (ties to even), with ``m = (prev_fp32(c) + c) / 2``. ``x = n * total / 2**24``, so with ``B = 2m * 2**24`` (an
    integer < 2**49: ``prev_fp32(c)`` has at most 24 fraction bits) the first ``n`` with ``fp32(x) >= c`` is
    ``ceil(B / 2 total)`` (c even) or ``floor(B / 2 total) + 1`` (c odd): one integer division per threshold."""

    c = np.asarray(thresholds, dtype=np.int64)
    if c.size == 0:
        return c.copy()
    if int(c.min()) < 1 or int(c.max()) >= UNIFORM_SCALE or not 1 <= int(total) < UNIFORM_SCALE:
        return _theta_below(c, total)  # outside the closed form's domain (never for a real row): the search
    c32 = c.astype(np.float32)
    prev = np.nextafter(c32, np.float32(-np.inf)).astype(np.float64)
    b = ((prev + c.astype(np.float64)) * float(UNIFORM_SCALE)).astype(np.int64)
    d = 2 * int(total)
    even = (c32.view(np.int32) & 1) == 0
    n = np.where(even, -((-b) // d), b // d + 1)
    return np.clip(n, 0, UNIFORM_SCALE)


_TABLES: dict[float, np.ndarray] = {}


def _table_weights(temperature: float) -> np.ndarray:
    """``weight_table(temperature)`` as int64 numpy (its entries are integers below 2**19), built once per temperature
    and shared read only."""

    table = _TABLES.get(float(temperature))
    if table is None:
        table = weight_table(temperature).reshape(-1).numpy().astype(np.int64)
        table.setflags(write=False)
        _TABLES[float(temperature)] = table
    return table


def draft_law(
    row: torch.Tensor, policy: Qwen38DeviceSamplerPolicy, *, table: torch.Tensor | None = None
) -> Qwen38DraftLaw:
    """The exact law of ``device_sampler_reference`` / ``fused/sampler_tail`` on one host candidate row (fp32
    ``[ROW_WIDTH]``) under a sampled ``policy`` (no presence penalty), in numpy (D25): the arithmetic of
    :func:`draft_law_reference` (rank by value then id, table weights, top-k / top-p / min-p, ``theta = fp32(u * S)``)
    with N(c) in closed form; equal to it lane for lane (tests). ``table`` (FP32 ``weight_table``) overrides the
    cached table."""

    if policy.greedy:
        raise ValueError("the greedy policy has no draft law (the drafts are the argmaxes)")
    if policy.presence_penalty != 0:
        raise ValueError("draft sampling takes no presence penalty")
    weights_table = _table_weights(policy.temperature) if table is None else table.reshape(-1).numpy().astype(np.int64)
    packs = row.reshape(-1).to(torch.float32).numpy().reshape(TP_SIZE, 2, SAMPLING_CANDIDATES_PER_DEVICE)
    values = packs[:, 0].reshape(-1)
    ids = packs[:, 1].reshape(-1).astype(np.int64)
    order = np.lexsort((ids, -values))  # value descending, then id ascending (the reference's two stable sorts)
    s_sorted, g_sorted = values[order], ids[order]
    delta = (s_sorted - s_sorted[0]) * np.float32(-float(DELTA_GRID))
    index = np.clip(np.floor(delta), 0.0, float(TABLE_SIZE - 1)).astype(np.int64)
    weights = weights_table[index]  # fancy indexing: a copy
    weights[policy.top_k :] = 0
    inclusive = np.cumsum(weights)
    exclusive = inclusive - weights
    tau = np.float32(policy.top_p) * np.float32(inclusive[policy.top_k - 1])
    k_p = int(np.count_nonzero(exclusive.astype(np.float32) <= tau))
    k_m = int(np.count_nonzero(weights.astype(np.float32) >= np.float32(policy.min_weight)))
    kept = min(k_p, k_m)
    if kept < 1:
        raise AssertionError(f"kept prefix {kept}: lane 0 always has the full weight")
    total = int(inclusive[kept - 1])
    below = np.empty(kept + 1, dtype=np.int64)
    below[0] = 0
    if kept > 1:
        below[1:kept] = _theta_below_closed(inclusive[: kept - 1], total)
    below[kept] = UNIFORM_SCALE
    tokens = torch.from_numpy(g_sorted[:kept].copy())
    return Qwen38DraftLaw(tokens, torch.from_numpy(np.diff(below)), torch.from_numpy(below[:kept].copy()))


def draft_law_reference(
    row: torch.Tensor, policy: Qwen38DeviceSamplerPolicy, *, table: torch.Tensor | None = None
) -> Qwen38DraftLaw:
    """The exact law of ``device_sampler_reference`` / ``fused/sampler_tail`` on one host candidate row (fp32
    ``[ROW_WIDTH]``) under a sampled ``policy`` (no presence penalty): the same rank, table weights, filters and
    ``theta = fp32(u * S)``, with ``u`` ranging over the 2**24 draws. The D21 form (torch, N(c) by binary search):
    the reference :func:`draft_law` is tested against."""

    if policy.greedy:
        raise ValueError("the greedy policy has no draft law (the drafts are the argmaxes)")
    if policy.presence_penalty != 0:
        raise ValueError("draft sampling takes no presence penalty")
    values, ids = candidate_row_lanes(row.reshape(-1).to(torch.float32))
    if table is None:
        table = weight_table(policy.temperature)
    table = table.reshape(-1)
    by_id = torch.argsort(ids)
    order = by_id[torch.sort(values[by_id], descending=True, stable=True).indices]
    s_sorted, g_sorted = values[order], ids[order]
    delta = (s_sorted - s_sorted[0]) * -float(DELTA_GRID)
    index = torch.clamp(torch.floor(delta), 0.0, float(TABLE_SIZE - 1)).to(torch.int64)
    weights = table[index].to(torch.int64)
    weights[policy.top_k :] = 0
    inclusive = torch.cumsum(weights, dim=0)
    exclusive = inclusive - weights
    total_top_k = inclusive[policy.top_k - 1]
    tau = (torch.tensor(policy.top_p, dtype=torch.float32) * total_top_k.to(torch.float32)).to(torch.float32)
    k_p = int((exclusive.to(torch.float32) <= tau).sum())
    k_m = int((weights.to(torch.float32) >= torch.tensor(policy.min_weight, dtype=torch.float32)).sum())
    kept = min(k_p, k_m)
    if kept < 1:
        raise AssertionError(f"kept prefix {kept}: lane 0 always has the full weight")
    total = int(inclusive[kept - 1])
    below = np.zeros(kept + 1, dtype=np.int64)  # below[j + 1] = N(C_j); lane j draws n in [N(C_{j-1}), N(C_j))
    if kept > 1:
        below[1:kept] = _theta_below(inclusive[: kept - 1].numpy(), total)
    below[kept] = UNIFORM_SCALE  # the last kept lane takes every theta >= C_{kept-2} (the clamp)
    starts = torch.from_numpy(below[:kept].copy())
    counts = torch.from_numpy(np.diff(below))
    return Qwen38DraftLaw(g_sorted[:kept].clone(), counts, starts)


@dataclass(frozen=True)
class Qwen38DraftProposal:
    """What a pass's drafts were sampled with: the k candidate rows the draws read (fp32 ``[k, ROW_WIDTH]``: the
    alignment row ``a``'s, then each draft row's), the policy and the k uniforms (draw j = draft j + 1)."""

    rows: torch.Tensor
    policy: Qwen38DeviceSamplerPolicy
    uniforms: tuple[float, ...]

    def laws(self) -> list[Qwen38DraftLaw]:
        return [draft_law(self.rows[j], self.policy) for j in range(self.rows.shape[0])]


def check_draws(laws: Sequence[Qwen38DraftLaw], uniforms: Sequence[float], drafts: Sequence[int]) -> list[int]:
    """The rows whose device draft is not the law's draw at its uniform (always empty unless the law is wrong)."""

    return [j for j, (law, u, d) in enumerate(zip(laws, uniforms, drafts)) if law.draw(u) != int(d)]


# --------------------------------------------------------------------------- the device side


def _upload(mesh_device, host: torch.Tensor, dtype, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=None):
    return ttnn.from_torch(
        host,
        dtype=dtype,
        layout=layout,
        device=mesh_device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG if memory_config is None else memory_config,
        mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device) if mesh_device.get_num_devices() > 1 else None,
    )


# One sampler history (sampler_tail's per-row presence bits, an L1 shard on core (0, 0)) per mesh, shared by every
# draft sampler: draft sampling takes no presence penalty, so nothing reads the bits the kernel sets.
# ``id(mesh) -> [mesh, history, count]``: the entry holds its mesh, so the mesh's id is not reused while the entry
# lives, and it is returned only to that mesh object (``is``), as fused/'s ``MeshCache``. A bare ``id(mesh)`` key
# would hand a later mesh at a freed mesh's id (a test process opens one per test; a sampler left unreleased keeps
# the count up) the old device's L1 history, which the new device never reserved.
_SHARED_HISTORY: dict[int, list[Any]] = {}


def _history_entry(mesh_device) -> list[Any] | None:
    entry = _SHARED_HISTORY.get(id(mesh_device))
    return entry if entry is not None and entry[0] is mesh_device else None


def _acquire_history(mesh_device):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampler_tail

    entry = _history_entry(mesh_device)
    if entry is None:
        history = _upload(
            mesh_device,
            sampler_tail.history_image(1, [[]]),
            ttnn.uint32,
            memory_config=sampler_tail.Qwen38TTNNSamplerTailConstants.history_memory_config(1),
        )
        entry = _SHARED_HISTORY[id(mesh_device)] = [mesh_device, history, 0]
    entry[2] += 1
    return entry[1]


def _release_history(mesh_device) -> None:
    entry = _history_entry(mesh_device)
    if entry is None:
        return
    entry[2] -= 1
    if entry[2] <= 0:
        ttnn.deallocate(entry[1])
        del _SHARED_HISTORY[id(mesh_device)]


@dataclass
class Qwen38TTNNDraftSampler:
    """One verify state's draft sampler (allocated beside its split buffers, before any capture).

    ``constants`` the 1-row ``sampler_tail`` constants (policy row, weight table, the shared history, guard);
    host-written per pass: ``uniforms`` (lane j: draw j's uniform) and ``q_index`` (``a * ROW_WIDTH + lane``: row
    ``a`` of the alignment candidates); constants ``uniform_index[j]`` (every lane j: the gather of draw j's uniform);
    device-written: ``alignment_candidates`` ``[1,1,rows,ROW_WIDTH]``, ``first_row`` (the tail's draw row, read by
    the draft), ``scratch_row`` (the draft rows' candidate target) and ``wide_row`` ``[pass row | k rows]``."""

    drafts: int
    rows: int
    constants: Any
    uniforms: Any
    q_index: Any
    uniform_index: tuple[Any, ...]
    alignment_candidates: Any
    first_row: Any
    scratch_row: Any
    wide_row: Any
    rest_lanes: Any  # FP32 ROW_MAJOR [1,1,1,31] zeros: the greedy tile's lanes past lane 0
    pass_row_width: int
    mesh_device: Any = field(repr=False, default=None)
    written_accept: int | None = None
    passes_sampled: int = 0
    # D25: the q_index host tensors by accepted count (built once each, copied on a change of a)
    q_index_host: dict[int, Any] = field(default_factory=dict, repr=False)
    # D37 item 8 (``mtp_sampler_merge``): the rows it draws from are canonical (the split's fused candidates), so
    # sampler_tail merges the shard lists; set by the split that owns it (``Qwen38TTNNVerifySplit.allocate``)
    sorted_rows: bool = False

    @classmethod
    def allocate(cls, mesh_device, *, drafts: int, pass_row_width: int) -> "Qwen38TTNNDraftSampler":
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampler_tail

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused.registry import TP_ADMITTED

        if TP_SIZE not in TP_ADMITTED.get(sampler_tail.NAME, frozenset()):
            raise RuntimeError(f"draft sampling needs fused/sampler_tail, not admitted at TP {TP_SIZE}")
        rows = drafts + 1
        if drafts > UNIFORM_LANES:
            raise ValueError(f"{drafts} draws do not fit the {UNIFORM_LANES}-lane uniforms row")
        made: list[Any] = []

        def up(host, dtype, layout=ttnn.ROW_MAJOR_LAYOUT):
            tensor = _upload(mesh_device, host, dtype, layout)
            made.append(tensor)
            return tensor

        history = _acquire_history(mesh_device)
        try:
            greedy = Qwen38DeviceSamplerPolicy.greedy_policy()
            uniforms = up(torch.zeros(1, 1, 1, UNIFORM_LANES), ttnn.float32)
            constants = sampler_tail.Qwen38TTNNSamplerTailConstants(
                rows=1,
                policy_row=up(sampler_tail._policy_row(greedy), ttnn.float32),
                uniforms=uniforms,
                weight_table=up(weight_table(1.0), ttnn.float32),
                history=history,
                guard=up(torch.zeros(1, 1, 1, UNIFORM_LANES), ttnn.float32),
                resident_temperature=1.0,
                resident_policy=greedy,
                mesh_device=mesh_device,
            )
            result = cls(
                drafts=drafts,
                rows=rows,
                constants=constants,
                uniforms=uniforms,
                q_index=up(torch.arange(ROW_WIDTH, dtype=torch.int32).reshape(1, 1, 1, ROW_WIDTH), ttnn.uint32),
                uniform_index=tuple(
                    up(torch.full((1, 1, 1, UNIFORM_LANES), j, dtype=torch.int32), ttnn.uint32) for j in range(drafts)
                ),
                alignment_candidates=up(torch.zeros(1, 1, rows, ROW_WIDTH), ttnn.float32),
                first_row=up(torch.zeros(1, 1, 1, ROW_WIDTH), ttnn.float32),
                scratch_row=up(torch.zeros(1, 1, 1, ROW_WIDTH), ttnn.float32),
                wide_row=up(torch.zeros(1, 1, 1, pass_row_width + drafts * ROW_WIDTH), ttnn.float32),
                rest_lanes=up(torch.zeros(1, 1, 1, 31), ttnn.float32),
                pass_row_width=pass_row_width,
                mesh_device=mesh_device,
                written_accept=0,
            )
            return result
        except BaseException:
            for tensor in made:
                ttnn.deallocate(tensor)
            _release_history(mesh_device)
            raise

    # -- host writes

    def host_written(self) -> tuple[Any, ...]:
        c = self.constants
        return (c.policy_row, c.weight_table, c.history, c.guard, self.uniforms, self.q_index)

    def device_written(self) -> tuple[Any, ...]:
        return (self.alignment_candidates, self.first_row, self.scratch_row, self.wide_row, self.constants.guard)

    def write_policy(self, policy: Qwen38DeviceSamplerPolicy | None) -> dict[str, Any]:
        """The draws' policy (None: greedy, the argmax drafts); written only when it changes."""

        return self.constants.write_policy(Qwen38DeviceSamplerPolicy.greedy_policy() if policy is None else policy)

    def write_decision(
        self, accepted: int, policy: Qwen38DeviceSamplerPolicy | None, uniforms: Sequence[float] | None
    ) -> None:
        """With a pass's decision (between head and tail): the policy, and under a sampled policy the k uniforms and
        the alignment row's index (``accepted``). Under the greedy policy nothing else is written (the draws copy the
        greedy tiles)."""

        sampled = policy is not None and not policy.greedy
        if sampled and (uniforms is None or len(uniforms) != self.drafts):
            raise ValueError(f"a sampled draft policy needs {self.drafts} uniforms, got {uniforms}")
        self.write_policy(policy if sampled else None)
        if not sampled:
            return
        row = torch.zeros(1, 1, 1, UNIFORM_LANES, dtype=torch.float32)
        for j, uniform in enumerate(uniforms):
            if not 0 <= uniform < 1 or uniform * UNIFORM_SCALE != int(uniform * UNIFORM_SCALE):
                raise ValueError(f"draft uniform must be a multiple of 2**-{UNIFORM_BITS} in [0, 1), got {uniform!r}")
            row[0, 0, 0, j] = uniform
        replicate = replicate_tensor_2d_mesh_mapper(self.mesh_device) if self.mesh_device.get_num_devices() > 1 else None
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(row, dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=replicate), self.uniforms
        )
        if accepted != self.written_accept:
            host_index = self.q_index_host.get(int(accepted))
            if host_index is None:
                index = (torch.arange(ROW_WIDTH, dtype=torch.int32) + int(accepted) * ROW_WIDTH).reshape(
                    1, 1, 1, ROW_WIDTH
                )
                host_index = self.q_index_host[int(accepted)] = ttnn.from_torch(
                    index, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=replicate
                )
            ttnn.copy_host_to_device_tensor(host_index, self.q_index)
            self.written_accept = int(accepted)
        self.passes_sampled += 1

    def mark_corruptible(self) -> None:
        from ttnn.tools.trace_allocation_tracker import acknowledge_corruptible

        for tensor in (*self.host_written(), *self.device_written()):
            acknowledge_corruptible(tensor)

    def release(self) -> None:
        c = self.constants
        for tensor in (
            c.policy_row,
            c.weight_table,
            c.guard,
            self.uniforms,
            self.q_index,
            *self.uniform_index,
            self.alignment_candidates,
            self.first_row,
            self.scratch_row,
            self.wide_row,
            self.rest_lanes,
        ):
            ttnn.deallocate(tensor)
        self.q_index_host.clear()
        _release_history(self.mesh_device)

    # -- device ops (inside the captured tail and draft)

    def draw(self, row, greedy_tile, draw_index: int):
        """Draw ``draw_index`` (0: the alignment's ``d_1``; j: draft row j's ``d_{j+1}``) from the candidate row
        ``row`` (fp32 ROW_MAJOR ``[1,1,1,ROW_WIDTH]``), the greedy token tile beside it; returns the token as an FP32
        ROW_MAJOR ``[1,1,1,1]`` lane (a 32-bit copy of the kernel's lane 0). Neither input is consumed."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import sampler_tail

        dram = ttnn.DRAM_MEMORY_CONFIG
        uniform = ttnn.gather(self.uniforms, 3, self.uniform_index[draw_index], memory_config=dram)
        constants = dataclasses.replace(self.constants, uniforms=uniform)
        token_tile = sampler_tail.sampler_tail(row, greedy_tile, constants, sorted_rows=self.sorted_rows)
        ttnn.deallocate(uniform)
        token_lanes = ttnn.to_layout(token_tile, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
        ttnn.deallocate(token_tile)
        lane = ttnn.slice(token_lanes, (0, 0, 0, 0), (1, 1, 1, 1), memory_config=dram)
        ttnn.deallocate(token_lanes)
        return lane

    def greedy_tile(self, lane):
        """The FP32 TILE ``[1,1,1,32]`` token tile of one greedy id lane (lane 0 = the id): the sampler's greedy input."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        lanes = ttnn.concat([lane, self.rest_lanes], dim=3, memory_config=dram)
        tile = ttnn.to_layout(lanes, ttnn.TILE_LAYOUT, memory_config=dram)
        ttnn.deallocate(lanes)
        return tile

    def alignment_row(self, candidates_rows):
        """Row ``a`` (the host-written ``q_index``) of the alignment rows' candidate rows ``[1,1,rows,ROW_WIDTH]``: an
        FP32 ROW_MAJOR ``[1,1,1,ROW_WIDTH]`` 32-bit copy."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        flat = ttnn.reshape(candidates_rows, (1, 1, 1, self.rows * ROW_WIDTH))
        row = ttnn.gather(flat, 3, self.q_index, memory_config=dram)
        if not _same_buffer(flat, candidates_rows):
            ttnn.deallocate(flat)
        return row

    def land_wide_row(self, pass_row, draw_rows: Sequence[Any]) -> None:
        """``[pass_row | first_row | draw_rows]`` into ``wide_row`` (the draft's assembly; ``draw_rows`` released)."""

        dram = ttnn.DRAM_MEMORY_CONFIG
        wide = ttnn.concat([pass_row, self.first_row, *draw_rows], dim=3, memory_config=dram)
        landed = ttnn.copy(wide, self.wide_row)
        if landed is not None and not _same_buffer(landed, self.wide_row):
            raise RuntimeError("the draft sampler's wide row did not land in place")
        ttnn.deallocate(wide)
        for row in draw_rows:
            ttnn.deallocate(row)

    # -- host readback

    def parse_wide_row(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The wide row as read: the pass row's lanes and the k candidate rows fp32 ``[k, ROW_WIDTH]``."""

        values = values.reshape(-1)
        width = self.pass_row_width + self.drafts * ROW_WIDTH
        if values.numel() != width:
            raise RuntimeError(f"draft wide row has {values.numel()} lanes, expected {width}")
        rows = values[self.pass_row_width :].reshape(self.drafts, ROW_WIDTH).to(torch.float32).clone()
        return values[: self.pass_row_width], rows

    def read_wide_row(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.parse_wide_row(ttnn.to_torch(ttnn.get_device_tensors(self.wide_row)[0]))


def _same_buffer(a, b) -> bool:
    try:
        return int(a.buffer_address()) == int(b.buffer_address())
    except Exception:  # noqa: BLE001
        return False


def proposal_for(sampler: Qwen38TTNNDraftSampler | None, rows: torch.Tensor | None, decision: Any) -> Any:
    """The proposal of the drafts a pass just assembled: its decision's draft policy and uniforms with the rows read,
    or None (argmax drafts: no sampler, no rows, or the greedy policy)."""

    if sampler is None or rows is None or decision is None:
        return None
    policy = getattr(decision, "draft_policy", None)
    uniforms = getattr(decision, "draft_uniforms", None)
    if policy is None or policy.greedy or uniforms is None:
        return None
    return Qwen38DraftProposal(rows, policy, tuple(float(u) for u in uniforms))


__all__ = [
    "DRAFT_STREAM_SALT",
    "ROW_WIDTH",
    "SAMPLED_DRAFTS_ENV",
    "Qwen38DraftLaw",
    "Qwen38DraftProposal",
    "Qwen38TTNNDraftSampler",
    "check_draws",
    "draft_law",
    "draft_law_reference",
    "draft_stream_seed",
    "proposal_for",
    "sampled_drafts_from_env",
]
