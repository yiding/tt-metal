# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M5 C2: the dynamic expert cache (option B: a routing-index remap in the model directory, no ``moe_compute`` change).

Virtual expert ids, per cached layer: a cached expert ``e`` on its home card ``d`` in slot ``s`` is ``d * 256 + s``;
every uncached expert of card ``d`` is the sentinel ``d * 256 + 255``. The static cache mapping marks virtual
``d * 256 + [0, K)`` local to card ``d`` (``K <= 255``: the sentinel is never local), and ``moe_compute``'s rank order
over those ids is the slot. The only dynamic device state is the remap table ``[48, 512]`` uint16 (original id ->
virtual id), identical on every card; ``fused.expert_cache.remap`` applies one layer's row to the routing indices
inside the traced pass. The host-routed readback keeps the original ids (the CPU path is unchanged).

This module holds the pure host parts (ids, tables, the LRU policy) and the upload path (:class:`ExpertStager`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from models.demos.blackhole.qwen38_flash_next.config import DIMS

ROUTED_EXPERTS = DIMS.num_experts
CARD_SPAN = 256
SENTINEL_SLOT = 255
MAX_SLOTS = SENTINEL_SLOT  # slots 0..254; slot 255 is the never-local sentinel
MOE_LAYERS = DIMS.layers


def experts_per_card(tp_size: int) -> int:
    return ROUTED_EXPERTS // tp_size


def home_card(expert: int, tp_size: int) -> int:
    return int(expert) // experts_per_card(tp_size)


def virtual_id(card: int, slot: int) -> int:
    if not 0 <= slot < MAX_SLOTS:
        raise ValueError(f"slot {slot} outside [0, {MAX_SLOTS})")
    return int(card) * CARD_SPAN + int(slot)


def sentinel_id(card: int) -> int:
    return int(card) * CARD_SPAN + SENTINEL_SLOT


def virtual_cached_ids(slots: int, tp_size: int) -> tuple[int, ...]:
    """The virtual ids the static cache mapping / owner rows mark local: ``d * 256 + [0, slots)`` per card."""

    if not 1 <= slots <= MAX_SLOTS:
        raise ValueError(f"a cached layer has 1..{MAX_SLOTS} slots per card, got {slots}")
    return tuple(virtual_id(d, s) for d in range(tp_size) for s in range(slots))


def uncached_row(tp_size: int) -> np.ndarray:
    """One layer's table row with nothing cached: every expert -> its home card's sentinel."""

    experts = np.arange(ROUTED_EXPERTS)
    return ((experts // experts_per_card(tp_size)) * CARD_SPAN + SENTINEL_SLOT).astype(np.uint16)


def table_row(slot_of: dict[int, int], tp_size: int) -> np.ndarray:
    """A layer's row: ``slot_of`` (cached expert -> slot on its home card) -> virtual ids, the rest sentinels."""

    row = uncached_row(tp_size)
    for expert, slot in slot_of.items():
        row[int(expert)] = virtual_id(home_card(expert, tp_size), slot)
    return row


def cached_from_row(row: np.ndarray, tp_size: int) -> dict[int, int]:
    """The inverse of :func:`table_row` (expert -> slot), for checks."""

    out = {}
    for expert, value in enumerate(np.asarray(row).tolist()):
        card, slot = divmod(int(value), CARD_SPAN)
        if card != home_card(expert, tp_size):
            raise ValueError(f"table row: expert {expert} maps to card {card}, its home is {home_card(expert, tp_size)}")
        if slot != SENTINEL_SLOT:
            out[expert] = slot
    return out


# ---------------------------------------------------------------- configuration

CACHE_ENV = "QWEN38_EXPERT_CACHE"  # off (the chain default; the launcher turns it on for TP2 <= 32k, 1-2 seqs) | on | K (slots per card per cached layer; on = 128)
MODE_ENV = "QWEN38_EXPERT_CACHE_MODE"  # lru (default) | frozen | reset
BUDGET_ENV = "QWEN38_EXPERT_CACHE_BUDGET_MB"  # upload budget per device per pass (default 8: the C2 re-pick at the measured upload cost)
WINDOW_ENV = "QWEN38_EXPERT_CACHE_WINDOW"  # doorkeeper window in passes (default 8; 0 = admit every miss)
LAYERS_ENV = "QWEN38_EXPERT_CACHE_LAYERS"  # cached layers (default: every offloaded backbone layer), "0-11,20" form
WARM_ENV = "QWEN38_EXPERT_CACHE_SETS"  # the hot-set ranking JSON (warm start); unset or empty: ttnn/expert_cache_warm.json
ASSERT_ENV = "QWEN38_EXPERT_CACHE_ASSERT"  # 1: per pass, compare the host's hit/miss view with the device's
STAGED_ENV = "QWEN38_EXPERT_CACHE_STAGED"  # staging positions (experts per card per upload batch, default 8)
STAGE_ENV = "QWEN38_EXPERT_CACHE_STAGE"  # tail (default) | early | boundary: where a pass's decision and staging run (STAGES)
STAGE_TRACE_ENV = "QWEN38_EXPERT_CACHE_STAGE_TRACE"  # profiling: a file for the background staging spans
COPY_ENV = "QWEN38_EXPERT_CACHE_COPY"  # list (default: fixed program + device work list) | args (runtime-arg program)
MODES = ("lru", "frozen", "reset")
# M5 C6: where a pass's decision (``end_pass`` + batches), the first batch's staging and its staging write run. The
# switch (slot copies, table, CPU masks) is always at the next decode pass's boundary.
#   tail (default): the decision and the staging on the pass thread at the pass tail (``pass_tail``: the driver's call
#          after the pass's last enqueue, before its readback, under the device's remaining work), then the staging
#          write on the replayer's read queue;
#   early: the decision and the staging on the plan thread from the pass's last cached cut on, the write at the pass
#          tail. Measured (M5 C6): the plan thread's Python holds the GIL while the pass thread finishes layer 47's cut,
#          so that cut stays ~1 ms slower than in tail mode (no gain there);
#   boundary: everything at the boundary (C2's blocking form).
STAGES = ("tail", "early", "boundary")
EXPERT_MB = 2.7648  # one expert's w0_w1 + w2 on its card at ring 8
HALF_LIFE = 64.0  # passes: the decayed miss frequency that ranks candidates across layers (dynsim's)
DECAY = 0.5 ** (1.0 / HALF_LIFE)
LOG_EVERY = 256  # passes between serve-log counter lines


@dataclass(frozen=True)
class ExpertCacheConfig:
    slots: int
    mode: str = "lru"
    budget_mb: float = 8.0
    window: int = 8
    layers: tuple[int, ...] | None = None  # None: every offloaded backbone layer
    warm: str | None = None
    assert_mode: bool = False
    staged: int = 8
    stage: str = "tail"  # STAGES: where the decision and the staging (and the staging write) run
    copy: str = "list"  # list: SlotCopier (fixed program, device work list); args: slot_copy_groups (runtime args)

    @property
    def budget_experts(self) -> float:
        """Upload credit per card per pass (experts)."""

        return self.budget_mb / EXPERT_MB


# The launches the cache is validated on (M5 C4): TP2, a launch length up to the 32k build, 1-2 sequences. Elsewhere it
# does not fit the DRAM the build plans for (C4 gate 5: TP1 and the 262k launch failed at start), so the launchers
# (tools/qwen38_pinned_cache.sh qwen38_expert_cache_gate, the same limits) turn it off and say why in
# FALLBACK_ENV; the chain checks again what it knows (the TP) and records the reason in its startup summary.
FALLBACK_ENV = "QWEN38_EXPERT_CACHE_FALLBACK"
# FIT2 (trial launches outside the validated set): 1 lets an explicit QWEN38_EXPERT_CACHE with an explicit
# QWEN38_RESIDENT_EXPERT_LAYERS through the context / seqs limits at TP2 (the launcher warns once; the placement counts
# the cache's slots in the expert budget, hybrid.plan_residency). Unset (the default): the limits below, unchanged.
UNVALIDATED_ENV = "QWEN38_EXPERT_CACHE_UNVALIDATED"
SUPPORTED_TP = 2
SUPPORTED_MAX_CONTEXT = 32768
SUPPORTED_MAX_SEQS = 2
# FIT3: the long seqs-2 launch (TP2, --max-num-seqs 2, --max-model-len above SUPPORTED_MAX_CONTEXT: the 384k pool) is
# validated too, with its own layout: LONG_SLOTS slots per card per cached layer and LONG_RESIDENT (+ the MTP layer)
# resident, the other 41 backbone layers cached (FIT2 / FIT3 gates). The launcher applies it by default and sets
# AUTO_ENV; seqs 1 and 3+ above 32768 stay off.
SUPPORTED_LONG_SEQS = 2
LONG_SLOTS = 85
LONG_RESIDENT = "0,1,2,6,7,10,13"
# Set by the launcher when it chose the layout itself (its default): "budget" for the long seqs-2 layout (its resident
# layers plus the cache's slots must fit the expert budget), "free" for the 32k layouts (the override rule: free DRAM
# less the workspace and the traces). A launcher layout that does not fit falls back to the cache-off build with one
# warning (hybrid.Qwen38HybridExperts.place_from_budget) instead of failing at start. Unset: an explicit layout, refused
# as before when it does not fit.
AUTO_ENV = "QWEN38_EXPERT_CACHE_AUTO"
AUTO_RULES = ("budget", "free")
# The defaults the launchers apply in a validated launch (tools/qwen38_pinned_cache.sh, QWEN38_EXPERT_CACHE_RESIDENT_*
# and QWEN38_EXPERT_CACHE_WARM_FILE; a no-device test keeps them equal): the cache build's resident MoE layers per
# --max-num-seqs (M5 C2) and the warm start (M5 C1 hot sets, the ranking; also the chain's default with the cache on).
DEFAULT_RESIDENT = {1: "0,1,2,6,7,8,10,11,13,18,22,26", 2: "0,1,2,7,10,13"}
WARM_FILE = str(Path(__file__).with_name("expert_cache_warm.json"))
LAYER_LOG_EVERY = 4  # periodic counter lines between the cumulative per-layer hit lines


def unvalidated_from_env(environ=None) -> bool:
    """``QWEN38_EXPERT_CACHE_UNVALIDATED=1``: the trial opt-in past the context / seqs limits (TP2 only)."""

    import os

    environ = os.environ if environ is None else environ
    return (environ.get(UNVALIDATED_ENV) or "").strip() == "1"


def launch_support(
    tp: int, context: int | None = None, seqs: int | None = None, *, unvalidated: bool | None = None
) -> str | None:
    """None when the cache is validated for this launch, else the reason it falls back to off (``None`` arguments:
    unknown, not checked). ``unvalidated`` (default: ``QWEN38_EXPERT_CACHE_UNVALIDATED``) lifts the context and seqs
    limits at TP2, never the TP or the model."""

    if not DIMS.manifest.reference_dims:
        # validated (sizes, warm set, resident layers) for the first model only
        return (
            f"{CACHE_ENV} is validated for the first model only, not {DIMS.manifest.display_name}; "
            "the expert cache is off"
        )
    if unvalidated is None:
        unvalidated = unvalidated_from_env()
    if int(tp) != SUPPORTED_TP:
        why = f"TP{int(tp)}"
    elif unvalidated:
        return None
    elif seqs is not None and not 1 <= int(seqs) <= SUPPORTED_MAX_SEQS:
        why = f"--max-num-seqs {int(seqs)}"
    elif context is not None and int(context) > SUPPORTED_MAX_CONTEXT and (seqs is None or int(seqs) != SUPPORTED_LONG_SEQS):
        why = f"--max-model-len {int(context)}" + ("" if seqs is None else f" at --max-num-seqs {int(seqs)}")
    else:
        return None
    return (
        f"{CACHE_ENV} is not supported with {why} (validated: TP{SUPPORTED_TP}, --max-model-len <= "
        f"{SUPPORTED_MAX_CONTEXT} at --max-num-seqs 1-{SUPPORTED_MAX_SEQS}, or above it at --max-num-seqs "
        f"{SUPPORTED_LONG_SEQS}); the expert cache is off for this launch"
    )


def config_from_env(environ=None) -> ExpertCacheConfig | None:
    import os

    from models.demos.blackhole.qwen38_flash_next.ttnn.hybrid import parse_resident_override

    environ = os.environ if environ is None else environ
    text = (environ.get(CACHE_ENV) or "").strip().lower()
    if not text or text in ("0", "off", "none"):
        return None
    slots = 128 if text in ("1", "on") else int(text)
    if not 1 <= slots <= MAX_SLOTS:
        raise ValueError(f"{CACHE_ENV}: 1..{MAX_SLOTS} slots per card, got {text!r}")
    mode = (environ.get(MODE_ENV) or "lru").strip().lower()
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV} must be one of {MODES}, got {mode!r}")
    layers = environ.get(LAYERS_ENV)
    return ExpertCacheConfig(
        slots=slots,
        mode=mode,
        budget_mb=float(environ.get(BUDGET_ENV) or 8.0),
        window=int(environ.get(WINDOW_ENV) or 8),
        layers=None if not layers else parse_resident_override(layers),
        warm=environ.get(WARM_ENV) or WARM_FILE,
        assert_mode=(environ.get(ASSERT_ENV) or "0").strip() == "1",
        staged=int(environ.get(STAGED_ENV) or 8),
        stage=_stage_mode(environ.get(STAGE_ENV)),
        copy=_copy_mode(environ.get(COPY_ENV)),
    )


def _copy_mode(value) -> str:
    mode = (value or "list").strip().lower()
    if mode not in ("list", "args"):
        raise ValueError(f"{COPY_ENV} must be list or args, got {value!r}")
    return mode


def _stage_mode(value) -> str:
    mode = (value or "tail").strip().lower()
    if mode not in STAGES:
        raise ValueError(f"{STAGE_ENV} must be one of {STAGES}, got {value!r}")
    return mode


def warm_ranks(path: str, layer: int, tp_size: int) -> list[list[int]]:
    """Per card, the layer's home experts ranked hottest first (the hot-set ranking JSON's ``rank``)."""

    import json

    with open(path) as stream:
        ranks = [int(e) for e in json.load(stream)["rank"][str(layer)]]
    return [[e for e in ranks if home_card(e, tp_size) == d] for d in range(tp_size)]


# ---------------------------------------------------------------- the policy (host only)


@dataclass
class Admission:
    layer: int
    expert: int
    slot: int
    victim: int | None  # the evicted expert (None: a free slot)


class _LayerState:
    def __init__(self, layer: int, slots: int, tp_size: int, warm: list[list[int]] | None) -> None:
        self.layer, self.slots, self.tp_size = layer, slots, tp_size
        self.warm = warm
        self.slot_of: dict[int, int] = {}
        self.expert_in = [[-1] * slots for _ in range(tp_size)]  # per card, slot -> expert (-1 free)
        self.last = np.full(ROUTED_EXPERTS, -1e18)
        self.miss_at = np.full(ROUTED_EXPERTS, -1e18)
        self.freq = np.zeros(ROUTED_EXPERTS)
        self.fill_warm()

    def warm_assignment(self) -> dict[int, int]:
        out = {}
        if self.warm is not None:
            for d in range(self.tp_size):
                for slot, e in enumerate(self.warm[d][: self.slots]):
                    out[int(e)] = slot
        return out

    def fill_warm(self) -> None:
        """The warm contents (rank order: slot j holds the card's j-th hottest expert) and their LRU order."""

        self.slot_of = {}
        self.expert_in = [[-1] * self.slots for _ in range(self.tp_size)]
        self.last[:] = -1e18
        for e, slot in self.warm_assignment().items():
            self.slot_of[e] = slot
            self.expert_in[home_card(e, self.tp_size)][slot] = e
            self.last[e] = -1e9 - slot  # the hottest is the most recent

    def cached_mask(self, ex: np.ndarray) -> np.ndarray:
        return np.fromiter((int(e) in self.slot_of for e in ex), dtype=bool, count=len(ex))

    def admit(self, e: int, k: int) -> Admission:
        d = home_card(e, self.tp_size)
        row = self.expert_in[d]
        victim = None
        try:
            slot = row.index(-1)
        except ValueError:
            occupants = np.asarray(row)
            lasts = self.last[occupants]
            victim = int(occupants[lasts == lasts.min()].min())  # the LRU expert; ties: the lowest id (dynsim's)
            slot = row.index(victim)
            del self.slot_of[victim]
            self.last[victim] = -1e18
        row[slot] = e
        self.slot_of[e] = slot
        self.last[e] = k
        return Admission(self.layer, e, slot, victim)

    def row(self) -> np.ndarray:
        return table_row(self.slot_of, self.tp_size)


@dataclass
class PassStats:
    hits: int = 0
    misses: int = 0
    admissions: int = 0
    evictions: int = 0
    upload_ms: float = 0.0


class ExpertCachePolicy:
    """The dynamic cache's decisions, host only (mirrors ``tools/expert_cache_scoping/dynsim.py`` ``run_global``):
    LRU per card per layer, doorkeeper admission (an expert is admitted only if it already missed within ``window``
    passes; 0 admits every miss), one upload credit per card (``budget`` experts per pass, capped at 4 passes' worth)
    spent on the candidates of every layer ranked by their decayed miss frequency, warm start from ranked hot sets.

    Per pass: :meth:`observe` each cached layer's routed ids (the host-routed readback), then :meth:`end_pass` returns
    the admissions that serve the next pass (``frozen``: none)."""

    def __init__(
        self,
        layers: Sequence[int],
        slots: int,
        tp_size: int,
        *,
        budget: float,
        window: int = 8,
        mode: str = "lru",
        warm: dict[int, list[list[int]]] | None = None,
    ) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if not 1 <= slots <= MAX_SLOTS or slots > experts_per_card(tp_size):
            raise ValueError(f"{slots} slots per card: 1..{min(MAX_SLOTS, experts_per_card(tp_size))}")
        self.slots, self.tp_size, self.mode = int(slots), int(tp_size), mode
        self.budget, self.window = float(budget), int(window)
        self.layers = {int(l): _LayerState(int(l), self.slots, self.tp_size, (warm or {}).get(int(l))) for l in layers}
        self.k = 0  # passes ended
        self.credit = [0.0] * self.tp_size
        self.credit_max = 4.0 * max(self.budget, 1.0)
        self._seen: dict[int, np.ndarray] = {}
        self.current = PassStats()
        self.total = PassStats()
        self.passes_with_uploads = 0
        # per cached layer, over the serve: distinct hits, distinct misses (per pass), admissions
        self.layer_counts = {int(l): [0, 0, 0] for l in layers}

    def table(self) -> np.ndarray:
        """The ``[48, 512]`` remap table of the current contents (uncached layers: every expert on its sentinel)."""

        out = np.stack([uncached_row(self.tp_size)] * MOE_LAYERS)
        for layer, state in self.layers.items():
            out[layer] = state.row()
        return out

    def cached(self, layer: int) -> tuple[int, ...]:
        return tuple(sorted(self.layers[layer].slot_of))

    def observe(self, layer: int, ids) -> None:
        """The routed expert ids (any shape) of cached layer ``layer`` in the current pass (one call per layer per
        pass; a second call in the same pass adds to the first)."""

        state = self.layers.get(int(layer))
        if state is None:
            return
        ex = np.unique(np.asarray(ids, dtype=np.int64).reshape(-1))
        previous = self._seen.get(int(layer))
        self._seen[int(layer)] = ex if previous is None else np.union1d(previous, ex)

    def take_seen(self) -> dict[int, np.ndarray]:
        """The observations of the pass so far (handed to :meth:`end_pass`); later observations start the next pass."""

        seen, self._seen = self._seen, {}
        return seen

    def end_pass(self, seen: dict[int, np.ndarray] | None = None) -> list[Admission]:
        """Account the observed pass (``seen``: a :meth:`take_seen` result; None: the observations so far), touch the
        hits, rank the doorkeeper-admitted misses of every layer and spend each card's credit; returns the admissions
        (they serve the next pass). With ``seen`` given it may run on another thread while :meth:`observe` records the
        next pass (it does not touch the observations)."""

        if seen is None:
            seen = self.take_seen()
        k = self.k
        pool: list[list[tuple[float, int, int]]] = [[] for _ in range(self.tp_size)]
        stats = self.current
        for layer, ex in sorted(seen.items()):
            state = self.layers[layer]
            hit = state.cached_mask(ex)
            hits = int(hit.sum())
            stats.hits += hits
            stats.misses += len(ex) - hits
            counts = self.layer_counts[layer]
            counts[0] += hits
            counts[1] += len(ex) - hits
            if self.mode == "frozen":
                continue
            state.last[ex[hit]] = k
            state.freq *= DECAY
            state.freq[ex] += 1.0
            miss = ex[~hit]
            if self.window > 0:
                ok = (k - state.miss_at[miss]) <= self.window
                state.miss_at[miss] = k
                miss = miss[ok]
            for e in miss.tolist():
                pool[home_card(e, self.tp_size)].append((float(state.freq[e]), layer, int(e)))
        admissions: list[Admission] = []
        if self.mode != "frozen":
            for d in range(self.tp_size):
                self.credit[d] = min(self.credit[d] + self.budget, self.credit_max)
                for _, layer, e in sorted(pool[d], reverse=True):
                    if self.credit[d] < 1.0:
                        break
                    admissions.append(self.layers[layer].admit(e, k))
                    self.layer_counts[layer][2] += 1
                    self.credit[d] -= 1.0
        stats.admissions += len(admissions)
        stats.evictions += sum(a.victim is not None for a in admissions)
        self.k += 1
        return admissions

    def reset_to_warm(self) -> list[Admission]:
        """``reset`` mode at a request start: the warm contents back, with the decayed frequencies, the doorkeeper's
        miss history and the upload credit cleared too, so a request's decisions depend only on its own traffic (the
        same request replays bitwise; dynsim's reset kept the history). Returns the slots whose expert changes (to
        re-upload)."""

        changes = []
        self.credit = [0.0] * self.tp_size
        for layer, state in self.layers.items():
            before = dict(state.slot_of)
            state.fill_warm()
            state.freq[:] = 0.0
            state.miss_at[:] = -1e18
            for e, slot in state.slot_of.items():
                if before.get(e) != slot:
                    changes.append(Admission(layer, e, slot, None))
        return changes

    def layer_summary(self) -> dict[str, dict[str, float]]:
        """Per cached layer since the start: distinct hits and misses (summed over passes), admissions, hit rate."""

        return {
            str(layer): {"hits": h, "misses": m, "admissions": a, "hit": round(h / max(1, h + m), 4)}
            for layer, (h, m, a) in sorted(self.layer_counts.items())
        }

    def close_pass_stats(self) -> PassStats:
        stats, self.current = self.current, PassStats()
        for name in ("hits", "misses", "admissions", "evictions", "upload_ms"):
            setattr(self.total, name, getattr(self.total, name) + getattr(stats, name))
        return stats


# ---------------------------------------------------------------- upload path


@dataclass
class _StagedTensor:
    name: str
    run: int  # bytes of one expert's run in one bank
    host: Any  # the multi-device host tensor (one expert wide: the slot layout)
    views: list  # per device, a writable uint8 view of its host shard
    device: Any  # the device staging tensor


class ExpertStager:
    """Uploads single experts into cache weight slots. ``staged`` staging positions, each a one-expert-wide weight
    tensor pair (w0_w1, w2) with a persistent host twin: :meth:`stage` copies expert bank runs from the pair cache into
    the host twins (position ``j`` of card ``d``: the ``j``-th expert homed on ``d``), :meth:`write` writes the first
    ``count`` positions whole (``copy_host_to_device_tensor`` on ``cq_id``; a mesh write covers every card, so cards
    with fewer experts carry an unused position), and :meth:`copy` moves each staged expert into its slot with
    ``fused.expert_cache.slot_copy_groups`` (DRAM to DRAM, one mesh program on queue 0). ttnn has no partial DRAM
    write. The reads use ``preadv`` on the cache files (no mmap page faults) on a small thread pool."""

    def __init__(self, mesh_device, cache, *, staged: int = 8, threads: int = 4) -> None:
        import ttnn

        from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import (
            _stamp_expert_sharded,
            _writable_bytes,
            expert_run_bytes,
            expert_slot_shapes,
            expert_weight_memory_configs,
            live_ring_size,
        )

        self.mesh_device = mesh_device
        self.cache = cache
        self.staged = int(staged)
        self.tp_size = int(mesh_device.shape[1])
        self.ring = live_ring_size(mesh_device)
        runs = expert_run_bytes(ring_size=self.ring)
        shapes = expert_slot_shapes(ring_size=self.ring, experts=1)
        configs = expert_weight_memory_configs(mesh_device, 1)
        self._records: dict[int, Any] = {}
        self._sources: dict[tuple[int, str], Any] = {}
        self.positions: list[dict[str, _StagedTensor]] = []
        for _ in range(self.staged):
            position = {}
            for name, config in (("w0_w1", configs.w0_w1), ("w2", configs.w2)):
                shards = [
                    ttnn.from_torch(
                        torch.zeros(shapes[name], dtype=torch.bfloat16), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT
                    )
                    for _ in range(self.tp_size)
                ]
                host = ttnn.from_host_shards(shards, ttnn.MeshShape(1, self.tp_size))
                views = [
                    _writable_bytes(np.from_dlpack(host.host_buffer().get_shard(ttnn.MeshCoordinate(0, d))))
                    for d in range(self.tp_size)
                ]
                if any(v.numel() != self.ring * runs[name] for v in views):
                    raise RuntimeError(f"staging host tensor {name}: unexpected size")
                device = ttnn.allocate_tensor_on_device(
                    ttnn.Shape(list(shapes[name])), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, mesh_device, config
                )
                _stamp_expert_sharded(device, mesh_device)
                position[name] = _StagedTensor(name, runs[name], host, views, device)
            self.positions.append(position)
        self._memoryviews = [
            {name: [memoryview(v.numpy()) for v in t.views] for name, t in position.items()} for position in self.positions
        ]
        self._pool = None
        self.copier = None
        if threads > 1:
            from concurrent.futures import ThreadPoolExecutor

            self._pool = ThreadPoolExecutor(threads, thread_name_prefix="q38-expert-stage")

    def _source(self, layer: int, name: str) -> tuple[int, int]:
        """(file descriptor, data offset) of the pair cache's ``name`` file of flat MoE layer ``layer``."""

        import os

        from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import moe_layer_key

        key = (layer, name)
        src = self._sources.get(key)
        if src is None:
            namespace, index = moe_layer_key(layer)
            record = self._records.get(layer)
            if record is None:
                record = self._records[layer] = self.cache.verify_layer(namespace, index)
            path = self.cache.tensor_path(namespace, index, name)
            src = self._sources[key] = (os.open(path, os.O_RDONLY), int(record.files[name]["data_offset"]))
        return src

    def _read_expert(self, d: int, j: int, layer: int, expert: int) -> None:
        import os

        from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import expert_byte_runs

        for name, tensor in self.positions[j].items():
            fd, offset = self._source(int(layer), name)
            run, view = tensor.run, self._memoryviews[j][name][d]
            spans = expert_byte_runs(
                int(expert), ring_size=self.ring, data_offset=offset, name=name, shard_experts=self.cache.shard_experts
            )
            for bank, (start, size) in enumerate(spans):
                got = os.preadv(fd, [view[bank * run : bank * run + size]], start)
                if got != size:
                    raise OSError(f"expert cache stage: short read of layer {layer} expert {expert} {name}")

    def stage(self, items: Sequence[tuple[int, int, int]]) -> list[list[tuple[int, int, int]]]:
        """``items``: ``(layer, expert, slot)``. Read each expert's bank runs from the pair cache files (``preadv``,
        on ``threads`` threads) into a staging position (card ``d``'s ``j``-th item at position ``j``); returns per card
        ``(position, layer, slot)``. The caller writes ``max(len(pairs))`` positions."""

        pairs: list[list[tuple[int, int, int]]] = [[] for _ in range(self.tp_size)]
        jobs = []
        for layer, expert, slot in items:
            d = home_card(expert, self.tp_size)
            j = len(pairs[d])
            if j >= self.staged:
                raise ValueError(f"card {d}: more than {self.staged} experts staged")
            pairs[d].append((j, int(layer), int(slot)))
            jobs.append((d, j, int(layer), int(expert)))
        if self._pool is None or len(jobs) < 2:
            for job in jobs:
                self._read_expert(*job)
        else:
            list(self._pool.map(lambda job: self._read_expert(*job), jobs))
        return pairs

    def write(self, count: int, cq_id: int = 0) -> None:
        """Write the first ``count`` staging positions to the devices on ``cq_id``."""

        import ttnn

        for position in self.positions[:count]:
            for tensor in position.values():
                ttnn.copy_host_to_device_tensor(tensor.host, tensor.device, cq_id=cq_id)

    def copy(self, slots: dict, pairs_by_device: Sequence[Sequence[tuple[int, int, int]]]) -> None:
        """Staging position ``j`` -> slot ``s`` of layer ``l``'s slot tensors for each card's ``(j, l, s)``, one mesh
        program on queue 0. ``slots``: layer -> ``(w0_w1, w2)`` slot tensors."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import expert_cache as kernels

        layers = sorted({l for pairs in pairs_by_device for _, l, _ in pairs})
        if not layers:
            return
        if self.copier is not None:
            self.copier.copy(
                [
                    [[(j, 0, slots[l][n], s) for j, l, s in pairs] for pairs in pairs_by_device]
                    for n in range(2)
                ]
            )
            return
        index = {layer: k for k, layer in enumerate(layers)}
        groups = []
        for n, name in enumerate(("w0_w1", "w2")):
            sources = [position[name].device for position in self.positions]
            targets = [slots[layer][n] for layer in layers]
            per_card = [[(j, 0, index[l], s) for j, l, s in pairs] for pairs in pairs_by_device]
            groups.append((sources, targets, per_card))
        kernels.slot_copy_groups(groups)

    def attach(self, w0_w1, w2) -> None:
        """Use a fixed-program :class:`fused.expert_cache.SlotCopier` (work list on device) for :meth:`copy`, built
        for slot tensors of the spec of ``w0_w1`` / ``w2`` (every slot tensor copied into must share it)."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import expert_cache as kernels

        sources = [[position[name].device for position in self.positions] for name in ("w0_w1", "w2")]
        self.copier = kernels.SlotCopier(self.mesh_device, [(sources[0], w0_w1), (sources[1], w2)])

    def close(self) -> None:
        import ttnn

        import os

        if self.copier is not None:
            self.copier.close()
            self.copier = None
        for position in self.positions:
            for tensor in position.values():
                ttnn.deallocate(tensor.device)
        self.positions = []
        for fd, _ in self._sources.values():
            os.close(fd)
        self._sources = {}
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None


# ---------------------------------------------------------------- the device-side cache


FILL_THREADS = 8  # SU2: warm fill gather threads (preadv of the bank runs; each writes its own byte ranges)


def gather_slot_hosts(mesh_device, cache, layer: int, per_card: Sequence[Sequence[int]], width: int, *, pool=None):
    """The warm fill's host tensors ``{"w0_w1", "w2"}``: per name one ``(1, TP)`` mesh host tensor of a ``width``-expert
    weight slot per card, slot ``j`` of card ``d`` holding ``per_card[d][j]``'s bank runs (read from the pair cache with
    ``preadv``, on ``pool`` when given), the rest zero. Each job writes its own byte ranges, so the bytes do not depend
    on the thread order (SU2: the same bytes as the per-slice copies into ``from_torch(zeros)`` it replaces)."""

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import (
        _writable_bytes,
        expert_byte_runs,
        expert_run_bytes,
        expert_slot_shapes,
        live_ring_size,
        moe_layer_key,
    )

    tp_size = int(mesh_device.shape[1])
    ring = live_ring_size(mesh_device)
    runs = expert_run_bytes(ring_size=ring)
    namespace, index = moe_layer_key(layer)
    record = cache.verify_layer(namespace, index)
    shapes = expert_slot_shapes(ring_size=ring, experts=width)
    for d in range(tp_size):
        if len(per_card[d]) > width:
            raise ValueError(f"layer {layer} card {d}: {len(per_card[d])} experts for {width} slots")
        for expert in per_card[d]:
            if home_card(expert, tp_size) != d:
                raise ValueError(f"expert {expert} is not homed on card {d}")
    def read(job) -> None:
        fd, view, bank, run, bank_spans = job
        for local, (start, size) in enumerate(bank_spans):
            at = (bank * width + local) * run
            if os.preadv(fd, [view[at : at + size]], start) != size:
                raise OSError(f"expert cache warm fill: short read of layer {layer} bank {bank} slot {local}")
        # the free slots stay zero whatever the allocator gave
        free = (bank * width + len(bank_spans)) * run
        view[free : (bank + 1) * width * run] = bytes((bank + 1) * width * run - free)

    hosts, fds, pending = {}, [], []
    try:
        for name in ("w0_w1", "w2"):
            # value-initialised (zero) shards, one per mesh coordinate, no BF4 conversion of a zero tensor; the next
            # name's allocation runs while the pool reads this one's runs
            host = ttnn.allocate_tensor_on_host(
                ttnn.Shape(list(shapes[name])), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, mesh_device
            )
            hosts[name] = host
            run = runs[name]
            fd = os.open(cache.tensor_path(namespace, index, name), os.O_RDONLY)
            fds.append(fd)
            offset = int(record.files[name]["data_offset"])
            jobs = []
            for d in range(tp_size):
                view = _writable_bytes(np.from_dlpack(host.host_buffer().get_shard(ttnn.MeshCoordinate(0, d))))
                if view.numel() != ring * width * run:
                    raise RuntimeError(f"warm fill host tensor {name}: {view.numel()} bytes, expected {ring * width * run}")
                spans = [
                    expert_byte_runs(
                        int(expert), ring_size=ring, data_offset=offset, name=name, shard_experts=cache.shard_experts
                    )
                    for expert in per_card[d]
                ]
                for bank in range(ring):
                    jobs.append((fd, memoryview(view.numpy()), bank, run, [s[bank] for s in spans]))
            if pool is None:
                for job in jobs:
                    read(job)
            else:
                pending += [pool.submit(read, job) for job in jobs]
        for future in pending:
            future.result()
    finally:
        for future in pending:
            future.cancel()
        for future in pending:
            if not future.cancelled():
                future.exception()  # wait: no read may outlive its file descriptor
        for fd in fds:
            os.close(fd)
    return hosts


def upload_slot_tensors(mesh_device, cache, layer: int, per_card: Sequence[Sequence[int]], width: int, *, pool=None):
    """``(w0_w1, w2)`` weight slots of ``width`` experts per card for flat MoE layer ``layer``, slot ``j`` of card
    ``d`` holding ``per_card[d][j]`` (the rest zero), uploaded whole from the pair cache (the warm start). The host
    bytes come from :func:`gather_slot_hosts` (on ``pool`` when given)."""

    import ttnn

    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import (
        _stamp_expert_sharded,
        expert_slot_shapes,
        expert_weight_memory_configs,
        live_ring_size,
    )

    shapes = expert_slot_shapes(ring_size=live_ring_size(mesh_device), experts=width)
    configs = expert_weight_memory_configs(mesh_device, width)
    hosts = gather_slot_hosts(mesh_device, cache, layer, per_card, width, pool=pool)
    out = []
    for name, config in (("w0_w1", configs.w0_w1), ("w2", configs.w2)):
        device_tensor = ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(shapes[name])), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, mesh_device, config
        )
        _stamp_expert_sharded(device_tensor, mesh_device)
        ttnn.copy_host_to_device_tensor(hosts[name], device_tensor)
        _stamp_expert_sharded(device_tensor, mesh_device)
        out.append(device_tensor)
    return tuple(out)


@dataclass
class _Due:
    """A closed pass's observations, not yet decided (``tail`` stage: decided at the pass tail or the boundary)."""

    seen: dict


@dataclass
class _Plan:
    """A decided pass: the policy already holds the new contents; the device slots, the table and the CPU masks do not
    until the boundary. ``pairs``: the first batch staged in the host twins; ``table``: the next remap table and
    ``cached``: each changed layer's cached experts (prepared off the boundary); ``written``: the event on the tail
    queue after the first batch's staging write (the pass tail), which queue 0 waits for before touching the staging
    positions."""

    admissions: list
    batches: list
    pairs: list | None = None
    table: np.ndarray | None = None
    cached: dict | None = None
    written: Any = None


class Qwen38ExpertCache:
    """M5 C2: the dynamic expert cache of the hybrid TP1 / TP2 model (behind ``QWEN38_EXPERT_CACHE``, default off).

    Device state: per cached layer a ``(w0_w1, w2)`` weight slot of ``K`` experts per card with the static virtual
    mapping and ``moe_post`` owner rows (virtual ``d * 256 + [0, K)``), and one remap table ``[48, 512]`` uint16
    (replicated, DRAM) the traced passes read through ``fused.expert_cache.remap``. Host state: the policy and the CPU
    MoE's per-layer masks (the cached experts the CPU skips).

    The pass protocol (the segment replayer's pass hook, :meth:`boundary`, before each decode pass is enqueued; the
    host-routed cut's :meth:`observe` during it):
    1. the previous pass's observations go to the policy, which returns admissions (LRU victims included);
    2. blocking uploads, all on queue 0 behind the previous pass's segments: the experts' runs are staged, written
       and copied into their slots (a victim's slot is overwritten only after every enqueued pass that could read it),
       then the new table is written;
    3. in the same host step the CPU masks of the changed layers switch to the new contents.
    M5 C6 moves what nothing else reads off the boundary (``STAGES``): step 1, the staging and the staging write of
    the first batch run between the pass's last cached cut and its readback (the driver's :meth:`pass_tail`, under the
    device's remaining work; the write on the replayer's read queue: only the cache's own staging positions change).
    The visible switch (slot copies, table, masks) stays at the boundary: a prefill chunk between two decode passes (a
    new prompt, the other lane's) still reads the old contents, as before.

    So every pass sees one table version on the device and the same version in the CPU masks; a slot is never read
    while it is written (queue order). Prefill chunk traces read the same table and are no boundary: the cache does
    not change while a prompt is prefilled (``boundary`` skips traces labelled prefill)."""

    tail_cq: int | None = None  # M5 C6: the queue of the pass tail's staging write (hybrid.attach_replayer: the read queue)
    _copied = None  # the queue-0 event after the last slot copy out of the staging positions (the tail write waits)
    stage = "tail"

    def __init__(self, mesh_device, mesh_contract, cache, cpu, layers: Sequence[int], config: ExpertCacheConfig) -> None:
        import ttnn

        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import MESH_SHAPE, TensorPlacement
        from models.demos.blackhole.qwen38_flash_next.ttnn.moe import (
            Qwen38ExpertCacheSlot,
            expert_cache_mapping,
            expert_cache_owner_rows,
            replicate_tensor_2d_mesh_mapper,
        )

        self.mesh_device = mesh_device
        self.config = config
        self.cpu = cpu
        self.tp_size = int(mesh_device.shape[1])
        self.layers = tuple(sorted(int(l) for l in layers))
        warm = None
        if config.warm:
            warm = {l: warm_ranks(config.warm, l, self.tp_size) for l in self.layers}
        self.policy = ExpertCachePolicy(
            self.layers,
            config.slots,
            self.tp_size,
            budget=config.budget_experts,
            window=config.window,
            mode=config.mode,
            warm=warm,
        )
        self.stager = ExpertStager(mesh_device, cache, staged=config.staged)
        self._table_np = self.policy.table()
        self._table_host = ttnn.from_torch(
            torch.from_numpy(self._table_np.astype(np.int32)),
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
        )
        self.table = ttnn.from_torch(
            torch.from_numpy(self._table_np.astype(np.int32)),
            dtype=ttnn.uint16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
        )
        virtual = virtual_cached_ids(config.slots, self.tp_size)
        self.slots: dict[int, Any] = {}
        self._owned: list[Any] = [self.table]
        self.debug: dict[int, Any] = {}
        from concurrent.futures import ThreadPoolExecutor

        fill_pool = ThreadPoolExecutor(FILL_THREADS, thread_name_prefix="q38-expert-fill")
        for layer in self.layers:
            state = self.policy.layers[layer]
            per_card = [[-1] * 0 for _ in range(self.tp_size)]
            for d in range(self.tp_size):
                row = state.expert_in[d]
                used = [e for e in row if e >= 0]
                if used != row[: len(used)]:
                    raise RuntimeError("the warm contents must fill the first slots")
                per_card[d] = used
            w0_w1, w2 = upload_slot_tensors(mesh_device, cache, layer, per_card, config.slots, pool=fill_pool)
            mapping = ttnn.from_torch(
                expert_cache_mapping(virtual, self.tp_size),
                device=mesh_device,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                dtype=ttnn.uint16,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
            )
            owner = ttnn.from_torch(
                expert_cache_owner_rows(virtual, self.tp_size),
                device=mesh_device,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                dtype=ttnn.uint16,
                memory_config=ttnn.DRAM_MEMORY_CONFIG,
                mesh_mapper=ttnn.ShardTensor2dMesh(mesh_device, mesh_shape=MESH_SHAPE, dims=(None, 0)),
            )
            mesh_contract.validate_tensor(owner, placement=TensorPlacement.EXPERT_SHARDED, shard_dim=0)
            debug = None
            if config.assert_mode:
                debug = ttnn.from_torch(
                    torch.zeros((1, 32, 10), dtype=torch.int32),
                    dtype=ttnn.uint16,
                    layout=ttnn.ROW_MAJOR_LAYOUT,
                    device=mesh_device,
                    memory_config=ttnn.DRAM_MEMORY_CONFIG,
                    mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
                )
                self.debug[layer] = debug
                self._owned.append(debug)
            self._owned += [w0_w1, w2, mapping, owner]
            self.slots[layer] = Qwen38ExpertCacheSlot(
                layer=layer,
                experts=config.slots,
                w0_w1=w0_w1,
                w2=w2,
                mapping=mapping,
                cached=virtual,
                owner=owner,
                table=self.table,
                debug=debug,
            )
        fill_pool.shutdown()
        self._masks: dict[int, frozenset] = {}
        for layer in self.layers:
            self._set_mask(layer)
        if config.copy == "list":
            first = self.slots[self.layers[0]]
            self.stager.attach(first.w0_w1, first.w2)
        self._warm_copy_program()
        # the pass the host is in and the table version its device remap reads (assert mode: what the device saw)
        self._pass_rows: dict[int, np.ndarray] = {}
        self._pending_reset = False
        self._prefilling = False  # a prompt's prefill started after the last decode pass (note_prompt)
        self._observed: set[int] = set()
        self._plan = None  # None | _Due | a Future of a _Plan (the plan thread) | _Plan
        self.stage = config.stage
        self._last_layer = max(self.layers)
        self._stage_trace = os.environ.get(STAGE_TRACE_ENV) or None
        # boundary host ms per log window, and the pass tail's ("tail": the decision wait, staging and write there)
        self._parts_ms = dict.fromkeys(("stage", "write", "copy", "table", "masks", "tail"), 0.0)
        from concurrent.futures import ThreadPoolExecutor

        self._background = ThreadPoolExecutor(1, thread_name_prefix="q38-expert-plan")
        self.passes = 0
        self.prefill_chunks = 0
        self.policy_ms = 0.0
        self.closed = False
        self._log_window = PassStats()
        self._log_passes = 0
        self._log_lines = 0
        self.assert_checks = 0
        self.upload_checks = 0

    # -- setup helpers

    def _warm_copy_program(self) -> None:
        """Compile the slot copy program now (program-cache misses are forbidden once the chain is warm): one copy of
        an expert into its own warm slot (bitwise a no-op), or into an empty slot."""

        import ttnn

        layer = self.layers[0]
        state = self.policy.layers[layer]
        items = []
        for d in range(self.tp_size):
            row = state.expert_in[d]
            slot = 0
            expert = row[0] if row[0] >= 0 else d * experts_per_card(self.tp_size)
            items.append((layer, expert, slot))
        pairs = self.stager.stage(items)
        self.stager.write(max(len(p) for p in pairs), cq_id=0)
        self.stager.copy({layer: (self.slots[layer].w0_w1, self.slots[layer].w2)}, pairs)
        if self.config.assert_mode:
            self.upload_checks = 0
            self._check_uploads(items[:1])  # compiles the read-back copy too (and checks the warm slot 0)
        ttnn.synchronize_device(self.mesh_device)

    # -- the per-pass protocol

    def slot(self, layer: int):
        return self.slots.get(int(layer))

    def observe(self, layer: int, ids) -> None:
        """A host-routed cut's routed ids (original ids) of ``layer`` in the current pass (before its CPU kernel); see
        :meth:`routed_done` for the early decision."""

        layer = int(layer)
        if layer not in self.slots:
            return
        ids = np.asarray(ids)
        self.policy.observe(layer, ids)
        if self.config.assert_mode:
            self._pass_rows[layer] = ids.reshape(-1, 10).astype(np.int64)
        self._observed.add(layer)

    def routed_done(self, layer: int) -> None:
        """The host-routed call of ``layer`` returned (its CPU kernel is done). The pass's last cached layer (layer
        order) closes the pass: its observations are taken now (later ones are the next pass's) and decided off the
        cut (``early``: the plan thread starts at once; ``tail``: :meth:`pass_tail` or the boundary decides them). A
        set-complete rule would drift by a layer for good once a pass observes a partial set (e.g. a prefill chunk's
        rows, which the boundary does not close)."""

        if self.stage == "boundary" or self._plan is not None or int(layer) != self._last_layer or not self._observed:
            return
        import time

        seen = self.policy.take_seen()
        self._observed = set()
        if self.stage == "early":
            self._plan = self._background.submit(self._prepare, seen, time.perf_counter_ns())
        else:
            self._plan = _Due(seen)

    def note_prefill(self) -> None:
        self.prefill_chunks += 1

    def note_prompt(self) -> None:
        """A prompt's prefill starts (the chain's prefill runner, any route, or a traced prefill chunk; repeated calls
        until the next decode pass are the same prompt). ``reset`` mode: the reset is due before anything reads the
        cache again -- the prompt's first traced chunk, else (a streamed prefill does not read it) its first decode
        pass."""

        if not self._prefilling:
            self._prefilling = True
            if self.config.mode == "reset":
                self._pending_reset = True

    def _prepare(self, seen: dict, submitted: int = 0, *, stage: bool = True) -> _Plan:
        """Decide a closed pass (``seen``: its observations): the admissions and their upload batches; off the boundary
        (``stage``) also the next table, the changed layers' cached sets and the first batch staged into the host twins. Reads and writes
        only the policy and the host twins, so it runs on the plan thread while the pass thread goes on (nothing else
        touches them before :meth:`_resolve`)."""

        import time

        started = time.perf_counter()
        admissions = self.policy.end_pass(seen)
        batches = self._batches(admissions)
        self.policy_ms += (time.perf_counter() - started) * 1e3
        plan = _Plan(admissions, batches)
        if stage and admissions:  # off the boundary: what the switch needs, ready
            table = self._table_np.copy()
            for a in admissions:
                row = table[a.layer]
                if a.victim is not None:
                    row[a.victim] = sentinel_id(home_card(a.victim, self.tp_size))
                row[a.expert] = virtual_id(home_card(a.expert, self.tp_size), a.slot)
            plan.table = table
            plan.cached = {layer: self.policy.cached(layer) for layer in sorted({a.layer for a in admissions})}
        if stage and batches:
            plan.pairs = self._stage_traced(batches[0], submitted)
        return plan

    def _resolve(self) -> _Plan | None:
        """The pending plan, decided (``tail``: here, on the calling thread) or waited for (``early``)."""

        plan = self._plan
        if plan is None or isinstance(plan, _Plan):
            return plan
        if isinstance(plan, _Due):
            plan = self._prepare(plan.seen)
        else:
            plan = plan.result()
        self._plan = plan
        return plan

    def pass_tail(self) -> None:
        """M5 C6: a decode pass's last device work is enqueued and its final readback comes next (the pass driver's
        call, through the replayer's ``tail_hooks``). The pending decision is resolved and the first upload batch's
        staging write goes out on ``tail_cq`` (the replayer's read queue), under the device's remaining work. Only the
        cache's staging positions change: queue 0 waits for the write before it copies them (the boundary), and the
        write waits for the last copy out of them (``_copied``). Nothing when no tail queue is known (then the
        boundary writes on queue 0, as before), in ``boundary`` stage, or with a reset due (the boundary rebuilds)."""

        if self.closed or self._plan is None or self.stage == "boundary" or self._pending_reset:
            return
        import time

        import ttnn

        started = time.perf_counter()
        plan = self._resolve()
        if plan.batches and plan.written is None and self.tail_cq is not None:
            if plan.pairs is None:
                plan.pairs = self._stage_traced(plan.batches[0])
            if self._copied is not None:
                ttnn.wait_for_event(self.tail_cq, self._copied)
            self.stager.write(max(len(p) for p in plan.pairs), cq_id=self.tail_cq)
            plan.written = ttnn.record_event(self.mesh_device, cq_id=self.tail_cq)
        self._parts_ms["tail"] += (time.perf_counter() - started) * 1e3

    def _stage_traced(self, items, submitted: int = 0):
        """:meth:`ExpertStager.stage`; with ``QWEN38_EXPERT_CACHE_STAGE_TRACE=<file>`` each call appends ``start_ns
        end_ns experts submit_ns`` (perf_counter_ns, the cut trace's clock) to the file."""

        import time

        started = time.perf_counter_ns()
        pairs = self.stager.stage(items)
        if self._stage_trace:
            with open(self._stage_trace, "a") as f:
                f.write(f"{started} {time.perf_counter_ns()} {len(items)} {submitted}\n")
        return pairs

    def _batches(self, admissions: list[Admission]) -> list[list[tuple[int, int, int]]]:
        """The upload items ``(layer, expert, slot)`` in batches of at most ``staged`` per card; the last admission of
        a (layer, card, slot) wins and an expert admitted then evicted in the same decision is skipped."""

        final: dict[tuple[int, int, int], int] = {}
        for a in admissions:
            final[(a.layer, home_card(a.expert, self.tp_size), a.slot)] = a.expert
        items = [
            (layer, expert, slot)
            for (layer, _, slot), expert in final.items()
            if self.policy.layers[layer].slot_of.get(expert) == slot
        ]
        staged = self.stager.staged
        by_card: list[list[tuple[int, int, int]]] = [[] for _ in range(self.tp_size)]
        for item in items:
            by_card[home_card(item[1], self.tp_size)].append(item)
        count = max((len(b) + staged - 1) // staged for b in by_card) if items else 0
        return [[item for b in by_card for item in b[i * staged : (i + 1) * staged]] for i in range(count)]

    def boundary(self, trace=None) -> None:
        """Before a decode pass is enqueued (no host-routed cut outstanding). Before a prefill chunk it only counts
        the chunk, except when a ``reset`` is due (:meth:`note_prompt`): it is applied there, so the prompt's own
        prefill already reads the warm contents."""

        import time

        if self.closed:
            return
        if trace is not None and "prefill" in str(getattr(trace, "label", "")):
            self.note_prefill()
            self.note_prompt()
            if not self._pending_reset:
                return
        else:
            self._prefilling = False
        if self.config.assert_mode and self._pass_rows:
            self._check_device_view()
        started = time.perf_counter()
        if self._plan is None:
            self._plan = self._prepare(self.policy.take_seen(), stage=False)
        plan = self._resolve()
        self._plan = None
        stats = self.policy.current
        admissions, full = plan.admissions, False
        if self._pending_reset:
            extra = self.policy.reset_to_warm()
            admissions = admissions + extra
            # the prepared batch, table and sets are stale; a staging write still in flight is waited for
            plan = _Plan(admissions, self._batches(admissions), written=plan.written)
            self._pending_reset = False
            full = True
        if admissions:
            self._apply(admissions, plan.batches, plan, full=full)
            stats.upload_ms += (time.perf_counter() - started) * 1e3
            self.policy.passes_with_uploads += 1
        closed = self.policy.close_pass_stats()
        self.passes += 1
        self._log(closed)

    def _apply(self, admissions: list[Admission], batches=None, prepared: _Plan | None = None, *, full: bool = False) -> None:
        """Upload the admitted experts into their slots and switch the table and the CPU masks (blocking, queue 0).
        ``prepared``: what :meth:`_prepare` / :meth:`pass_tail` already did (the first batch staged, maybe written on
        the tail queue; the next table and cached sets). The table rows change incrementally (admissions in order: the
        victim back to its sentinel, the expert to its slot); ``full`` (a reset: experts leave without being victims)
        rebuilds the changed layers' rows."""

        import time

        import ttnn

        clock, parts = time.perf_counter, self._parts_ms
        if batches is None:
            batches = self._batches(admissions)
        written = None if prepared is None else prepared.written
        if written is not None:
            ttnn.wait_for_event(0, written)  # the tail's staging write lands before queue 0 reads or rewrites a position
        staged = None if prepared is None else prepared.pairs
        for i, chunk in enumerate(batches):
            t0 = clock()
            pairs = staged if i == 0 and staged is not None else self.stager.stage(chunk)
            t1 = clock()
            if not (i == 0 and staged is not None and written is not None):
                self.stager.write(max(len(p) for p in pairs), cq_id=0)
            t2 = clock()
            self.stager.copy({l: (self.slots[l].w0_w1, self.slots[l].w2) for l in {i[0] for i in chunk}}, pairs)
            t3 = clock()
            parts["stage"] += (t1 - t0) * 1e3
            parts["write"] += (t2 - t1) * 1e3
            parts["copy"] += (t3 - t2) * 1e3
            if self.config.assert_mode:
                self._check_uploads(chunk)
        if self.tail_cq is not None and self.stage != "boundary":
            self._copied = ttnn.record_event(self.mesh_device, cq_id=0)  # the positions are free once this completes
        t0 = clock()
        changed = sorted({a.layer for a in admissions})
        cached = None if full or prepared is None else prepared.cached
        if full:
            for layer in changed:
                self._table_np[layer] = self.policy.layers[layer].row()
        elif prepared is not None and prepared.table is not None:
            self._table_np = prepared.table
        else:
            for a in admissions:
                row = self._table_np[a.layer]
                if a.victim is not None:
                    row[a.victim] = sentinel_id(home_card(a.victim, self.tp_size))
                row[a.expert] = virtual_id(home_card(a.expert, self.tp_size), a.slot)
        if self.config.assert_mode and not np.array_equal(self._table_np, self.policy.table()):
            raise RuntimeError("expert cache: the incremental table differs from the policy's contents")
        t1 = clock()
        self._write_table()
        t2 = clock()
        for layer in changed:
            self._set_mask(layer, None if cached is None else cached.get(layer))
        parts["table"] += (t2 - t0) * 1e3
        parts["masks"] += (clock() - t2) * 1e3

    def _set_mask(self, layer: int, cached: tuple[int, ...] | None = None) -> None:
        if cached is None:
            cached = self.policy.cached(layer)
        self._masks[layer] = frozenset(cached)
        if self.cpu is not None:
            self.cpu.set_layer_mask(layer, cached)

    def _write_table(self) -> None:
        import ttnn

        from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import _writable_bytes

        for d in range(self.tp_size):
            view = _writable_bytes(np.from_dlpack(self._table_host.host_buffer().get_shard(ttnn.MeshCoordinate(0, d))))
            view.view(torch.int16)[:] = torch.from_numpy(self._table_np.astype(np.int16).reshape(-1))
        ttnn.copy_host_to_device_tensor(self._table_host, self.table, cq_id=0)

    # -- assert mode

    def _check_device_view(self) -> None:
        """The pass just run: each observed layer's device remap (its debug copy) must equal the host's table applied
        to the original ids, and its hits the host's hits."""

        import ttnn

        table = self._table_np
        for layer, ids in self._pass_rows.items():
            rows = ids.shape[0]
            device = ttnn.to_torch(ttnn.get_device_tensors(self.debug[layer])[0]).reshape(-1, 10)[:rows].to(torch.int64) & 0xFFFF
            expected = torch.from_numpy(table[layer].astype(np.int64)[ids])
            if not torch.equal(device, expected):
                bad = int((device != expected).sum())
                raise RuntimeError(
                    f"expert cache assert: layer {layer} pass {self.passes}: the device remap differs from the host's "
                    f"table in {bad} of {device.numel()} entries"
                )
            for other in ttnn.get_device_tensors(self.debug[layer])[1:]:
                if not torch.equal(ttnn.to_torch(other).reshape(-1, 10)[:rows].to(torch.int64) & 0xFFFF, device):
                    raise RuntimeError(f"expert cache assert: layer {layer}: the cards' remaps differ")
            device_hits = int(((device % CARD_SPAN) != SENTINEL_SLOT).sum())
            host_hits = int(sum(int(e) in self._masks[layer] for e in ids.reshape(-1)))  # what the CPU skipped
            if device_hits != host_hits:
                raise RuntimeError(f"expert cache assert: layer {layer}: device hits {device_hits} vs host {host_hits}")
            self.assert_checks += 1
        self._pass_rows = {}

    def _check_uploads(self, chunk) -> None:
        """Read one uploaded slot back (slot -> staging position 0 with the copy kernel, then to the host) and compare
        it with the pair cache's bytes of the expert."""

        import ttnn

        from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import _writable_bytes, expert_byte_runs
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import expert_cache as kernels

        layer, expert, slot = chunk[self.upload_checks % len(chunk)]
        d = home_card(expert, self.tp_size)
        position = self.stager.positions[0]
        for k, name in enumerate(("w0_w1", "w2")):
            target = position[name].device
            pairs = [[] for _ in range(self.tp_size)]
            pairs[d] = [(0, slot, 0, 0)]
            source = self.slots[layer].w0_w1 if k == 0 else self.slots[layer].w2
            kernels.slot_copy_groups([([source], [target], pairs)], cores_per_group=kernels.COPY_CORES_PER_GROUP)
            host = ttnn.from_device(target)
            got = _writable_bytes(np.from_dlpack(host.host_buffer().get_shard(ttnn.MeshCoordinate(0, d))))
            fd, offset = self.stager._source(layer, name)
            import os

            run = position[name].run
            for bank, (start, size) in enumerate(
                expert_byte_runs(expert, ring_size=self.stager.ring, data_offset=offset, name=name, shard_experts=self.stager.cache.shard_experts)
            ):
                want = os.pread(fd, size, start)
                if bytes(got[bank * run : bank * run + size].numpy().tobytes()) != want:
                    raise RuntimeError(f"expert cache assert: layer {layer} expert {expert} slot {slot} {name} bank {bank}")
        self.upload_checks += 1

    # -- reporting

    def _log(self, stats: PassStats) -> None:
        w = self._log_window
        for name in ("hits", "misses", "admissions", "evictions", "upload_ms"):
            setattr(w, name, getattr(w, name) + getattr(stats, name))
        self._log_passes += 1
        if self._log_passes >= LOG_EVERY:
            from loguru import logger

            n = self._log_passes
            seen = max(1, w.hits + w.misses)
            logger.info(
                f"expert cache: {n} passes: per pass hits {w.hits / n:.1f} misses {w.misses / n:.1f} "
                f"(hit {w.hits / seen:.3f}) admissions {w.admissions / n:.2f} evictions {w.evictions / n:.2f} "
                f"upload {w.upload_ms / n:.3f} ms ("
                + " ".join(f"{k} {v / n:.3f}" for k, v in self._parts_ms.items())
                + f"); total passes {self.passes} prefill chunks {self.prefill_chunks}"
            )
            self._log_window, self._log_passes = PassStats(), 0
            self._parts_ms = dict.fromkeys(self._parts_ms, 0.0)
            self._log_lines += 1
            if self._log_lines % LAYER_LOG_EVERY == 0:
                # cumulative, so the latest line stands in for the close summary of a serve that is killed
                logger.info(
                    f"expert cache per-layer hit since start ({self.passes} passes): "
                    + " ".join(f"{l}:{v['hit']:.3f}" for l, v in self.policy.layer_summary().items())
                )

    def summary(self) -> dict[str, Any]:
        t = self.policy.total
        seen = max(1, t.hits + t.misses)
        return {
            "layers": list(self.layers),
            "slots": self.config.slots,
            "mode": self.config.mode,
            "budget_mb": self.config.budget_mb,
            "window": self.config.window,
            "warm": self.config.warm,
            "passes": self.passes,
            "prefill_chunks": self.prefill_chunks,
            "policy_ms": self.policy_ms,
            "hits": t.hits,
            "misses": t.misses,
            "hit_rate": t.hits / seen,
            "admissions": t.admissions,
            "evictions": t.evictions,
            "upload_ms": t.upload_ms,
            "passes_with_uploads": self.policy.passes_with_uploads,
            "assert_checks": self.assert_checks,
            "upload_checks": self.upload_checks,
            "per_layer": self.policy.layer_summary(),
        }

    def close(self) -> None:
        import ttnn

        if self.closed:
            return
        self.closed = True
        if self._plan is not None and not isinstance(self._plan, (_Due, _Plan)):
            self._plan.result()  # the plan thread's staging reads the stager's files
        self._background.shutdown()
        self.stager.close()
        for tensor in self._owned:
            ttnn.deallocate(tensor)
        self._owned = []
        self.slots = {}
