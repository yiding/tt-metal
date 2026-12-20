# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 N38: the decode expert cache, host side (port of qwen38_flash_next ``ttnn/expert_cache.py``, M5 C2-C6).

Some MoE layers (the *cached* layers) keep only ``K`` of each card's 256 routed experts in device DRAM, in a banked
slot tensor of ``K`` experts (``tt/fused/xlayout`` layout with ``E = K``). The device computes the routed experts that
hit; the host CPU (``nc95/cpu``, N37) computes the misses at a host cut (``tt/segments.py``) and the device adds their
latent sum before the latent all-reduce.

Remap (differs from q38fn's virtual ids, see the N38 note): a per-card ``uint16`` table row per cached layer maps a
global expert id to its slot on this card, or ``NOT_CACHED`` (an expert of the other card, or not cached). The fused
router (``tt/fused/moe_route`` remap variant) writes ``ids = slot`` / ``ws = weight`` for a cached expert and
``ids = 0`` / ``ws = 0`` otherwise; ``experts_idx`` reads nothing for a weight-0 slot, so it runs unchanged on the
K-slot tensor. :func:`remap_reference` is the host reference of that rule. The host keeps the global ids (the cut's
record), so the CPU path is independent of the table.

Layers are **MoE ordinals** (0..27, the order of the MoE blocks; :func:`moe_blocks` maps them to block indices).

This module is host only (no ttnn import at module level): ids, tables, configuration, the LRU policy (verbatim
q38fn ``ExpertCachePolicy``, ``EXPERT_MB`` = nc95's expert) and the warm ranks. The device-side manager (slots,
stager, boundary / tail protocol) is ``tt/cache_manager.py`` (N38 S3).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

ROUTED_EXPERTS = 512
TOP_K = 10
MOE_LAYERS = 28  # trunk MoE layers (config.NC95Dims.n_moe; a no-device test keeps them equal)
NOT_CACHED = 0xFFFF  # table entry: the expert is not in this card's slots
MAX_SLOTS = 256  # a card's home experts (K = 256: every expert cached, the probe form)
# one expert's w1 + w2 on its card, bfp4_b: 2 x 768 x 4096 values at 0.5 + 1/16 bytes
EXPERT_BYTES = 2 * 768 * 4096 // 1024 * 576
EXPERT_MB = EXPERT_BYTES / 1e6  # 3.538944
HALF_LIFE = 64.0  # passes: the decayed miss frequency that ranks candidates across layers (q38fn / dynsim)
DECAY = 0.5 ** (1.0 / HALF_LIFE)
MODES = ("lru", "frozen", "reset")


def experts_per_card(tp_size: int) -> int:
    return ROUTED_EXPERTS // tp_size


def home_card(expert: int, tp_size: int) -> int:
    return int(expert) // experts_per_card(tp_size)


def moe_blocks(blocks) -> list[int]:
    """Block indices of the MoE blocks in order (MoE ordinal -> block index); ``blocks`` = ``NC95Dims.blocks``."""

    return [bi for bi, b in enumerate(blocks) if b["ffn"] == "moe"]


# ---------------------------------------------------------------- tables


def uncached_rows(tp_size: int) -> np.ndarray:
    """One cached layer's per-card rows with nothing cached: ``[tp, 512]`` uint16, all ``NOT_CACHED``."""

    return np.full((tp_size, ROUTED_EXPERTS), NOT_CACHED, dtype=np.uint16)


def card_rows(slot_of: dict[int, int], tp_size: int) -> np.ndarray:
    """A cached layer's per-card rows ``[tp, 512]``: card ``d``'s row maps each expert cached on ``d`` (its home card)
    to its slot, every other expert to ``NOT_CACHED``."""

    rows = uncached_rows(tp_size)
    for expert, slot in slot_of.items():
        if not 0 <= int(slot) < min(MAX_SLOTS, experts_per_card(tp_size)):
            raise ValueError(f"slot {slot} outside [0, {experts_per_card(tp_size)})")
        rows[home_card(expert, tp_size), int(expert)] = int(slot)
    return rows


def cached_from_rows(rows: np.ndarray, tp_size: int) -> dict[int, int]:
    """The inverse of :func:`card_rows` (expert -> slot), with checks: a cached expert only on its home card's row, and
    no slot used twice on a card."""

    rows = np.asarray(rows)
    out: dict[int, int] = {}
    for d in range(tp_size):
        used: set[int] = set()
        for expert in np.nonzero(rows[d] != NOT_CACHED)[0].tolist():
            if home_card(expert, tp_size) != d:
                raise ValueError(f"table: expert {expert} cached on card {d}, its home is {home_card(expert, tp_size)}")
            slot = int(rows[d, expert])
            if slot in used:
                raise ValueError(f"table: card {d} slot {slot} holds two experts")
            used.add(slot)
            out[int(expert)] = slot
    return out


def remap_reference(rows: np.ndarray, card: int, ids, weights):
    """The ``moe_route`` remap rule on card ``card``: per routed slot (global id ``ids[t, j]``, routing weight
    ``weights[t, j]``) the local slot id (0 when not cached here) and the slot weight (0 when not cached here).
    Returns (ids uint16, weights float32) of the input's shape."""

    ids = np.asarray(ids, dtype=np.int64)
    s = np.asarray(rows)[card][ids]
    valid = s != NOT_CACHED
    return np.where(valid, s, 0).astype(np.uint16), np.where(valid, np.asarray(weights, np.float32), 0.0).astype(np.float32)


def miss_mask(rows: np.ndarray, ids) -> np.ndarray:
    """Per routed slot: True when no card holds the expert (the CPU computes it). ``ids``: global ids, any shape."""

    ids = np.asarray(ids, dtype=np.int64)
    rows = np.asarray(rows)
    return np.all(rows[:, ids] == NOT_CACHED, axis=0)


# ---------------------------------------------------------------- configuration

CACHE_ENV = "NC95_EXPERT_CACHE"  # off (default) | on (K = DEFAULT_SLOTS) | K (slots per card per cached layer, 1..256)
RESIDENT_ENV = "NC95_EXPERT_CACHE_RESIDENT"  # fully resident MoE ordinals ("0-5,8,27" form; default DEFAULT_RESIDENT)
MODE_ENV = "NC95_EXPERT_CACHE_MODE"  # lru (default) | frozen | reset
BUDGET_ENV = "NC95_EXPERT_CACHE_BUDGET_MB"  # upload budget per card per pass (default 8)
WINDOW_ENV = "NC95_EXPERT_CACHE_WINDOW"  # doorkeeper window in passes (default 8; 0 = admit every miss)
WARM_ENV = "NC95_EXPERT_CACHE_SETS"  # warm ranking JSON (default: tt/expert_cache_warm.json)
ASSERT_ENV = "NC95_EXPERT_CACHE_ASSERT"  # 1: per pass, compare the host's hit/miss view with the device's
STAGED_ENV = "NC95_EXPERT_CACHE_STAGED"  # staging positions (experts per card per upload batch, default 8)
PROBE_ENV = "NC95_EXPERT_CACHE_PROBE"  # 1: K = 256 identity contents, no CPU work (the segmentation bitwise gate)
STAGE_ENV = "NC95_EXPERT_CACHE_STAGE"  # tail (default) | early | boundary (q38fn M5 C6: where a pass is decided)
NO_CPU_ENV = "NC95_EXPERT_CACHE_NO_CPU"  # 1 (S3 mechanics checks only): misses are dropped (no CPU MoE before S4)
STAGES = ("tail", "early", "boundary")
DEFAULT_SLOTS = 85  # N36 / N37: bf4 33 %
DEFAULT_RESIDENT = "0-5,8,27"  # N36: the 8 flattest layers fully resident (misses-per-step order 1, 0, 2, 4, 3, 5, 8, 27)
WARM_FILE = str(Path(__file__).with_name("expert_cache_warm.json"))
SUPPORTED_TP = 2
SUPPORTED_MAX_LANES = 2


def parse_layers(value: str | None, layers: int = MOE_LAYERS, name: str = RESIDENT_ENV) -> tuple[int, ...] | None:
    """q38fn ``hybrid.parse_resident_override`` grammar: None (unset), a count N (ordinals 0..N-1), ``all``, ``none``,
    or comma-separated ordinals / ranges (``0-5,8,27``)."""

    if value is None or not value.strip():
        return None
    text = value.strip().lower()
    if text == "all":
        return tuple(range(layers))
    if text == "none":
        return ()
    if text.isdigit():
        count = int(text)
        if count > layers:
            raise ValueError(f"{name}={value!r}: at most {layers} layers")
        return tuple(range(count))
    chosen: set[int] = set()
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            first, last = (int(bound) for bound in part.split("-", 1))
            if last < first:
                raise ValueError(f"{name}={value!r}: empty range {part!r}")
            chosen.update(range(first, last + 1))
        elif part:
            chosen.add(int(part))
    if any(not 0 <= layer < layers for layer in chosen):
        raise ValueError(f"{name}={value!r}: layers must lie in [0, {layers})")
    return tuple(sorted(chosen))


@dataclass(frozen=True)
class ExpertCacheConfig:
    slots: int = DEFAULT_SLOTS
    resident: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 8, 27)
    mode: str = "lru"
    budget_mb: float = 8.0
    window: int = 8
    warm: str | None = WARM_FILE
    assert_mode: bool = False
    staged: int = 8
    probe: bool = False
    stage: str = "tail"
    no_cpu: bool = False

    @property
    def cached(self) -> tuple[int, ...]:
        """The cached MoE ordinals (every MoE layer not fully resident)."""

        return tuple(l for l in range(MOE_LAYERS) if l not in set(self.resident))

    @property
    def budget_experts(self) -> float:
        """Upload credit per card per pass (experts)."""

        return self.budget_mb / EXPERT_MB


def config_from_env(environ=None) -> ExpertCacheConfig | None:
    """The cache configuration from the environment, or None (off: unset, ``0``, ``off``, ``none``)."""

    environ = os.environ if environ is None else environ
    text = (environ.get(CACHE_ENV) or "").strip().lower()
    if not text or text in ("0", "off", "none"):
        return None
    probe = (environ.get(PROBE_ENV) or "0").strip() == "1"
    if probe:
        slots = MAX_SLOTS
    elif text in ("1", "on"):
        slots = DEFAULT_SLOTS
    elif text.isdigit():
        slots = int(text)
    else:
        raise ValueError(f"{CACHE_ENV} must be off, on or a slot count 1..{MAX_SLOTS}, got {text!r}")
    if not 1 <= slots <= MAX_SLOTS:
        raise ValueError(f"{CACHE_ENV}: 1..{MAX_SLOTS} slots per card, got {text!r}")
    mode = (environ.get(MODE_ENV) or "lru").strip().lower()
    if mode not in MODES:
        raise ValueError(f"{MODE_ENV} must be one of {MODES}, got {mode!r}")
    resident = parse_layers(environ.get(RESIDENT_ENV))
    if resident is None:
        resident = parse_layers(DEFAULT_RESIDENT)
    if probe:
        mode = "frozen"  # identity contents never change
    staged = int(environ.get(STAGED_ENV) or 8)
    if staged < 1:
        raise ValueError(f"{STAGED_ENV} must be >= 1, got {staged}")
    stage = (environ.get(STAGE_ENV) or "tail").strip().lower()
    if stage not in STAGES:
        raise ValueError(f"{STAGE_ENV} must be one of {STAGES}, got {stage!r}")
    return ExpertCacheConfig(
        slots=slots,
        resident=resident,
        mode=mode,
        budget_mb=float(environ.get(BUDGET_ENV) or 8.0),
        window=int(environ.get(WINDOW_ENV) or 8),
        warm=None if probe else (environ.get(WARM_ENV) or WARM_FILE),
        assert_mode=(environ.get(ASSERT_ENV) or "0").strip() == "1",
        staged=staged,
        probe=probe,
        stage=stage,
        no_cpu=(environ.get(NO_CPU_ENV) or "0").strip() == "1",
    )


def launch_support(tp: int, lanes: int | None = None) -> str | None:
    """None when the cache is supported for this launch (TP2, 1-2 lanes, any context), else the reason it is off."""

    if int(tp) != SUPPORTED_TP:
        why = f"TP{int(tp)}"
    elif lanes is not None and not 1 <= int(lanes) <= SUPPORTED_MAX_LANES:
        why = f"{int(lanes)} lanes"
    else:
        return None
    return (
        f"{CACHE_ENV} is not supported with {why} (supported: TP{SUPPORTED_TP}, 1-{SUPPORTED_MAX_LANES} lanes); "
        "the expert cache is off for this launch"
    )


def warm_ranks(path: str, layer: int, tp_size: int) -> list[list[int]]:
    """Per card, MoE ordinal ``layer``'s home experts ranked hottest first (the warm JSON's ``rank``)."""

    with open(path) as stream:
        ranks = [int(e) for e in json.load(stream)["rank"][str(layer)]]
    return [[e for e in ranks if home_card(e, tp_size) == d] for d in range(tp_size)]


def identity_ranks(tp_size: int) -> list[list[int]]:
    """Probe contents: card d's experts in id order (slot s = local expert s)."""

    E = experts_per_card(tp_size)
    return [list(range(d * E, (d + 1) * E)) for d in range(tp_size)]


# ---------------------------------------------------------------- the policy (host only; q38fn verbatim but the ids)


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

    def rows(self) -> np.ndarray:
        return card_rows(self.slot_of, self.tp_size)


@dataclass
class PassStats:
    hits: int = 0
    misses: int = 0
    admissions: int = 0
    evictions: int = 0
    upload_ms: float = 0.0


class ExpertCachePolicy:
    """The dynamic cache's decisions, host only (q38fn ``ExpertCachePolicy``, which mirrors
    ``tools/expert_cache_scoping/dynsim.py`` ``run_global``): LRU per card per layer, doorkeeper admission (an expert is
    admitted only if it already missed within ``window`` passes; 0 admits every miss), one upload credit per card
    (``budget`` experts per pass, capped at 4 passes' worth) spent on the candidates of every layer ranked by their
    decayed miss frequency, warm start from ranked hot sets.

    Per pass (one decode step over all lanes): :meth:`observe` each cached layer's routed ids (the cut's record), then
    :meth:`end_pass` returns the admissions that serve the next pass (``frozen``: none)."""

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
        if not 1 <= slots <= min(MAX_SLOTS, experts_per_card(tp_size)):
            raise ValueError(f"{slots} slots per card: 1..{min(MAX_SLOTS, experts_per_card(tp_size))}")
        self.slots, self.tp_size, self.mode = int(slots), int(tp_size), mode
        self.budget, self.window = float(budget), int(window)
        self.order = tuple(sorted(int(l) for l in layers))  # table row i = cached layer order[i]
        self.layers = {l: _LayerState(l, self.slots, self.tp_size, (warm or {}).get(l)) for l in self.order}
        self.k = 0  # passes ended
        self.credit = [0.0] * self.tp_size
        self.credit_max = 4.0 * max(self.budget, 1.0)
        self._seen: dict[int, np.ndarray] = {}
        self.current = PassStats()
        self.total = PassStats()
        self.passes_with_uploads = 0
        # per cached layer, over the serve: distinct hits, distinct misses (per pass), admissions
        self.layer_counts = {l: [0, 0, 0] for l in self.order}

    def table(self) -> np.ndarray:
        """The device table of the current contents: ``[tp, n_cached, 512]`` uint16 (card d's rows; row i = cached
        layer ``order[i]``)."""

        if not self.order:
            return np.zeros((self.tp_size, 0, ROUTED_EXPERTS), dtype=np.uint16)
        return np.stack([self.layers[l].rows() for l in self.order], axis=1)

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
        (they serve the next pass)."""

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
        miss history and the upload credit cleared too (a request's decisions depend only on its own traffic). Returns
        the slots whose expert changes (to re-upload)."""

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


def policy_from_config(config: ExpertCacheConfig, tp_size: int) -> ExpertCachePolicy:
    """The policy of a configuration: warm ranks from its file (probe: identity contents)."""

    layers = config.cached
    if config.probe:
        warm = {l: identity_ranks(tp_size) for l in layers}
    elif config.warm:
        warm = {l: warm_ranks(config.warm, l, tp_size) for l in layers}
    else:
        warm = None
    return ExpertCachePolicy(
        layers, config.slots, tp_size, budget=config.budget_experts, window=config.window, mode=config.mode, warm=warm
    )
