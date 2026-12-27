# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 N38 S3: the decode expert cache's device-side manager (port of q38fn ``ttnn/expert_cache.py``
``ExpertStager`` and ``Qwen38ExpertCache``, M5 C2-C6).

Device state per cached MoE layer (an ordinal of ``ExpertCacheConfig.cached`` whose block is built): a banked
``(w1, w2)`` pair of ``K`` slots per card (``tt/fused/xlayout`` layout with ``E = K``), read by ``experts_idx`` through
the remapped ids of the fused router; plus the per-card slot table ``[1, n_cached, 512]`` uint16 (``CachePath.table``).
Host state: the policy (``expert_cache.ExpertCachePolicy``) and the hit masks (S4: the CPU MoE's masks).

Sources: the banked host images (``tt/banked_host``: one file per layer, card and matrix, bank-major; the stream's and
the CPU's source too). An expert is one contiguous run per bank (221,184 B for w1 and w2), so the warm fill and the
uploads read ``8`` runs per expert and matrix with ``preadv``.

Pass protocol (q38fn's; the replayer's ``pass_hooks`` call :meth:`boundary` before a decode pass with cuts is replayed,
``CachePath`` before an eager pass's first cached layer):
1. the previous pass's observations go to the policy, which returns admissions (LRU victims included);
2. on queue 0, behind the previous pass: each batch of at most ``staged`` experts per card is staged (host twins),
   written (whole one-expert staging tensors) and copied into its slots (``fused.xcache.SlotCopier``), then the new
   table is written;
3. in the same host step the masks of the changed layers switch.
M5 C6 (``stage``): the decision and the first batch's staging and staging write move to the pass tail (``pass_tail``,
deferred by ``CachePath`` behind the pass's last segment; the write on the replayer's read queue, ``tail_cq``), or to
a plan thread at the pass's last cached cut (``early``). The visible switch (copies, table, masks) stays at the
boundary. So every pass reads one table version and the host uses the same version for its misses; a slot is never
read while it is written (queue order); a staging position is rewritten only after the last copy out of it (events).

Differences from q38fn (N38 note §10): banked per-bank runs instead of ring runs (one copy program for both matrices:
the same run size); a per-card slot table instead of virtual ids (no remap / mapping / owner tensors); the table rows
of the changed layers are rebuilt from the policy (q38fn: incremental, asserted equal); prefill never reads the table
(no prefill boundary; ``note_prompt`` comes from the model's prefill); S3 has no CPU MoE (misses dropped behind
``NC95_EXPERT_CACHE_NO_CPU=1``, mechanics checks only).
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from models.demos.blackhole.nc95.tt import banked_host as BH
from models.demos.blackhole.nc95.tt import expert_cache as EC

KINDS = ("w1", "w2")
# tt-metal's pinned_upload::k_pin_write_threshold_bytes (tt_metal/impl/tensor/pinned_upload.hpp): host writes at or
# below it take the copy path (bytes copied into the issue ring during the call)
PIN_WRITE_THRESHOLD = 32 * 1024 * 1024
BOUNDARY_ENV = "NC95_EXPERT_CACHE_BOUNDARY"  # new (default): non-blocking table write + deferred masks; old: S4


def boundary_nb_from_env(env=None) -> bool:
    value = (os.environ if env is None else env).get(BOUNDARY_ENV, "new").strip().lower()
    if value not in ("new", "old", "1", "0", "on", "off", ""):
        raise ValueError(f"{BOUNDARY_ENV}: new / old, got {value!r}")
    return value in ("new", "1", "on", "")
FILL_THREADS = 8
STAGE_THREADS = 4
LOG_EVERY = 256  # passes per log line


# ---------------------------------------------------------------- banked host images


class Images:
    """The banked host images of the cached layers: ``names[ordinal]`` (the layer's weight name, e.g. ``L18.moe``) ->
    ``<root>/<name>.<kind>.c<card>.banked`` (``banked_host.build``). Files are opened lazily, read with ``preadv``."""

    def __init__(self, root, names: dict[int, str], tp: int) -> None:
        self.root, self.names, self.tp = Path(root), dict(names), int(tp)
        self.lay = {k: BH.matrix_layout(k) for k in KINDS}
        self.run = {k: BH.expert_runs(self.lay[k], 0)[0][2] for k in KINDS}
        missing = sorted({n.split(".")[0] for o, n in self.names.items() for k in KINDS for d in range(self.tp)
                          if not self._ok(self.path(o, k, d), k)})
        if missing:
            raise FileNotFoundError(
                f"expert cache: banked host images missing under {self.root} for {missing}; write them once with "
                f"python -m models.demos.blackhole.nc95.tt.banked_host --layers {' '.join(missing)} --out {self.root}")
        self._fds: dict[tuple[int, str, int], int] = {}

    def path(self, ordinal: int, kind: str, card: int) -> Path:
        return BH.image_path(self.root, f"{self.names[ordinal]}.{kind}", card)

    def _ok(self, p: Path, kind: str) -> bool:
        return p.exists() and p.stat().st_size == self.lay[kind].image_bytes

    def fd(self, ordinal: int, kind: str, card: int) -> int:
        key = (ordinal, kind, card)
        fd = self._fds.get(key)
        if fd is None:
            fd = self._fds[key] = os.open(self.path(ordinal, kind, card), os.O_RDONLY)
        return fd

    def read_expert(self, ordinal: int, kind: str, card: int, local: int, view, base: int, stride: int) -> None:
        """Expert ``local`` (of the card's 256)'s 8 bank runs into ``view`` (uint8 memoryview) at ``base + b * stride``."""
        lay, fd = self.lay[kind], self.fd(ordinal, kind, card)
        for b, off, size in BH.expert_runs(lay, local):
            at = base + b * stride
            got = os.preadv(fd, [view[at : at + size]], b * lay.bank_bytes + off)
            if got != size:
                raise OSError(f"expert cache: short read of layer {ordinal} {kind} card {card} expert {local}")

    def expert_bytes(self, ordinal: int, kind: str, card: int, local: int) -> np.ndarray:
        """uint8 [8, run] (assert-mode checks)."""
        out = np.zeros((BH.BANKS, self.run[kind]), dtype=np.uint8)
        self.read_expert(ordinal, kind, card, local, memoryview(out.reshape(-1)), 0, self.run[kind])
        return out

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds = {}


def image_names(m, ordinals: Sequence[int]) -> dict[int, str]:
    """MoE ordinal -> the layer's weight name (``L<mixer_idx>.moe``, the device cache's tensor prefix)."""
    blocks = EC.moe_blocks(m.d.blocks)
    return {o: f"L{m.d.blocks[blocks[o]]['mixer_idx']}.moe" for o in ordinals}


def image_root(m) -> Path:
    env = os.environ.get("NC95_EXPERT_CACHE_IMAGES")
    if env:
        return Path(env)
    from models.demos.blackhole.nc95 import config as C

    return BH.default_dir(C.cache_dir(m.tp))


def forced_ranks(used: dict, policy, tp: int) -> dict[int, list[int]]:
    """``used[o]``: routed counts [512] of cached layer o. Per layer the routed experts first (count desc, then id),
    then the layer's warm order (``CacheManager.forced_ranks``; also the probe's, ``CachePath.count_routed``)."""
    out = {}
    for o in policy.order:
        u = used[o]
        hot = sorted(np.flatnonzero(u).tolist(), key=lambda e: (-int(u[e]), e))
        warm = policy.layers[o].warm or EC.identity_ranks(tp)
        out[o] = hot + [e for d in range(tp) for e in warm[d] if not u[e]]
    return out


def forced_fit(used: dict, policy, tp: int) -> dict[int, list[int]]:
    return {o: [int(sum(1 for e in np.flatnonzero(used[o]) if EC.home_card(int(e), tp) == d)) for d in range(tp)]
            for o in policy.order}


# ---------------------------------------------------------------- the stager


class ExpertStager:
    """Single-expert uploads into the cache slots (q38fn ``ExpertStager``): ``staged`` staging positions, each a pair of
    one-expert banked tensors (w1, w2) with host twins. :meth:`stage` reads the experts' bank runs into the twins
    (card ``d``'s ``j``-th item at position ``j``), :meth:`write` writes the first ``count`` positions whole on
    ``cq_id`` (a mesh write covers every card), :meth:`copy` moves each staged expert into its slot (one SlotCopier
    program on queue 0)."""

    def __init__(self, mesh, tp: int, images: Images, *, staged: int = 8, threads: int = STAGE_THREADS) -> None:
        from models.demos.blackhole.nc95.tt.fused import xcache as XC
        from models.demos.blackhole.nc95.tt.fused import xlayout as XL

        self.mesh, self.tp, self.images, self.staged = mesh, int(tp), images, int(staged)
        self.positions = []
        for _ in range(self.staged):
            pos = {}
            for k in KINDS:
                b = images.lay[k]
                pos[k] = XC.banked_twin(mesh, self.tp, XL.Layout(1, b.KT, b.NT, b.BW, b.KS, b.order))
            self.positions.append(pos)
        self._mv = [{k: [memoryview(v) for v in pos[k].views] for k in KINDS} for pos in self.positions]
        run = {XC.expert_run(pos[k].layout) for pos in self.positions for k in KINDS}
        assert len(run) == 1, run  # w1 and w2 runs are equal: one copy program
        self.run = run.pop()
        self.copier = XC.SlotCopier(mesh, self.tp, self.run, capacity=2 * self.staged)
        self._pool = ThreadPoolExecutor(threads, thread_name_prefix="nc95-expert-stage") if threads > 1 else None

    def _read(self, d: int, j: int, layer: int, expert: int) -> None:
        local = expert - d * EC.experts_per_card(self.tp)
        for k in KINDS:
            self.images.read_expert(layer, k, d, local, self._mv[j][k][d], 0, self.run)

    def stage(self, items: Sequence[tuple[int, int, int]]) -> list[list[tuple[int, int, int]]]:
        """``items``: ``(layer, expert, slot)``; returns per card ``(position, layer, slot)``."""
        pairs: list[list[tuple[int, int, int]]] = [[] for _ in range(self.tp)]
        jobs = []
        for layer, expert, slot in items:
            d = EC.home_card(expert, self.tp)
            j = len(pairs[d])
            if j >= self.staged:
                raise ValueError(f"card {d}: more than {self.staged} experts staged")
            pairs[d].append((j, int(layer), int(slot)))
            jobs.append((d, j, int(layer), int(expert)))
        if self._pool is None or len(jobs) < 2:
            for job in jobs:
                self._read(*job)
        else:
            list(self._pool.map(lambda job: self._read(*job), jobs))
        return pairs

    def write(self, count: int, cq_id: int = 0) -> None:
        for pos in self.positions[:count]:
            for k in KINDS:
                pos[k].write(cq_id)

    def copy(self, slots: dict, pairs_by_card) -> None:
        """Position ``j`` -> slot ``s`` of layer ``l``'s slot pair (``slots[l][kind]``: ``xlayout.Banked``) for each
        card's ``(j, l, s)``; one program on queue 0."""
        per_card = [[(self.positions[j][k].banked, 0, slots[l][k], s) for j, l, s in pairs for k in KINDS]
                    for pairs in pairs_by_card]
        self.copier.copy(per_card)

    def read_back(self, slots: dict, layer: int, card: int, slot: int) -> dict:
        """Assert mode: slot ``slot`` of ``layer`` on ``card`` copied into position 0 and read to the host (uint8
        ``[8, run]`` per kind). Position 0 is free (called after the batch's copy, before the next staging)."""
        import ttnn

        from models.demos.blackhole.nc95.tt.fused import xcache as XC

        per_card = [[] for _ in range(self.tp)]
        per_card[card] = [(slots[layer][k], slot, self.positions[0][k].banked, 0) for k in KINDS]
        self.copier.copy(per_card)
        out = {}
        for k in KINDS:
            host = ttnn.from_device(self.positions[0][k].banked.t)
            out[k] = XC._writable(host, card).reshape(BH.BANKS, self.run).copy()
        return out

    def close(self) -> None:
        self.copier.close()
        for pos in self.positions:
            for k in KINDS:
                pos[k].deallocate()
        self.positions = []
        if self._pool is not None:
            self._pool.shutdown()
            self._pool = None


def fill_slots(mesh, tp: int, images: Images, layer: int, per_card: Sequence[Sequence[int]], slots: int, pool=None):
    """The warm fill of one cached layer: per kind a K-slot banked tensor with slot ``j`` of card ``d`` holding
    ``per_card[d][j]`` (global ids; -1 = empty, zero bytes), read from the images (``preadv``) into a host twin and
    written whole on queue 0; returns ``{kind: xlayout.Banked}``."""
    from models.demos.blackhole.nc95.tt.fused import xcache as XC
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    out = {}
    E = EC.experts_per_card(tp)
    for k in KINDS:
        b = images.lay[k].with_experts(slots)
        twin = XC.banked_twin(mesh, tp, XL.Layout(b.E, b.KT, b.NT, b.BW, b.KS, b.order))
        run = images.run[k]
        jobs = []
        for d in range(tp):
            mv = memoryview(twin.views[d])
            for j, e in enumerate(per_card[d]):
                if e >= 0:
                    jobs.append((mv, d, int(e) - d * E, j))

        def read(job, k=k, b=b, run=run):
            mv, d, local, j = job
            images.read_expert(layer, k, d, local, mv, j * run, b.bank_bytes)

        if pool is None:
            for job in jobs:
                read(job)
        else:
            list(pool.map(read, jobs))
        twin.write(cq_id=0)
        out[k] = twin.banked
        del twin  # the host twin (K experts per card) is released; the device tensor stays
    return out


# ---------------------------------------------------------------- the manager


@dataclass
class _Due:
    """A closed pass's observations, not yet decided (``tail`` stage: decided at the pass tail or the boundary)."""

    seen: dict


@dataclass
class _Plan:
    """A decided pass (q38fn's): the policy already holds the new contents; the device slots, the table and the masks
    do not until the boundary. ``pairs``: the first batch staged in the host twins; ``table`` / ``cached``: the next
    table and each changed layer's cached experts; ``written``: the tail queue's event after the first batch's staging
    write, which queue 0 waits for before touching the positions."""

    admissions: list
    batches: list
    pairs: list | None = None
    table: np.ndarray | None = None
    cached: dict | None = None
    written: Any = None


def _miss_array(cached) -> np.ndarray:
    """bool [512]: True for an expert not in ``cached`` (the miss mask's lookup table)."""
    miss = np.ones(EC.ROUTED_EXPERTS, dtype=bool)
    if cached:
        miss[np.fromiter(cached, dtype=np.int64)] = False
    return miss


class CacheManager:
    """The dynamic expert cache of the built cached layers (see the module docstring). ``path``: the ``CachePath``
    (its table tensor, policy and layers)."""

    tail_cq: int | None = None  # the pass tail's staging-write queue (the replayer's read queue with 2 CQs)
    # cut host work (CachePath.set_cut_host): the routed counts ``used`` only for a forced-warm dump (count_routed) or
    # the old order; ``misses`` from a bool array per layer (updated with the masks) or the old set lookup
    count_used: bool = True
    mask_arrays: bool = False
    _copied = None  # the queue-0 event after the last slot copy out of the staging positions (the tail write waits)
    # N38 item 3 (BOUNDARY_ENV): the boundary's table write non-blocking (the host does not wait for the slot copies
    # before the pass is enqueued) and the masks switched after the first segment's enqueue (``defer``: the replayer's
    # D43 queue, run before any cut's record read). None / False: the S4 boundary (blocking write, masks in place).
    boundary_nb: bool = False
    defer = None  # callable(work): CachePath sets the replayer's defer
    masks_pending: bool = False  # a deferred mask switch not yet run (a cut's compute refuses to run meanwhile)

    def __init__(self, path, images: Images, cpu=None) -> None:
        self.path, self.mesh, self.tp = path, path.mesh, path.tp
        self.config, self.policy, self.images, self.cpu = path.config, path.policy, images, cpu
        self.layers = tuple(sorted(path.layers))  # built cached ordinals
        self.row = {o: i for i, o in enumerate(self.policy.order)}  # ordinal -> table row
        self.stage = self.config.stage
        self.stager = ExpertStager(self.mesh, self.tp, images, staged=self.config.staged)
        self.slots: dict[int, dict] = {}
        pool = ThreadPoolExecutor(FILL_THREADS, thread_name_prefix="nc95-expert-fill")
        try:
            for o in self.layers:
                state = self.policy.layers[o]
                per_card = [list(state.expert_in[d]) for d in range(self.tp)]
                self.slots[o] = fill_slots(self.mesh, self.tp, images, o, per_card, self.config.slots, pool)
        finally:
            pool.shutdown()
        self._table_np = self.policy.table()
        self._table_host = self._table_twin()
        self._write_table()
        self._masks = {o: frozenset(self.policy.cached(o)) for o in self.policy.order}
        self._miss = {o: _miss_array(self._masks[o]) for o in self.policy.order}
        for o in self.layers:
            self._set_mask(o)
        self._last_layer = max(self.layers) if self.layers else None
        self._pass_rows: dict[int, np.ndarray] = {}
        self._pending_reset = False
        self._prefilling = False
        self._observed: set[int] = set()
        self._plan = None  # None | _Due | a Future of a _Plan | _Plan
        self._background = ThreadPoolExecutor(1, thread_name_prefix="nc95-expert-plan")
        self._parts_ms = dict.fromkeys(("stage", "write", "copy", "table", "masks", "tail"), 0.0)
        self.passes = 0
        self.policy_ms = 0.0
        self.closed = False
        self.assert_checks = 0
        self.upload_checks = 0
        self.dropped_misses = 0
        self.used = {o: np.zeros(EC.ROUTED_EXPERTS, dtype=np.int64) for o in self.policy.order}  # routed counts
        self._log_window, self._log_passes = EC.PassStats(), 0
        self._warm_copy_program()

    # -- setup helpers

    def _table_twin(self):
        import torch
        import ttnn

        t = torch.as_tensor(self._table_np.astype(np.int32)).reshape(self.tp, len(self.policy.order), EC.ROUTED_EXPERTS)
        host = ttnn.from_torch(t, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT,
                               mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0) if self.tp > 1 else None)
        from models.demos.blackhole.nc95.tt.fused import xcache as XC

        self._table_views = [XC._writable(host, d).view(np.uint16) for d in range(self.tp)]
        return host

    def _warm_copy_program(self) -> None:
        """Compile the slot copy program now (program-cache misses are forbidden after the serving open): each card's
        slot 0 of the first layer copied out to position 0 and back (bitwise a no-op)."""
        import ttnn

        if not self.layers:
            return
        self.stager.copier.know([pos[k].banked for pos in self.stager.positions for k in KINDS], [self.slots[o][k] for o in self.layers for k in KINDS])
        o = self.layers[0]
        per_card = [[(self.slots[o][k], 0, self.stager.positions[0][k].banked, 0) for k in KINDS] for _ in range(self.tp)]
        self.stager.copier.copy(per_card)
        per_card = [[(self.stager.positions[0][k].banked, 0, self.slots[o][k], 0) for k in KINDS] for _ in range(self.tp)]
        self.stager.copier.copy(per_card)
        ttnn.synchronize_device(self.mesh)

    # -- what CachePath asks

    def weights(self, ordinal: int):
        """The slot pair ``(w1, w2)`` (``xlayout.Banked``) of a built cached layer."""
        s = self.slots[ordinal]
        return s["w1"], s["w2"]

    def misses(self, ordinal: int, ids: np.ndarray) -> np.ndarray:
        """bool mask of ``ids`` (global, any shape) not cached in this pass's contents (the host's masks). With
        ``mask_arrays``: one gather from the layer's miss array (``_set_mask`` keeps it equal to the mask); else the old
        per-id set lookup. Same values."""
        if self.mask_arrays:
            return self._miss[ordinal][ids]
        cached = self._masks[ordinal]
        return np.fromiter((int(e) not in cached for e in np.asarray(ids).reshape(-1)), dtype=bool).reshape(np.shape(ids))

    # -- the per-pass protocol (q38fn)

    def observe(self, layer: int, ids) -> None:
        layer = int(layer)
        if layer not in self.slots:
            return
        ids = np.asarray(ids)
        if self.count_used:
            np.add.at(self.used[layer], ids.reshape(-1).astype(np.int64), 1)
        self.policy.observe(layer, ids)
        if self.config.assert_mode:
            self._pass_rows[layer] = ids.reshape(-1).astype(np.int64)
        self._observed.add(layer)

    def routed_done(self, layer: int) -> None:
        """The cut of ``layer`` is serviced (its misses computed). The pass's last cached layer closes the pass's
        observations (q38fn): ``early`` decides them on the plan thread now, ``tail`` at :meth:`pass_tail` or the
        boundary."""
        if self.stage == "boundary" or self._plan is not None or int(layer) != self._last_layer or not self._observed:
            return
        seen = self.policy.take_seen()
        self._observed = set()
        if self.stage == "early":
            self._plan = self._background.submit(self._prepare, seen)
        else:
            self._plan = _Due(seen)

    def note_prompt(self) -> None:
        """A prompt's prefill starts (repeated calls until the next decode pass are the same prompt). ``reset`` mode:
        the reset is due at its first decode pass (the prefill never reads the slots)."""
        if not self._prefilling:
            self._prefilling = True
            if self.config.mode == "reset":
                self._pending_reset = True

    def _prepare(self, seen: dict, *, stage: bool = True) -> _Plan:
        started = time.perf_counter()
        admissions = self.policy.end_pass(seen)
        batches = self._batches(admissions)
        self.policy_ms += (time.perf_counter() - started) * 1e3
        plan = _Plan(admissions, batches)
        if stage and admissions:
            plan.table, plan.cached = self._next_table(admissions)
        if stage and batches:
            plan.pairs = self.stager.stage(batches[0])
        return plan

    def _next_table(self, admissions, *, full: bool = False):
        changed = sorted({a.layer for a in admissions})
        table = self._table_np.copy()
        for o in changed:
            table[:, self.row[o]] = self.policy.layers[o].rows()
        return table, {o: self.policy.cached(o) for o in changed}

    def _resolve(self) -> _Plan | None:
        plan = self._plan
        if plan is None or isinstance(plan, _Plan):
            return plan
        plan = self._prepare(plan.seen) if isinstance(plan, _Due) else plan.result()
        self._plan = plan
        return plan

    def pass_tail(self) -> None:
        """M5 C6: the pass's last device work is enqueued (CachePath defers this behind the pass's last segment). The
        pending decision is resolved and the first batch's staging write goes out on ``tail_cq``."""
        if self.closed or self._plan is None or self.stage == "boundary" or self._pending_reset:
            return
        import ttnn

        started = time.perf_counter()
        plan = self._resolve()
        if plan.batches and plan.written is None and self.tail_cq is not None:
            if plan.pairs is None:
                plan.pairs = self.stager.stage(plan.batches[0])
            if self._copied is not None:
                ttnn.wait_for_event(self.tail_cq, self._copied)
            self.stager.write(max(len(p) for p in plan.pairs), cq_id=self.tail_cq)
            plan.written = ttnn.record_event(self.mesh, cq_id=self.tail_cq)
        self._parts_ms["tail"] += (time.perf_counter() - started) * 1e3

    def _batches(self, admissions) -> list[list[tuple[int, int, int]]]:
        """Upload items ``(layer, expert, slot)`` in batches of at most ``staged`` per card (q38fn: the last admission
        of a (layer, card, slot) wins; an expert admitted then evicted in the same decision is skipped)."""
        final: dict[tuple[int, int, int], int] = {}
        for a in admissions:
            final[(a.layer, EC.home_card(a.expert, self.tp), a.slot)] = a.expert
        items = [(layer, expert, slot) for (layer, _, slot), expert in final.items()
                 if self.policy.layers[layer].slot_of.get(expert) == slot]
        staged = self.stager.staged
        by_card: list[list[tuple[int, int, int]]] = [[] for _ in range(self.tp)]
        for item in items:
            by_card[EC.home_card(item[1], self.tp)].append(item)
        count = max((len(b) + staged - 1) // staged for b in by_card) if items else 0
        return [[item for b in by_card for item in b[i * staged : (i + 1) * staged]] for i in range(count)]

    def boundary(self, trace=None) -> None:
        """Before a decode pass is enqueued (no cut outstanding)."""
        if self.closed:
            return
        self._prefilling = False
        if self.config.assert_mode and self._pass_rows:
            self._check_pass()
        started = time.perf_counter()
        if self._plan is None:
            self._plan = self._prepare(self.policy.take_seen(), stage=False)
        plan = self._resolve()
        self._plan = None
        stats = self.policy.current
        admissions, full = plan.admissions, False
        if self._pending_reset:
            admissions = admissions + self.policy.reset_to_warm()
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

    def _apply(self, admissions, batches=None, prepared: _Plan | None = None, *, full: bool = False) -> None:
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
            self.stager.copy(self.slots, pairs)
            t3 = clock()
            parts["stage"] += (t1 - t0) * 1e3
            parts["write"] += (t2 - t1) * 1e3
            parts["copy"] += (t3 - t2) * 1e3
            if self.config.assert_mode:
                self._check_uploads(chunk)
        if self.tail_cq is not None and self.stage != "boundary":
            self._copied = ttnn.record_event(self.mesh, cq_id=0)  # the positions are free once this completes
        t0 = clock()
        if full or prepared is None or prepared.table is None:
            self._table_np, cached = self._next_table(admissions)
        else:
            self._table_np, cached = prepared.table, prepared.cached
        if self.config.assert_mode and not np.array_equal(self._table_np, self.policy.table()):
            raise RuntimeError("expert cache: the next table differs from the policy's contents")
        t1 = clock()
        nb = bool(self.boundary_nb and self.defer is not None)
        self._write_table(blocking=not nb)
        t2 = clock()
        parts["table"] += (t2 - t0) * 1e3
        if nb:
            # the masks are read only by a cut's host work (misses, the CPU MoE): switched once the pass's first segment
            # is enqueued, before any record read (SegmentReplayer.defer / flush_deferred; an eager pass: service flushes)
            changed = {o: cached[o] for o in sorted(cached)}
            self.masks_pending = True

            def switch():
                t = clock()
                for o, c in changed.items():
                    self._set_mask(o, c)
                self.masks_pending = False
                parts["masks"] += (clock() - t) * 1e3

            self.defer(switch)
        else:
            for o in sorted(cached):
                self._set_mask(o, cached[o])
            parts["masks"] += (clock() - t2) * 1e3

    def _set_mask(self, layer: int, cached=None) -> None:
        if cached is None:
            cached = self.policy.cached(layer)
        self._masks[layer] = frozenset(cached)
        self._miss[layer] = _miss_array(self._masks[layer])
        if self.cpu is not None:
            self.cpu.set_layer_mask(layer, cached)

    def _write_table(self, blocking: bool = True) -> None:
        """The table twin rewritten in place and written on queue 0 (behind the slot copies, before the pass's first
        segment: every segment reads the new table). Non-blocking reuses the twin safely only on tt-metal's copy path:
        a host write of at most ``PIN_WRITE_THRESHOLD`` bytes is copied by the host into the issue ring during the call
        (tt_metal/impl/tensor/distributed_tensor_apis.cpp, pinned_upload::k_pin_write_threshold_bytes; above it the
        pages are pinned and the prefetcher reads them later), so the next boundary's rewrite never races a transfer."""
        import ttnn

        if not blocking:
            assert self._table_np.size * 2 <= PIN_WRITE_THRESHOLD, (self._table_np.shape, PIN_WRITE_THRESHOLD)
        for d in range(self.tp):
            self._table_views[d][:] = self._table_np[d].astype(np.uint16).reshape(-1)
        ttnn.copy_host_to_device_tensor(self._table_host, self.path.table, cq_id=0, blocking=blocking)

    # -- assert mode

    def _check_pass(self) -> None:
        """The pass just run: the device table equals the host's (read back), every card's table row equals the
        host masks of the layer (a slot exactly for the cached experts homed on the card), and the observed ids'
        hits under the masks equal the table's (slot != NOT_CACHED on the home card)."""
        import ttnn

        dev = [ttnn.to_torch(t).numpy().astype(np.int64).reshape(len(self.policy.order), EC.ROUTED_EXPERTS)
               for t in ttnn.get_device_tensors(self.path.table)]
        for d in range(self.tp):
            if not np.array_equal(dev[d], self._table_np[d].astype(np.int64)):
                raise RuntimeError(f"expert cache assert: pass {self.passes}: card {d}'s device table differs from the host's")
        E = EC.experts_per_card(self.tp)
        for o, ids in self._pass_rows.items():
            row = self._table_np[:, self.row[o]].astype(np.int64)
            cached = {e for e in range(EC.ROUTED_EXPERTS) if row[e // E, e] != EC.NOT_CACHED}
            if cached != set(self._masks[o]):
                raise RuntimeError(f"expert cache assert: layer {o}: the table's cached set differs from the host mask")
            if any(row[1 - (e // E), e] != EC.NOT_CACHED for e in range(EC.ROUTED_EXPERTS)) and self.tp == 2:
                raise RuntimeError(f"expert cache assert: layer {o}: an expert has a slot on its other card")
            self.assert_checks += 1
        self._pass_rows = {}

    def _check_uploads(self, chunk) -> None:
        """One uploaded slot per batch read back (slot -> position 0 -> host) == the image's bytes of the expert."""
        layer, expert, slot = chunk[self.upload_checks % len(chunk)]
        d = EC.home_card(expert, self.tp)
        got = self.stager.read_back(self.slots, layer, d, slot)
        local = expert - d * EC.experts_per_card(self.tp)
        for k in KINDS:
            if not np.array_equal(got[k], self.images.expert_bytes(layer, k, d, local)):
                raise RuntimeError(f"expert cache assert: layer {layer} expert {expert} slot {slot} {k}: upload differs")
        self.upload_checks += 1

    # -- reporting

    def _log(self, stats) -> None:
        w = self._log_window
        for name in ("hits", "misses", "admissions", "evictions", "upload_ms"):
            setattr(w, name, getattr(w, name) + getattr(stats, name))
        self._log_passes += 1
        if self._log_passes >= LOG_EVERY:
            n, seen = self._log_passes, max(1, w.hits + w.misses)
            print(f"nc95 expert cache: {n} passes: per pass hits {w.hits / n:.1f} misses {w.misses / n:.1f} "
                  f"(hit {w.hits / seen:.3f}) admissions {w.admissions / n:.2f} upload {w.upload_ms / n:.3f} ms ("
                  + " ".join(f"{k} {v / n:.3f}" for k, v in self._parts_ms.items()) + f"); passes {self.passes}",
                  flush=True)
            self._log_window, self._log_passes = EC.PassStats(), 0
            self._parts_ms = dict.fromkeys(self._parts_ms, 0.0)

    def forced_ranks(self) -> dict[int, list[int]]:
        """Per cached layer, a warm rank (global ids, hottest first) that puts every expert routed so far first (by
        count, then id), then the layer's current warm order: a ``frozen`` run of the same requests from this rank has
        no misses as long as each card's routed experts fit its K slots (``forced_fit``)."""
        return forced_ranks(self.used, self.policy, self.tp)

    def forced_fit(self) -> dict[int, list[int]]:
        """Per cached layer, the distinct routed experts per card so far (each must be <= K for a miss-free rerun)."""
        return forced_fit(self.used, self.policy, self.tp)

    def summary(self) -> dict:
        t = self.policy.total
        seen = max(1, t.hits + t.misses)
        return {"slots": self.config.slots, "mode": self.config.mode, "stage": self.stage,
                "budget_mb": self.config.budget_mb, "window": self.config.window, "passes": self.passes,
                "policy_ms": round(self.policy_ms, 3), "hits": t.hits, "misses": t.misses,
                "hit_rate": round(t.hits / seen, 4), "admissions": t.admissions, "evictions": t.evictions,
                "upload_ms": round(t.upload_ms, 3), "passes_with_uploads": self.policy.passes_with_uploads,
                "assert_checks": self.assert_checks, "upload_checks": self.upload_checks,
                "dropped_misses": self.dropped_misses, "per_layer": self.policy.layer_summary()}

    def close(self) -> None:
        import ttnn

        if self.closed:
            return
        self.closed = True
        if self._plan is not None and not isinstance(self._plan, (_Due, _Plan)):
            self._plan.result()
        self._background.shutdown()
        self.stager.close()
        for pair in self.slots.values():
            for b in pair.values():
                ttnn.deallocate(b.t)
        self.slots = {}
        self.images.close()
