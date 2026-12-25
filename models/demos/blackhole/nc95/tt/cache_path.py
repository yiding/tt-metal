# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 expert cache, device path (N38 S2): the cut of a cached MoE layer and the segmented decode traces.

Per cached MoE layer (tt/expert_cache: K slots per card, ``ExpertCacheConfig.cached``), an indexed call (T <= 16 rows)
runs (tt/moe.MoELayer._call_cached):

    lat = xs @ down; logits = xs @ gate                         (down first: the route reads lat)
    moe_route ROUTE_REMAP: ids / ws from this card's table row (a miss: weight 0), the record (ids, weights, lat)
    -- expert cut: the host reads the record (cq 1 behind an event when the mesh has 2 CQs) and sums the misses
    experts_idx over the cached slots; the shared expert (sw1, relu^2, sw2, its all-gather)
    -- resume cut: the host's miss sum is written to host_lat [T] (card 0: the sum, card 1: zeros), cq 0
    acc += host_lat; latent all-reduce; norm; up; combine

host_lat has the layout of the experts output it is added to: N39's rows form (row-major fp32 live rows, gathered as
parts for resid.norm) when `rows_form(tp, T)`, else fp32 TILE. When N49's experts_idx gather admits T
(`gathered_form`), the experts output is already the gathered parts [tp, 1, T, L] on every card; host_lat is then
replicated [tp, 1, T, L] with the miss sum in part 0 (card 0's) and zeros elsewhere, so the sum is [p0 + r, p1]: the
same values the ungathered form gets by adding r on card 0 before the gather.

In a capture the cuts end segments (tt/segments.SegmentRecorder); eagerly (warm-up, first runs, prefill tails) the
cut is serviced at once on cq 0. Every buffer a cut touches is persistent: the table, a record and a host_lat per row
count, all allocated at construction (the serving open, before the 8192-row fit check) for every row count 1..16 the
cached call takes (``ROW_COUNTS``; < 2 MB per card): nothing is created on first use, so no buffer lands inside the
free region a long prefill measured.

Modes:
- probe (NC95_EXPERT_CACHE_PROBE=1: K = 256, identity table, the resident weights, no host work: the misses are none,
  host_lat stays zero): the bitwise gate of the segmentation (S2);
- the cache (S3, tt/cache_manager.CacheManager): K-slot weights per cached layer, the LRU policy, uploads at the pass
  boundary (the replayer's pass hook; an eager pass's at its first cached layer), the decision at the pass tail
  (deferred behind the pass's last segment). The misses are summed on the CPU (S4: nc95/cpu over the banked host
  images, one call per cut for both cards; the replayer wakes its workers as a cut's segment is enqueued);
  NC95_EXPERT_CACHE_NO_CPU=1 drops them instead (mechanics checks).
"""

from __future__ import annotations

import time

import numpy as np
import torch
import ttnn

from models.demos.blackhole.nc95.tt import expert_cache as EC
from models.demos.blackhole.nc95.tt import segments as SG
from models.demos.blackhole.nc95.tt.ops import DRAM

SPEC_DEPTH = 2
ROW_COUNTS = tuple(range(1, 17))  # the cached call's row counts (MoELayer: ROUTE_FUSED and T <= 16), all made at open


def decode_rows(lanes: int, depth: int = SPEC_DEPTH) -> tuple[int, ...]:
    """The cached call's decode row counts for ``lanes`` lanes: b plain rows and b * (depth + 1) verify rows for every
    active-lane count b <= lanes (4 lanes: 1, 2, 3, 4, 6, 9, 12; at most 16, moe_route's record limit)."""
    rows = sorted({b for b in range(1, lanes + 1)} | {b * (depth + 1) for b in range(1, lanes + 1)})
    if rows[-1] > 16:
        raise ValueError(f"expert cache: {lanes} lanes x {depth + 1} rows = {rows[-1]} rows per call (at most 16)")
    return tuple(rows)


def rows_form(tp: int, T: int) -> bool:
    """The cached call's experts output (and so host_lat) is N39's row-major live rows: MoELayer._call_cached asks for
    them when the latent all-reduce folds (AR_FOLD, SMALL_FUSED, TP > 1, ar_rows.admit) and experts_slots gives them
    on its one-program path (EXPERTS_FUSED, T <= 8; 9..16 rows: TILE pieces)."""
    from models.demos.blackhole.nc95.tt import moe as MOE
    from models.demos.blackhole.nc95.tt.fused import ar_rows

    return bool(MOE.AR_FOLD and MOE.SMALL_FUSED and tp > 1 and ar_rows.admit(T, tp) and MOE.EXPERTS_FUSED and T <= 8)


def gathered_form(tp: int, T: int) -> bool:
    """The rows-form experts output is N49's in-program gathered parts [tp, 1, T, L] (MoELayer.experts_slots asks
    experts_idx for gather when line_gather.XIDX and line_gather.admit(T, tp))."""
    from models.demos.blackhole.nc95.tt.fused import line_gather

    return bool(rows_form(tp, T) and line_gather.XIDX and line_gather.admit(T, tp))


def mesh_cqs(mesh) -> int:
    """Command queues the mesh was opened with (runtime.open_mesh records it)."""
    return int(getattr(mesh, "nc95_cqs", 1))


class _Rows:
    """Persistent per-row-count buffers: the record (uint32 row-major, replicated: every card writes its own copy,
    the host reads card 0's), host_lat (fp32 [1, 1, T, L] per card: row-major in the rows form, else TILE; gathered: [tp, 1, T, L] replicated) and their
    host staging."""

    def __init__(self, mesh, tp: int, T: int, k: int, latent: int):
        from models.demos.blackhole.nc95.tt.fused import moe_route

        self.T, self.k, self.latent = T, k, latent
        self.words = moe_route.record_words(T, k, latent)
        rep = ttnn.ReplicateTensorToMesh(mesh)
        self.record = ttnn.from_torch(torch.zeros(1, 1, 1, self.words, dtype=torch.int32), dtype=ttnn.uint32,
                                      layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=DRAM)
        self.record_local = ttnn.get_device_tensors(self.record)[0]
        self.mapper = ttnn.ShardTensorToMesh(mesh, dim=0) if tp > 1 else None
        self.tp = tp
        self.rows = rows_form(tp, T)
        self.gathered = gathered_form(tp, T)
        if self.gathered:  # every card holds all tp parts: replicated, the miss sum in part 0
            self.mapper = rep
        self.layout = ttnn.ROW_MAJOR_LAYOUT if self.rows else ttnn.TILE_LAYOUT
        self.host_lat = ttnn.from_torch(torch.zeros(tp, 1, T, latent), dtype=ttnn.float32, layout=self.layout,
                                        device=mesh, mesh_mapper=self.mapper, memory_config=DRAM)
        self.zero_image = self.image(None)
        self._host = None  # staged host copy of record_local
        self._view = None

    def image(self, routed):
        """host_lat's host image: part 0 = routed (fp32 [T, L]; None: zeros), the other parts zeros. Sharded (one
        part per card: card 0 adds routed) or, gathered, replicated (every card adds routed to part 0)."""
        img = torch.zeros(self.tp, 1, self.T, self.latent)
        if routed is not None:
            img[0, 0] = routed
        return ttnn.from_torch(img, dtype=ttnn.float32, layout=self.layout, mesh_mapper=self.mapper)

    def read(self, cq_id: int) -> torch.Tensor:
        """card 0's record words (int32 [words]): a persistent host tensor, its storage viewed in place after the first
        read (checked once against ttnn.to_torch)."""
        if self._host is None:
            host = self.record_local.cpu(blocking=True, cq_id=cq_id)
            ref = ttnn.to_torch(host).to(torch.int32).reshape(-1)
            view = None
            try:
                raw = torch.from_dlpack(host.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0)))
                view = raw.view(torch.int32).reshape(-1)[: self.words]
                if not torch.equal(view, ref[: self.words]):
                    view = None
            except Exception:  # noqa: BLE001 -- no in-place view: to_torch per read (same values)
                view = None
            self._host, self._view = host, view
            return ref
        ttnn.copy_device_to_host_tensor(self.record_local, self._host, blocking=True, cq_id=cq_id)
        if self._view is not None:
            return self._view
        return ttnn.to_torch(self._host).to(torch.int32).reshape(-1)


CPU_THREADS_ENV = "NC95_EXPERT_CACHE_CPU_THREADS"  # the CPU MoE's workers (default: nc95.cpu.moe.default_threads())


def open_cpu(root, names: dict):
    """The CPU MoE of the built cached layers (S4): ``nc95.cpu.Nc95CpuMoE`` over the banked host images (layout 2, the
    slot uploads' source: one page-cache copy), layer key = the cached ordinal, both cards' images (global ids)."""
    import os

    from models.demos.blackhole.nc95.cpu.moe import Nc95CpuMoE

    env = os.environ.get(CPU_THREADS_ENV)
    stems = {o: n[: -len(".moe")] if n.endswith(".moe") else n for o, n in names.items()}
    return Nc95CpuMoE(root, layers=sorted(stems), threads=int(env) if env else None, resolver=stems.__getitem__,
                      banked=True)


class CachePath:
    """The cut glue between MoELayer, the segment recorder / replayer and the host (the CutPort of tt/segments)."""

    def __init__(self, m, config: EC.ExpertCacheConfig):
        why = EC.launch_support(m.tp, getattr(m, "lanes", 1))
        if why is not None:
            raise ValueError(why)
        self.m, self.config, self.mesh, self.tp = m, config, m.mesh, m.tp
        self.policy = EC.policy_from_config(config, m.tp)
        blocks = EC.moe_blocks(m.d.blocks)
        self.order = self.policy.order  # table row i = cached MoE ordinal order[i]
        self.layers = {}
        for row, ordinal in enumerate(self.order):
            L = m.layers.get(blocks[ordinal])
            if L is None:  # a block subset (tests): that layer is not built
                continue
            moe = L["ffn_mod"]
            if not config.probe and not moe.banked:
                raise ValueError("the expert cache's slots are banked (N16): NC95_XBANKED=0 is not supported")
            moe.cache, moe.cache_row, moe.cache_layer = self, row, ordinal
            self.layers[ordinal] = moe
        self.k, self.latent = m.d.topk_experts, m.d.latent
        self.table = self._upload_table(self.policy.table())
        cqs = mesh_cqs(self.mesh)
        self.recorder = SG.SegmentRecorder(self.mesh, cq_id=0, overlap=cqs > 1)
        self.replayer = SG.SegmentReplayer(self.mesh, cq_id=0, read_cq_id=1 if cqs > 1 else 0)
        m.tracer = SG.Tracer(self.mesh, self.recorder, self.replayer)
        self.rows = {}
        decode_rows(int(getattr(m, "lanes", 1) or 1))  # the launch's decode rows fit the record limit
        for T in ROW_COUNTS:
            self.rows[T] = _Rows(self.mesh, self.tp, T, self.k, self.latent)
        self.eager_cuts = 0
        self.observing = True  # False inside suspend() (the serving open's warm-up passes)
        self._eager_open = False  # an eager pass passed its boundary (its first cached layer) and is not done
        self._last = max(self.layers) if self.layers else None
        self.manager = None
        self.used = None  # probe: routed counts per cached layer once count_routed() is on
        self.cpu = None
        self.cpu_calls = self.cpu_pairs = 0
        self.cpu_ns = 0
        if not config.probe:
            from models.demos.blackhole.nc95.tt import cache_manager as CM

            names = CM.image_names(m, sorted(self.layers))
            images = CM.Images(CM.image_root(m), names, self.tp)
            if not config.no_cpu:
                self.cpu = open_cpu(images.root, names)
                self.replayer.wake = self.cpu.wake
            self.manager = CM.CacheManager(self, images, cpu=self.cpu)
            self.manager.tail_cq = 1 if cqs > 1 else None
            self.replayer.pass_hooks.append(self._replay_boundary)

    def count_routed(self) -> None:
        """Probe (tools, S3 job 1): count the routed experts of every serviced cut (outside suspend()), so a probe run
        dumps the forced warm rank (``forced_ranks``) the way the manager does: a K-slot frozen rerun from it has no
        misses while ``forced_fit`` <= K. No device work; the probe's bits are unchanged."""
        self.used = {o: np.zeros(EC.ROUTED_EXPERTS, dtype=np.int64) for o in self.policy.order}

    def forced_ranks(self) -> dict:
        from models.demos.blackhole.nc95.tt import cache_manager as CM

        if self.manager is not None:
            return self.manager.forced_ranks()
        return CM.forced_ranks(self.used, self.policy, self.tp)

    def forced_fit(self) -> dict:
        from models.demos.blackhole.nc95.tt import cache_manager as CM

        if self.manager is not None:
            return self.manager.forced_fit()
        return CM.forced_fit(self.used, self.policy, self.tp)

    # ------------------------------------------------------------------------------------------- passes
    def _replay_boundary(self, trace) -> None:
        if self.observing:
            self.manager.boundary(trace)

    def suspend(self):
        """Context: passes that are not traffic (the serving open's warm-up decode steps): no boundary, no
        observation; the cuts are serviced as usual (misses dropped / zero)."""
        import contextlib

        @contextlib.contextmanager
        def ctx():
            before, self.observing = self.observing, False
            try:
                yield self
            finally:
                self.observing = before

        return ctx()

    def note_prompt(self) -> None:
        """A prompt's prefill starts (reset mode: the warm contents back before its first decode pass)."""
        if self.manager is not None and self.observing:
            self.manager.note_prompt()

    def weights(self, moe):
        """The cached layer's (w1, w2) for experts_idx: the K-slot pair, or None (probe: the resident weights)."""
        return None if self.manager is None else self.manager.weights(moe.cache_layer)

    # ------------------------------------------------------------------------------------------- buffers
    def _upload_table(self, table: np.ndarray):
        """[tp, n, 512] uint16 -> per card [1, n, 512] row-major (page = one layer's row)."""
        t = torch.as_tensor(table.astype(np.int32)).reshape(self.tp, max(1, table.shape[1]), EC.ROUTED_EXPERTS)
        return ttnn.from_torch(t, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh,
                               mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=0) if self.tp > 1 else None,
                               memory_config=DRAM)

    def buffers(self, T: int) -> _Rows:
        b = self.rows.get(T)
        if b is None:  # every row count is allocated at open (coordinator rule 12-25: nothing persistent on first use)
            raise SG.SegmentError(f"expert cache: no buffers for {T} rows (allocated at open: {sorted(self.rows)})")
        return b

    def bytes_per_card(self) -> int:
        """Device bytes per card of the path's persistent buffers (table, records, host_lat)."""
        n = len(self.order) * EC.ROUTED_EXPERTS * 2
        for b in self.rows.values():
            n += b.words * 4 + (b.T if b.rows else -(-b.T // 32) * 32) * self.latent * 4 * (self.tp if b.gathered else 1)
        return n

    # ------------------------------------------------------------------------------------------- MoELayer hooks
    def remap(self, moe, T: int, lat):
        from models.demos.blackhole.nc95.tt.fused import moe_route

        if self.manager is not None and self.observing and not self.recorder.capturing and not self._eager_open:
            self.manager.boundary(None)  # an eager pass: its boundary before its first cached layer reads the table
            self._eager_open = True
        return moe_route.Remap(self.table, moe.cache_row, self.buffers(T).record, lat)

    def host_lat(self, T: int, acc):
        """host_lat in the layout of acc (the experts output): rows form or TILE, gathered parts or this card's."""
        from models.demos.blackhole.nc95.tt.fused import ar_rows

        b = self.buffers(T)
        rows = ar_rows.is_rows(acc)
        gathered = rows and int(tuple(acc.shape)[0]) > 1
        assert (b.rows, b.gathered) == (rows, gathered), (T, b.rows, b.gathered, rows, gathered)
        return b.host_lat

    def cut(self, moe, T: int) -> None:
        """After the remapped route: a capture ends its segment; eagerly the cut is serviced now on cq 0."""
        if self.recorder.capturing:
            self.recorder.expert_cut(self, moe.cache_layer, T)
            return
        cut = SG.SegmentCut(SG.EXPERT, f"moe {moe.cache_layer} eager", layer=moe.cache_layer, rows=T, port=self)
        self.replayer.service(cut, read_cq_id=0)
        self.eager_cuts += 1
        if moe.cache_layer == self._last:
            self._eager_open = False

    def resume(self, moe, T: int) -> None:
        if self.recorder.capturing:
            self.recorder.resume_cut(moe.cache_layer, T)

    # ------------------------------------------------------------------------------------------- CutPort
    def read(self, cut, cq_id: int) -> torch.Tensor:
        return self.buffers(cut.rows).read(cq_id)

    def compute(self, cut, words: torch.Tensor, replayer):
        """The miss sum fp32 [T, L], or None (no misses: host_lat is written with zeros). Probe: never a miss. The
        cache: the pass's observation, the misses under the host's masks (S4: their CPU sum; S3: dropped), the pass
        close at the last cached layer, whose tail work is deferred behind the pass's last segment."""
        from models.demos.blackhole.nc95.tt.fused import moe_route

        mgr = self.manager
        if mgr is not None:
            ids_t, ws, lat = moe_route.unpack_record(words, cut.rows, self.k, self.latent)
            ids = ids_t.numpy()
            if self.observing:
                mgr.observe(cut.layer, ids)
            miss = mgr.misses(cut.layer, ids)
            pairs = int(miss.sum())
            routed = None
            if pairs and self.cpu is None:
                mgr.dropped_misses += pairs  # NC95_EXPERT_CACHE_NO_CPU=1 (mechanics checks)
            elif pairs:
                # S4: one call for both cards' misses (global ids; the slot weights and lat as the device read them)
                started = time.perf_counter_ns()
                routed = self.cpu.routed(cut.layer, lat, ids_t, ws, miss=torch.from_numpy(miss))
                self.cpu_ns += time.perf_counter_ns() - started
                self.cpu_calls += 1
                self.cpu_pairs += pairs
            if self.observing:
                mgr.routed_done(cut.layer)
                if cut.layer == self._last:
                    replayer.defer(mgr.pass_tail)
            return routed
        if self.used is not None and self.observing:  # probe + count_routed (S3 job 1: the forced warm dump)
            ids, _, _ = moe_route.unpack_record(words, cut.rows, self.k, self.latent)
            np.add.at(self.used[cut.layer], ids.numpy().reshape(-1), 1)
        if self.config.assert_mode:
            ids, _, _ = moe_route.unpack_record(words, cut.rows, self.k, self.latent)
            rows = self.policy.table()[:, self.order.index(cut.layer)]
            misses = int(EC.miss_mask(rows, ids.numpy()).sum())
            if misses:
                raise AssertionError(f"expert cache probe: {misses} misses at layer {cut.layer} (identity table)")
        return None

    def write(self, cut, routed, cq_id: int) -> None:
        b = self.buffers(cut.rows)
        img = b.zero_image if routed is None else b.image(routed)
        ttnn.copy_host_to_device_tensor(img, b.host_lat, cq_id=cq_id)

    def summary(self) -> dict:
        return {"probe": self.config.probe, "slots": self.config.slots, "cached": list(self.order),
                "built": sorted(self.layers), "cqs": mesh_cqs(self.mesh), "overlap": self.recorder.overlap,
                "rows": sorted(self.rows), "bytes_per_card": self.bytes_per_card(), "eager_cuts": self.eager_cuts,
                "replay": self.replayer.counters.snapshot(),
                "cache": None if self.manager is None else self.manager.summary(),
                "cpu": None if self.cpu is None else {"threads": self.cpu.threads, "calls": self.cpu_calls,
                                                      "pairs": self.cpu_pairs, "ms": round(self.cpu_ns / 1e6, 3)}}

    def close(self) -> None:
        if self.manager is not None:
            self.manager.close()
            self.manager = None
        if self.cpu is not None:
            self.replayer.wake = None
            self.cpu.close()
            self.cpu = None
