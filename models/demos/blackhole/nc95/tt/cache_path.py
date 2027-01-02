# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 expert cache, device path (N38 S2): the cut of a cached MoE layer and the segmented decode traces.

Per cached MoE layer (tt/expert_cache: slots of half experts, ``ExpertCacheConfig.cached``), an indexed call (T <= 16 rows)
runs (tt/moe.MoELayer._call_cached):

    lat = xs @ down; logits = xs @ gate                         (down first: the route reads lat)
    moe_route ROUTE_REMAP: ids / ws from the layer's table row (a miss: weight 0), the record (ids, weights, lat)
    -- expert cut: the host reads the record (cq 1 behind an event when the mesh has 2 CQs) and sums the misses
    experts_idx over the cached slots; the shared expert (sw1, relu^2, sw2, its all-gather)
    -- resume cut: the host's miss sum is written to host_lat [T] (card 0: the sum, card 1: zeros), cq 0
    latent all-reduce and norm of acc + host_lat; up; combine

With N38 A (tt/moe.CACHED_PRE_MIXER, the fused decode block) the mixer and its write are in the window, too.

host_lat has the layout of the experts output it is added to: fp32 TILE (this card's part; the all-reduce follows),
or when `rows_form(tp, T)` N39's rows form: row-major fp32 live rows, already the gathered parts [tp, 1, T, L] on every
card (N49's experts_idx gather). host_lat is then replicated [tp, 1, T, L] with the miss sum in part 0 (card 0's) and
zeros elsewhere, so the sum is [p0 + r, p1]: the same values the TILE form gets by adding r on card 0 before the gather.

In a capture the cuts end segments (tt/segments.SegmentRecorder); eagerly (warm-up, first runs, prefill tails) the
cut is serviced at once on cq 0. Every buffer a cut touches is persistent: the table, a record and a host_lat per row
count, all allocated at construction (the serving open, before the 8192-row fit check) for every row count 1..16 the
cached call takes (``ROW_COUNTS``; < 2 MB per card): nothing is created on first use, so no buffer lands inside the
free region a long prefill measured.

Modes:
- probe (NC95_EXPERT_CACHE_PROBE=1: all experts, expert e in slot e, the resident weights, no host work: the misses are none,
  host_lat stays zero): the bitwise gate of the segmentation (S2);
- the cache (S3, tt/cache_manager.CacheManager): K-slot weights per cached layer, the LRU policy, the decision and the
  switch to the next contents at the pass tail (deferred behind the pass's last segment), what the tail leaves at the
  pass boundary (the replayer's pass hook; an eager pass's at its first cached layer). The misses are summed on the CPU (S4: nc95/cpu over the banked host
  images, one call per cut for both cards; the replayer wakes its workers as a cut's segment is enqueued);
  NC95_EXPERT_CACHE_NO_CPU=1 drops them instead (mechanics checks).

The cut's host work (q38fn D43 / D13 / W32 ports, NC95_EXPERT_CACHE_CUT_HOST, every part on by default; bitwise the
old order): the observation and routed_done deferred behind the next segment's enqueue; the routed counts only for a
forced-warm dump; misses from a bool array per layer; host_lat's host image rewritten in place (StagedLat) and written
non-blocking; the stale image written once while the CPU workers compute (warm write).
"""

from __future__ import annotations

import time

import numpy as np
import torch
import ttnn

from models.demos.blackhole.nc95.tt import expert_cache as EC
from models.demos.blackhole.nc95.tt import segments as SG
from models.demos.blackhole.nc95.tt import short_pass as SP
from models.demos.blackhole.nc95.tt.ops import DRAM

SPEC_DEPTH = 2
ROW_COUNTS = tuple(range(1, 17))  # the cached call's row counts (moe.FUSED_ROWS), all made at open


def decode_rows(lanes: int, depth: int = SPEC_DEPTH) -> tuple[int, ...]:
    """The cached call's decode row counts for ``lanes`` lanes: b plain rows and b * (depth + 1) verify rows for every
    active-lane count b <= lanes (4 lanes: 1, 2, 3, 4, 6, 9, 12; at most 16, moe_route's record limit)."""
    rows = sorted({b for b in range(1, lanes + 1)} | {b * (depth + 1) for b in range(1, lanes + 1)})
    if rows[-1] > 16:
        raise ValueError(f"expert cache: {lanes} lanes x {depth + 1} rows = {rows[-1]} rows per call (at most 16)")
    return tuple(rows)


def rows_form(tp: int, T: int) -> bool:
    """The cached call's experts output (and so host_lat) is N39's row-major live rows, the gathered parts [tp, 1, T, L]
    of N49's in-program all-gather: MoELayer._call_cached asks for them when the latent all-reduce folds (AR_FOLD,
    SMALL_FUSED, ar_rows.admit) and experts_slots gives them on its one-program path (T <= experts_idx.MAX_ROWS = 12 since N54 S3b; 13..16 rows: TILE pieces)."""
    from models.demos.blackhole.nc95.tt import moe as MOE
    from models.demos.blackhole.nc95.tt.fused import ar_rows, experts_idx

    return bool(
        MOE.AR_FOLD
        and MOE.SMALL_FUSED
        and ar_rows.admit(T, tp)
        and T <= experts_idx.MAX_ROWS
    )


CUT_HOST_ENV = "NC95_EXPERT_CACHE_CUT_HOST"
# The cut's host work (q38fn D43 / D13 / W32 ports), each part a switch for the A/B (results bitwise either way):
#   defer   the manager's observe + routed_done (and the pass tail) run after the next segment's enqueue (D43 A)
#   used    the routed counts (np.add.at) only while a forced-warm dump is asked for (count_routed)
#   mask    misses from a bool array per layer (one numpy gather), not a set lookup per id
#   image   host_lat's host image rewritten in place (StagedLat; W32 / D13), the CPU sum into a persistent out
#   nbwrite the host_lat write non-blocking (no queue finish: the device runs on into the resume segment)
#   warm    the stale image written once while the CPU workers compute (D13 warm write; idle caller up to 10 rows)
CUT_HOST_PARTS = ("defer", "used", "mask", "image", "nbwrite", "warm")


def cut_host_from_env(env=None) -> frozenset:
    """``NC95_EXPERT_CACHE_CUT_HOST``: ``new`` / ``1`` / unset = every part, ``old`` / ``0`` = none (the S4 order),
    or a comma list of parts."""
    import os

    value = (os.environ if env is None else env).get(CUT_HOST_ENV, "").strip().lower()
    if value in ("", "1", "new", "on"):
        return frozenset(CUT_HOST_PARTS)
    if value in ("0", "old", "off"):
        return frozenset()
    parts = frozenset(p.strip() for p in value.split(",") if p.strip())
    bad = parts - set(CUT_HOST_PARTS)
    if bad:
        raise ValueError(f"{CUT_HOST_ENV}: unknown parts {sorted(bad)} (parts: {', '.join(CUT_HOST_PARTS)}; or new / old)")
    return parts


def _shards(host):
    """[(coordinate, uint8 torch view of that shard's storage)] of a host (mesh) tensor: writable, no copy."""
    import warnings

    shape = host.host_buffer().shape()
    dims = [shape[i] for i in range(shape.dims())]
    if len(dims) == 1:
        dims = [1] + dims
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for r in range(dims[0]):
            for c in range(dims[1]):
                raw = torch.from_dlpack(host.host_buffer().get_shard(ttnn.MeshCoordinate(r, c)))
                out.append(((r, c), raw.view(torch.uint8).reshape(-1)))
    return out


class StagedLat:
    """host_lat's persistent host image for one row count (q38fn W32 / D13 staged image): the cut's miss sum is copied
    straight into the image's storage (part 0; rows form: row-major [T, L]; else the fp32 TILE faces of part 0's tile
    row) instead of a torch.zeros + ttnn.from_torch per cut. ``build(t)`` makes a host image of ``t`` [tp, 1, T, L] in
    host_lat's spec (``_Rows``: ttnn.from_torch with its layout and mapper), so the views are found on whatever shards
    the mapper gives (sharded: card 0's; gathered, replicated: every card's part 0).

    Checked at construction (the open): the in-place image of a pattern (part 0 = 1..T*L) and of zeros must equal
    ``build``'s byte for byte on every shard, or ``ok`` is False and the cut keeps the per-cut image (same bytes).

    Reuse: the image is rewritten for the next cut of the same row count. A blocking write has finished its transfer
    when it returns; a non-blocking one of these few KB (never pinned host memory: that is the > 32 MB path) has copied
    the bytes into the command queue before it returns, so a rewrite never races a transfer."""

    def __init__(self, build, tp: int, T: int, latent: int, rows: bool):
        self.T, self.latent, self.rows = T, latent, rows
        self.LT = latent // 32
        self.image = build(torch.zeros(tp, 1, T, latent))
        self._dst = []
        self.ok = False
        if not rows and T > 16:  # one face row only (the cached call's T <= 16)
            return
        pattern = torch.zeros(tp, 1, T, latent)
        pattern[0, 0] = torch.arange(1, T * latent + 1, dtype=torch.float32).reshape(T, latent)
        ref = build(pattern)
        mine = dict(_shards(self.image))
        for coord, raw in _shards(ref):
            if bool(raw.view(torch.float32).ne(0).any()):
                f = mine[coord].view(torch.float32)
                if rows:
                    self._dst.append(f[: T * latent].view(T, latent))
                else:
                    self._dst.append(f[: self.LT * 1024].view(self.LT, 4, 16, 16)[:, :2, :T, :])
        if not self._dst:
            return
        self.write(pattern[0, 0].contiguous())
        same = all(torch.equal(a, b) for (_, a), (_, b) in zip(_shards(self.image), _shards(ref)))
        self.write(torch.zeros(T, latent))
        zero = all(not bool(a.any()) for _, a in _shards(self.image))
        self.ok = same and zero

    def write(self, routed: torch.Tensor) -> None:
        """routed fp32 [T, L] (contiguous) into part 0 of the image, in place."""
        if self.rows:
            for d in self._dst:
                d.copy_(routed)
        else:
            src = routed.view(self.T, self.LT, 2, 16).permute(1, 2, 0, 3)
            for d in self._dst:
                d.copy_(src)


def mesh_cqs(mesh) -> int:
    """Command queues the mesh has. runtime.open_mesh records the count it opened with (``nc95_cqs``); a mesh opened
    elsewhere (the vLLM plugin) is asked: ttnn has no query, so an event is recorded on cq 1, which a one-queue mesh
    refuses (TT_FATAL "cq_id 1 is out of range" before anything is enqueued). The answer is kept on the mesh. (Before
    T2, 12-25: a missing attribute read as 1, and the server streamed on one queue without a word.)"""
    v = getattr(mesh, "nc95_cqs", None)
    if v is None:
        import ttnn

        try:
            ttnn.event_synchronize(ttnn.record_event(mesh, cq_id=1))
            v = 2
        except RuntimeError:
            v = 1
        try:
            mesh.nc95_cqs = v
        except AttributeError:
            pass
    return int(v)


class _Rows:
    """Persistent per-row-count buffers: a record in DRAM that isn't used any more (see there), host_lat (fp32; rows form: row-major [tp, 1, T, L], replicated; else TILE,
    [1, 1, T, L] per card) and their host staging."""

    def __init__(self, mesh, tp: int, T: int, k: int, latent: int):
        from models.demos.blackhole.nc95.tt.fused import moe_route

        self.T, self.k, self.latent = T, k, latent
        self.words = moe_route.record_words(T, k, latent)
        rep = ttnn.ReplicateTensorToMesh(mesh)
        self.record = ttnn.from_torch(torch.zeros(1, 1, 1, self.words, dtype=torch.int32), dtype=ttnn.uint32,
                                      layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=rep, memory_config=DRAM)
        # Nobody writes or reads this buffer since the routes send their records to the host. It stays because nearly all weights are allocated behind the first of these, and without them
        # (220 KB for all row counts) they would move; the time of a step has depended on where they are. So taking them out is a change with its own timed comparison.
        self.host_words = torch.empty(self.words, dtype=torch.int32)  # the record on the host
        self.mapper = ttnn.ShardTensorToMesh(mesh, dim=0) if tp > 1 else None
        self.tp = tp
        self.rows = rows_form(tp, T)
        if self.rows:  # every card holds all tp parts: replicated, the miss sum in part 0
            self.mapper = rep
        self.layout = ttnn.ROW_MAJOR_LAYOUT if self.rows else ttnn.TILE_LAYOUT
        self.host_lat = ttnn.from_torch(torch.zeros(tp, 1, T, latent), dtype=ttnn.float32, layout=self.layout,
                                        device=mesh, mesh_mapper=self.mapper, memory_config=DRAM)
        self.zero_image = self.image(None)
        self.out = torch.empty(T, latent)  # the CPU sum's persistent output (copied into the image at once)
        self.staged = StagedLat(self._build, tp, T, latent, self.rows)

    def image(self, routed):
        """host_lat's host image: part 0 = routed (fp32 [T, L]; None: zeros), the other parts zeros. Sharded (one
        part per card: card 0 adds routed) or, in the rows form, replicated (every card adds routed to part 0)."""
        img = torch.zeros(self.tp, 1, self.T, self.latent)
        if routed is not None:
            img[0, 0] = routed
        return self._build(img)

    def _build(self, img):
        return ttnn.from_torch(img, dtype=ttnn.float32, layout=self.layout, mesh_mapper=self.mapper)


READ_LIMIT_S = 60.0  # for a record. A route can be behind a prompt's pass in the queue.
CPU_THREADS_ENV = "NC95_EXPERT_CACHE_CPU_THREADS"  # the CPU MoE's workers (default: nc95.cpu.moe.default_threads())


def open_cpu(root, names: dict, bits: int = 4):
    """The CPU MoE of the built cached layers (S4): ``nc95.cpu.Nc95CpuMoE`` over the banked host images (layout 2, the
    slot uploads' source: one page-cache copy), layer key = the cached ordinal, both cards' images (global ids).
    bits: of the experts' format."""
    import os

    from models.demos.blackhole.nc95.cpu.moe import Nc95CpuMoE

    env = os.environ.get(CPU_THREADS_ENV)
    stems = {o: n[: -len(".moe")] if n.endswith(".moe") else n for o, n in names.items()}
    return Nc95CpuMoE(root, layers=sorted(stems), threads=int(env) if env else None, resolver=stems.__getitem__,
                      banked=True, bits=bits)


class CachePath:
    """The cut glue between MoELayer, the segment recorder / replayer and the host (the CutPort of tt/segments)."""

    def __init__(self, m, config: EC.ExpertCacheConfig):
        why = EC.launch_support(m.tp, getattr(m, "lanes", 1))
        if why is not None:
            raise ValueError(why)
        self.m, self.config, self.mesh, self.tp = m, config, m.mesh, m.tp
        self.policy = EC.policy_from_config(config)
        blocks = EC.moe_blocks(m.d.blocks)
        self.order = self.policy.order  # table row i = cached MoE ordinal order[i]
        self.layers = {}
        for row, ordinal in enumerate(self.order):
            L = m.layers.get(blocks[ordinal])
            if L is None:  # a block subset (tests): that layer is not built
                continue
            moe = L["ffn_mod"]
            moe.cache, moe.cache_row, moe.cache_layer = self, row, ordinal
            self.layers[ordinal] = moe
        self.k, self.latent = m.d.topk_experts, m.d.latent
        self.table = self._upload_table(self.policy.table())
        from models.demos.blackhole.nc95.cpu.moe import _lib
        from models.demos.blackhole.nc95.tt import runtime as RT
        from models.demos.blackhole.nc95.tt.fused import moe_route
        from models.demos.blackhole.nc95.tt.fused.rust_toolchain import helper

        cqs = mesh_cqs(self.mesh)
        self.recorder = SG.SegmentRecorder(self.mesh, cq_id=0, overlap=cqs > 1)
        self.short = SP.ShortPass(self)
        self.replayer = SG.SegmentReplayer(self.mesh, cq_id=0, read_cq_id=1 if cqs > 1 else 0)
        m.tracer = SG.Tracer(self.mesh, self.recorder, self.replayer)
        # The library's pinned memory: a place for each cached layer (table row) and row. All are cleared from here on but those that a step has read: `taken`
        self.places = helper().HostPlaces(self.mesh, len(self.order), ROW_COUNTS[-1], moe_route.place_lines(self.latent), card=0)
        self.places.clear()
        self.taken: dict[int, int] = {}  # table rows whose record was read, and how many places it had: to clear before the next launch
        self.late = False  # after a time-out, until the cards have finished
        self._record = _lib().nc95_places_record
        RT.on_close(self.mesh, self._close_places)
        self.unread: dict[int, int] = {}  # cached layers whose route was launched or is about to be, and nobody has its record yet
        self.fences = 0  # how often a route was left unread
        self.rows = {}
        decode_rows(int(getattr(m, "lanes", 1) or 1))  # the launch's decode rows fit the record limit
        for T in ROW_COUNTS:
            self.rows[T] = _Rows(self.mesh, self.tp, T, self.k, self.latent)
        self.eager_cuts = 0
        self.observing = True  # False inside suspend() (the serving open's warm-up passes)
        self._eager_open = False  # an eager pass passed its boundary (its first cached layer) and is not done
        self._last = max(self.layers) if self.layers else None
        self.manager = None
        self.streamer = None
        self.used = None  # probe: routed counts per cached layer once count_routed() is on
        self.cpu = None
        self.cpu_calls = self.cpu_pairs = 0
        self.cpu_ns = 0
        # the cut's host parts (ns; ``cut_parts``): pre (unpack, observe, misses), kernel (= cpu_ns), post (routed_done
        # or its deferral), image, write; ``staged_fallback``: row counts whose StagedLat check failed (per-cut image)
        self.part_ns = dict.fromkeys(("pre", "kernel", "post", "image", "write"), 0)
        self.part_cuts = 0
        self.staged_fallback = sorted(T for T, b in self.rows.items() if not b.staged.ok)
        self._counting = False
        self.load_parts = {}  # seconds (model.load_parts)
        if not config.probe:
            from models.demos.blackhole.nc95.tt import cache_manager as CM

            names = CM.image_names(m, sorted(self.layers))
            images = CM.Images(CM.image_root(self.tp, config.experts), names, self.tp, config.bits)
            if not config.no_cpu:
                self.cpu = open_cpu(images.root, names, config.bits)
                self.replayer.wake = self.cpu.wake
            t0 = time.time()
            self.manager = CM.CacheManager(self, images, cpu=self.cpu)
            self.load_parts["cached experts"] = time.time() - t0
            self.manager.before_switch = self.replayer.mark_result
            if config.stream:  # S5: the streamed layers' bank buffers and host images, made now (the open)
                from models.demos.blackhole.nc95.tt import stream as ST

                missing = [o for o, moe in self.layers.items() if not moe.streamed]
                if missing:
                    raise ValueError(f"expert cache: cached layers {missing} hold full weights with streaming on")
                ST.require_stream_launch(cqs, len(self.layers), self.tp, bits=config.bits)
                t0 = time.time()
                self.streamer = ST.Streamer(self.mesh, self.tp, images, sorted(self.layers), 1 if cqs > 1 else 0)
                self.load_parts["host copies of the experts"] = time.time() - t0
                RT.on_close(self.mesh, self.close)  # fence + release the pinned host tensors before the mesh closes
            self.manager.tail_cq = 1 if cqs > 1 else None
            self.replayer.pass_hooks.append(self._replay_boundary)
        self.set_cut_host(cut_host_from_env())

    def set_cut_host(self, parts) -> None:
        """The cut's host-work parts (``CUT_HOST_PARTS``; tools switch them between arms of one open)."""
        parts = frozenset(parts)
        bad = parts - set(CUT_HOST_PARTS)
        if bad:
            raise ValueError(f"cut host parts {sorted(bad)} unknown")
        self.cut_host = parts
        if self.manager is not None:
            self.manager.count_used = self._counting or "used" not in parts
            self.manager.mask_arrays = "mask" in parts

    # ------------------------------------------------------------------------------------------- S5 streaming
    def prompt_begin(self, passes) -> None:
        """A prefill pass (> 16 rows) starts. passes: (row form, rows in front, new rows) of each prompt whose passes run in lockstep (SP1). Few new
        rows take the short way (tt/short_pass); else the first two streamed layers' uploads go in now."""
        if not self.short.begin(passes) and self.streamer is not None:
            self.streamer.begin(len(passes))

    def stream_weights(self, moe):
        """The streamed layer's full (w1, w2) for its grouped experts (queue 0 waits for its upload)."""
        if self.streamer is None:
            raise RuntimeError(f"expert cache: layer {moe.cache_layer} is streamed but the cache does not stream")
        return self.streamer.weights(moe.cache_layer)

    def stream_done(self, moe) -> None:
        self.streamer.done(moe.cache_layer)

    def count_routed(self) -> None:
        """Count the routed experts of every serviced cut (outside suspend()) for a forced warm dump (``forced_ranks``):
        a frozen rerun from it has no misses while ``forced_fit`` is at most the slots. Probe (S3 job 1): the path counts them;
        the cache: the manager's counts (off by default since the cut host work). No device work; the bits are
        unchanged."""
        self._counting = True
        if self.manager is not None:
            self.manager.count_used = True
            return
        self.used = {o: np.zeros(EC.ROUTED_EXPERTS, dtype=np.int64) for o in self.policy.order}

    def forced_ranks(self) -> dict:
        from models.demos.blackhole.nc95.tt import cache_manager as CM

        if self.manager is not None:
            return self.manager.forced_ranks()
        return CM.forced_ranks(self.used, self.policy)

    def forced_fit(self) -> dict:
        from models.demos.blackhole.nc95.tt import cache_manager as CM

        if self.manager is not None:
            return self.manager.forced_fit()
        return CM.forced_fit(self.used, self.policy)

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
        """[1, n, 512] uint16 -> the same on every card, row-major (page = one layer's row)."""
        t = torch.as_tensor(table.astype(np.int32)).expand(self.tp, -1, -1).contiguous()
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
            n += b.words * 4 + (b.T if b.rows else -(-b.T // 32) * 32) * self.latent * 4 * (self.tp if b.rows else 1)
        return n

    # ------------------------------------------------------------------------------------------- MoELayer hooks
    def remap(self, moe, T: int, lat):
        from models.demos.blackhole.nc95.tt.fused import moe_route

        if self.manager is not None and self.observing and not self.recorder.capturing and not self._eager_open:
            self.manager.boundary(None)  # an eager pass: its boundary before its first cached layer reads the table
            self._eager_open = True
        if not self.recorder.capturing:
            self._expect((moe.cache_layer,))
        return moe_route.Remap(self.table, moe.cache_row, None, lat, host=lambda row: self.places.at(moe.cache_row, row))

    def host_lat(self, T: int, acc):
        """host_lat in the layout of acc (the experts output): the rows form's gathered parts, or this card's in TILE."""
        from models.demos.blackhole.nc95.tt.fused import ar_rows

        b = self.buffers(T)
        rows = ar_rows.is_rows(acc)
        assert b.rows == rows == (int(tuple(acc.shape)[0]) > 1), (T, b.rows, rows, tuple(acc.shape))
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
    sends = True  # the routes write their records to the host's memory themselves (the library's HostPlaces), so a capture goes on behind them

    def expect(self, cuts) -> None:
        """Before a replay with these cuts goes in"""
        self._expect([cut.layer for cut in cuts])

    def _expect(self, layers) -> None:
        """These layers' routes are about to be launched. Nothing of the last ones may still be on its way, or it would be taken for the new ones'. They have been read, as a cut is serviced
        before anything else goes in; if something failed in between, the cards finish first."""
        if self.unread:
            self.fences += 1
            self.places.over()  # waits for the cards
            self.places.clear()
            self.late = False
            self.taken.clear()
            self.unread.clear()
        for layer in layers:
            row = self.layers[layer].cache_row
            self._clear(row)
            self.unread[layer] = row

    def _clear(self, row: int) -> None:
        """The places that the last read took, once: after a failed step this can come a second time, when the next route may have sent its flags already"""
        rows = self.taken.pop(row, 0)
        if rows:
            self.places.clear(row, rows)

    def read(self, cut, cq_id: int) -> torch.Tensor:
        """The record as soon as the layer's route has sent it. The queue doesn't matter."""
        out, row, rows = self.buffers(cut.rows).host_words, self.unread[cut.layer], cut.rows
        try:
            words = self.places.wait(row, READ_LIMIT_S, rows)
        except TimeoutError as e:
            self.late = True
            raise SG.SegmentError(f"expert cache: no record of cached layer {cut.layer} ({rows} rows), {e}. The next step waits until the cards have finished; if they never do, close them and open them again") from e
        self.taken[row] = rows
        self._record(words.ctypes.data, rows, words.strides[0], self.latent * 2, self.k, out.data_ptr())
        del self.unread[cut.layer]
        self.replayer.defer(lambda: self._clear(row))  # for the next launch, while the cards work on the next segment
        return out

    def compute(self, cut, words: torch.Tensor, replayer):
        """The miss sum fp32 [T, L], or None (no misses: host_lat is written with zeros). Probe: never a miss. The
        cache: the pass's observation, the misses under the host's masks (S4: their CPU sum; S3: dropped), the pass
        close at the last cached layer, whose tail work is deferred behind the pass's last segment."""
        from models.demos.blackhole.nc95.tt.fused import moe_route

        self.trace_marks = (0, 0, 0)
        mgr = self.manager
        if mgr is not None:
            clock = time.perf_counter_ns
            t0 = clock()
            parts, layer, observing = self.cut_host, cut.layer, self.observing
            defer = observing and "defer" in parts
            ids_t, ws, lat = moe_route.unpack_record(words, cut.rows, self.k, self.latent)
            ids = ids_t.numpy()  # a copy (int64): a deferred observe does not read the record view
            if observing and not defer:
                mgr.observe(layer, ids)
            miss = mgr.misses(layer, ids)
            pairs = int(np.count_nonzero(miss))
            routed = None
            t1 = t2 = clock()
            if pairs and self.cpu is None:
                mgr.dropped_misses += pairs  # NC95_EXPERT_CACHE_NO_CPU=1 (mechanics checks)
            elif pairs:
                # S4: one call for both cards' misses (global ids; the slot weights and lat as the device read them)
                kw = {}
                if "image" in parts:
                    b = self.buffers(cut.rows)
                    kw["out"] = b.out
                    if "warm" in parts and b.staged.ok:
                        kw["during"] = self._warm_write(b, replayer.cq_id, "nbwrite" not in parts)
                t1 = clock()
                routed = self.cpu.routed(layer, lat, ids_t, ws, miss=torch.from_numpy(miss), **kw)
                t2 = clock()
                self.cpu_ns += t2 - t1
                self.cpu_calls += 1
                self.cpu_pairs += pairs
            if observing:
                if defer:  # D43 A: nothing on the device waits for the observation; under the next segment
                    def bookkeeping(mgr=mgr, layer=layer, ids=ids):
                        mgr.observe(layer, ids)
                        mgr.routed_done(layer)

                    replayer.defer(bookkeeping)
                else:
                    mgr.routed_done(layer)
                if layer == self._last:
                    # behind the last segment of a replay the tail switches the contents, too; an eager pass's deferred work
                    # runs as this cut ends, with the layer's experts still to come
                    replayer.defer(lambda: mgr.pass_tail(switch=True) if replayer.at_end else mgr.pass_tail())
            t3 = clock()
            self.trace_marks = (t1, t2, pairs) if routed is not None else (0, 0, pairs)  # SegmentReplayer.cut_trace
            p = self.part_ns
            p["pre"] += t1 - t0
            p["kernel"] += t2 - t1
            p["post"] += t3 - t2
            self.part_cuts += 1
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

    @staticmethod
    def _warm_write(b, cq_id: int, blocking: bool):
        """D13 warm write: host_lat written once from the staged image's previous contents while the CPU workers
        compute (the caller idles up to 10 rows: N37 DEFAULT_CALLER_IDLE_ROWS); the real write follows on the same
        queue before the resume segment, so the device only ever adds the new sum. Warms this thread's write path."""
        image, target = b.staged.image, b.host_lat
        return lambda: ttnn.copy_host_to_device_tensor(image, target, cq_id=cq_id, blocking=blocking)

    def write(self, cut, routed, cq_id: int) -> None:
        clock = time.perf_counter_ns
        t0 = clock()
        b = self.buffers(cut.rows)
        parts = self.cut_host
        if routed is None:
            img = b.zero_image
        elif "image" in parts and b.staged.ok:
            b.staged.write(routed)
            img = b.staged.image
        else:
            img = b.image(routed)
        t1 = clock()
        self.trace_image_ns = t1
        ttnn.copy_host_to_device_tensor(img, b.host_lat, cq_id=cq_id, blocking="nbwrite" not in parts)
        t2 = clock()
        self.part_ns["image"] += t1 - t0
        self.part_ns["write"] += t2 - t1

    def cut_parts(self) -> dict:
        """Mean host microseconds per cut of the manager's cuts: pre, kernel (per cut, misses or not), post, image,
        write; the replayer's deferred work per cut; cuts."""
        n = max(1, self.part_cuts)
        out = {k: round(v / 1e3 / n, 2) for k, v in self.part_ns.items()}
        out["deferred"] = round(self.replayer.counters.deferred_ns / 1e3 / n, 2)
        out["cuts"] = self.part_cuts
        return out

    def reset_parts(self) -> None:
        self.part_ns = dict.fromkeys(self.part_ns, 0)
        self.part_cuts = 0
        self.replayer.counters.deferred_ns = 0

    def summary(self) -> dict:
        return {"probe": self.config.probe, "slots": self.config.slots, "half_slots": self.config.half_slots, "cached": list(self.order),
                "built": sorted(self.layers), "cqs": mesh_cqs(self.mesh), "overlap": self.recorder.overlap,
                "rows": sorted(self.rows), "bytes_per_card": self.bytes_per_card(), "eager_cuts": self.eager_cuts,
                "cut_host": sorted(self.cut_host), "cut_parts": self.cut_parts(), "staged_fallback": self.staged_fallback,
                "replay": self.replayer.counters.snapshot(),
                "cache": None if self.manager is None else self.manager.summary(),
                "short": self.short.summary(),
                "stream": None if self.streamer is None else self.streamer.summary(),
                "cpu": None if self.cpu is None else {"threads": self.cpu.threads, "calls": self.cpu_calls,
                                                      "pairs": self.cpu_pairs, "ms": round(self.cpu_ns / 1e6, 3)}}

    def _close_places(self) -> None:
        """Before the mesh closes, when no recording runs again. After a time-out the memory stays until the process ends, as the card could still write there, and waiting for it may not end."""
        if not self.late:
            self.places.close()

    def close(self) -> None:
        self.short.close()
        self._close_places()
        if self.streamer is not None:
            self.streamer.close()
            self.streamer = None
        if self.manager is not None:
            self.manager.close()
            self.manager = None
        if self.cpu is not None:
            self.replayer.wake = None
            self.cpu.close()
            self.cpu = None
