# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 N38 S5: streamed prefill of the cached MoE layers (q38fn's streamed prefill, banked form).

With the expert cache on (not the probe), a cached layer holds only its K slots on the device; its full banked weights
(``(w1, w2)``, 0.906 GB per card with bf4, 1.711 with bf8) are not loaded. A prefill pass (rows > 16: the grouped experts) needs every expert of
every layer, so the cached layers' full weights stream through two full-layer bank buffers per card:

- **open**: the two buffer pairs are allocated with the resident layers' banked layout (``xlayout.bank_buffer``, each card's
  half of all 512 experts), and one host tensor per cached layer and matrix holds the layer's banked image (``tt/banked_host``: read
  once from the image files, every byte to the card that has it; host memory per layer for both cards: 1.81 GB with bf4, 3.42 with bf8). Nothing is allocated later.
- **a pass**: ``begin()`` (the model's forward of > 16 rows) enqueues the uploads of the first two cached layers on the
  upload queue (cq 1 with two CQs); at cached layer j, ``weights()`` makes queue 0 wait for layer j's upload and hands
  buffer j % 2 to the grouped experts; ``done()`` records queue 0's event after them and enqueues layer j + 2's upload
  into the same buffer behind that event. With one CQ the uploads are queue 0 work in order (no events).
- A buffer that already holds the layer (<= 2 cached layers, or a repeat) is not uploaded again.

Bitwise: the buffers hold the resident layout's bytes, so the grouped experts compute what the resident layer does.

Uploads (q38fn PU1b, ``qwen38_flash_next/ttnn/stream_upload.py``; note ``2026-12-09 - q38fn prefill upload overlap``):
a > 32 MB ``copy_host_to_device_tensor`` pins the host shard and, blocking, holds the host (and the mesh lock both
queues share) for the whole transfer; so the cq 1 writes are ``blocking=False`` (``NC95_EXPERT_CACHE_STREAM_ASYNC``,
default on; a ttnn without ``blocking=`` keeps blocking writes, one log line). The events order the device exactly as
with blocking writes (the same calls in the same order, tests). The host tensors are this object's for the process
(pinned once: the open pre-pins every layer, ~80 ms each, so the first prompt does not pay it; the pinned cache limit
``TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES`` must cover ``host_bytes()``, see :func:`pinned_cache_bytes`). A cq 1
fence (host waits for the last upload) ends each pass and :meth:`close`, which then releases the host tensors while
the queues are alive (q38fn: a pin's barrier event drained after the mesh closed aborts with ``cq_id 1 is out of
range``); ``runtime.close_mesh`` runs the cache's close first.

``NC95_EXPERT_CACHE_STREAM_BREAK`` (sensitivity control only, q38fn PU1_BREAK): ``upload`` drops queue 0's wait for a
layer's upload, ``free`` drops an upload's wait for the buffer's last reader; a check must see the output change.
"""

from __future__ import annotations

import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

KINDS = ("w1", "w2")
STREAM_BUFFERS = 2
ASYNC_ENV = "NC95_EXPERT_CACHE_STREAM_ASYNC"  # 1 (default): cq 1 uploads blocking=False; 0: blocking writes
BREAK_ENV = "NC95_EXPERT_CACHE_STREAM_BREAK"  # sensitivity control: "upload" | "free" (drops that wait)
_LOGGED: list = []


def async_from_env(environ=None) -> bool:
    v = (os.environ if environ is None else environ).get(ASYNC_ENV, "1").strip().lower()
    if v in ("1", "on", "true", ""):
        return True
    if v in ("0", "off", "false"):
        return False
    raise ValueError(f"{ASYNC_ENV} must be 0 or 1, got {v!r}")


def break_from_env(environ=None) -> str | None:
    v = (os.environ if environ is None else environ).get(BREAK_ENV, "").strip().lower()
    if v in ("", "0", "none"):
        return None
    if v not in ("upload", "free"):
        raise ValueError(f"{BREAK_ENV} must be upload or free, got {v!r}")
    return v


def nonblocking_upload_supported() -> bool:
    """q38fn ``nonblocking_upload_supported``: the loaded ttnn's ``copy_host_to_device_tensor`` takes ``blocking=``."""
    import ttnn

    fn = getattr(getattr(getattr(ttnn, "_ttnn", None), "operations", None), "core", None)
    fn = getattr(fn, "copy_host_to_device_tensor", None)
    ok = "blocking" in (getattr(fn, "__doc__", None) or "").split("\n", 1)[0]
    if not ok and not _LOGGED:
        _LOGGED.append(True)
        from loguru import logger

        logger.info("nc95: this ttnn's copy_host_to_device_tensor has no blocking= argument; streamed uploads block")
    return ok


def pinned_cache_bytes(cached_layers: int, margin_layers: int = 2, bits: int = 4) -> int:
    """TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES for ``cached_layers`` streamed layers (both cards' host images of w1
    and w2) plus a margin, rounded up to a GiB (q38fn qwen38_pinned_cache.sh's rule). 14 layers of bf4: 27 GiB.
    bits: of the experts' format."""
    from models.demos.blackhole.nc95.tt import banked_host as BH

    per_layer = 2 * sum(BH.matrix_layout(k, bits=bits).image_bytes for k in KINDS)
    n = (cached_layers + margin_layers) * per_layer
    return -(-n // (1 << 30)) << 30


PINNED_ENV = "TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES"
TT_DEFAULT_PINNED = 4 << 30  # tt-metal rtoptions' default (tt_metal/llrt/rtoptions.hpp)


def host_bytes_for(layers: int, tp: int, bits: int = 4) -> int:
    """Streamer.host_bytes() before the Streamer exists: ``layers`` cached layers' w1 + w2 banked images per card"""
    from models.demos.blackhole.nc95.tt import banked_host as BH

    return int(layers) * int(tp) * sum(BH.matrix_layout(k, bits=bits).image_bytes for k in KINDS)


def pinned_limit_bytes(environ=None) -> int:
    """The pinned-memory cache limit this process runs with (tt-metal reads the variable; unset: its 4 GiB)"""
    v = ((os.environ if environ is None else environ).get(PINNED_ENV) or "").strip()
    return int(v, 0) if v else TT_DEFAULT_PINNED


def require_stream_launch(cqs: int, layers: int, tp: int, environ=None, bits: int = 4) -> None:
    """N38 (T2, 12-25): streaming with one command queue or a pinned cache below the host images does not fail, it
    slows every prompt pass (T2: the server's mesh had one queue and the 4 GiB default: ~1.05 s more per pass, 35 s on
    a 250k prompt). Refuse the open instead, naming the settings."""
    if int(cqs) < 2:
        raise ValueError(
            f"expert cache streaming needs 2 command queues (uploads on cq 1 under cq 0's prefill); this mesh has "
            f"{int(cqs)}. vLLM: additional_config tt.num_command_queues = 2 (nc95_vllm_serve.sh sets it with "
            f"NC95_EXPERT_CACHE on); tools: tt/runtime.open_mesh opens 2 with the cache on")
    need, have = host_bytes_for(layers, tp, bits), pinned_limit_bytes(environ)
    if have < need:
        raise ValueError(
            f"expert cache streaming pins {need / 2**30:.1f} GiB of host images ({layers} layers x {tp} cards) but "
            f"{PINNED_ENV} is {have / 2**30:.1f} GiB: the pins would be evicted and redone every pass. Set it to at "
            f"least {need} (stream.pinned_cache_bytes({layers}, bits={bits}) = {pinned_cache_bytes(layers, bits=bits)}; nc95_vllm_serve.sh "
            f"sets it with NC95_EXPERT_CACHE on)")


def host_image(tp: int, lay):
    """A host tensor of the bank buffer spec of ``lay`` (``xlayout.Layout``) and its per-card writable uint8 views
    (bank-major, ``banked_host``'s image order): ``xcache.banked_twin`` without the device buffer."""
    import torch
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import xcache as XC
    from models.demos.blackhole.nc95.tt.fused import xlayout as XL

    per_bank = lay.bank_units * lay.unit_tiles
    shape = (1, 1, 32, 32 * per_bank * XC.BANKS)
    shards = [ttnn.from_torch(torch.zeros(shape, dtype=torch.bfloat16), dtype=XL.DTYPE[lay.bits], layout=ttnn.TILE_LAYOUT)
              for _ in range(tp)]
    host = ttnn.from_host_shards(shards, ttnn.MeshShape(1, tp)) if tp > 1 else shards[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        views = [XC._writable(host, d) for d in range(tp)]
    return host, views


class Plan:
    """The pass protocol without the device (tests): which upload goes into which buffer and what waits for what.
    ``order``: the cached ordinals in forward order. Actions are appended to ``log`` as tuples:
    ("upload", j, buffer, wait_free) | ("wait_upload", j) | ("free", buffer)."""

    def __init__(self, order):
        self.order = list(order)
        self.pos = {o: j for j, o in enumerate(self.order)}
        self.owner = [None] * STREAM_BUFFERS  # ordinal whose bytes are (or will be) in the buffer
        self.used = [False] * STREAM_BUFFERS  # a MoE read the buffer since its last upload (an upload must wait)
        self.issued: dict[int, bool] = {}  # j -> uploaded in this pass (False: already resident)
        self.users = 1  # prompts that read every layer of this pass (SP1: a group in lockstep)
        self.reads: dict[int, int] = {}  # j -> done() calls of the pass's users so far (users > 1)
        self.log: list[tuple] = []

    def begin(self, users: int = 1) -> None:
        self.issued = {}
        self.users, self.reads = int(users), {}
        for j in range(min(STREAM_BUFFERS, len(self.order))):
            self.issue(j)

    def issue(self, j: int) -> None:
        if j in self.issued or j >= len(self.order):
            return
        b = j % STREAM_BUFFERS
        if self.owner[b] == self.order[j]:
            self.issued[j] = False
            return
        self.log.append(("upload", j, b, self.used[b]))
        self.owner[b], self.used[b] = self.order[j], False
        self.issued[j] = True

    def weights(self, ordinal: int) -> int:
        j = self.pos[ordinal]
        if j not in self.issued:  # no begin() (a pass the model did not announce): upload now
            self.issue(j)
        if self.issued[j]:
            self.log.append(("wait_upload", j))
        return j % STREAM_BUFFERS

    def done(self, ordinal: int) -> bool:
        """one user has read the layer; its last user frees the buffer for the next upload. Returns whether it did."""
        j = self.pos[ordinal]
        if self.users > 1:
            self.reads[j] = self.reads.get(j, 0) + 1
            if self.reads[j] < self.users:
                return False
        b = j % STREAM_BUFFERS
        self.used[b] = True
        self.log.append(("free", b))
        self.issue(j + STREAM_BUFFERS)
        return True


class Streamer:
    """The device side of :class:`Plan` (see the module docstring). ``images``: ``cache_manager.Images`` of the cached
    layers; ``order``: their ordinals in forward order; ``upload_cq``: 1 with two CQs, else 0."""

    def __init__(self, mesh, tp: int, images, order, upload_cq: int, threads: int = 8, *, nonblocking=None,
                 prepin: bool = True) -> None:
        from models.demos.blackhole.nc95.tt import banked_host as BH
        from models.demos.blackhole.nc95.tt import cache_manager as CM
        from models.demos.blackhole.nc95.tt.fused import xlayout as XL

        self.mesh, self.tp, self.images, self.cq = mesh, int(tp), images, int(upload_cq)
        self.plan = Plan(order)
        self.lay = {k: CM.device_layout(k, BH.ALL_EXPERTS, images.bits) for k in KINDS}
        # device: the two buffer pairs, allocated now (the open), never again
        self.buffers = [{k: XL.Banked(XL.bank_buffer(self.lay[k], mesh), self.lay[k]) for k in KINDS}
                        for _ in range(STREAM_BUFFERS)]
        # host: every cached layer's images, read once
        self.host = {}
        jobs = []
        for o in self.plan.order:
            self.host[o] = {}
            for k in KINDS:
                host, views = host_image(self.tp, self.lay[k])
                self.host[o][k] = host
                jobs += [(o, k, file, [memoryview(v) for v in views]) for file in range(self.tp)]
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(self._read, jobs))
        self._init_state(nonblocking)
        if prepin:
            self.prepin()

    def _init_state(self, nonblocking=None) -> None:
        self._up_ev: dict[int, object] = {}
        self._free_ev: list = [None] * STREAM_BUFFERS
        self._last_up = None  # the last cq 1 upload event not yet fenced
        self.uploads = 0
        self.passes = 0
        self.fences = 0
        self.upload_host_ns = 0  # host time inside the upload calls (all passes)
        self.pass_upload_ms: list[float] = []  # per pass
        self._pass_ns = 0
        self.breaks = break_from_env()
        if nonblocking is None:
            nonblocking = async_from_env()
        self.nonblocking = bool(nonblocking) and self.cq != 0 and nonblocking_upload_supported()

    def _copy(self, host, dev) -> None:
        import time

        import ttnn

        t0 = time.perf_counter_ns()
        if self.nonblocking:
            ttnn.copy_host_to_device_tensor(host, dev, cq_id=self.cq, blocking=False)
        else:
            ttnn.copy_host_to_device_tensor(host, dev, cq_id=self.cq)
        dt = time.perf_counter_ns() - t0
        self.upload_host_ns += dt
        self._pass_ns += dt

    def prepin(self) -> None:
        """Upload every streamed layer once at the open (pins its host tensors: ~80 ms each the first time), in order
        into buffer j % 2 on the upload queue (nothing reads the buffers yet), then fence. The buffers end up holding
        the last two layers (the plan knows)."""
        import ttnn

        p = self.plan
        for j, o in enumerate(p.order):
            for k in KINDS:
                self._copy(self.host[o][k], self.buffers[j % STREAM_BUFFERS][k].t)
            p.owner[j % STREAM_BUFFERS], p.used[j % STREAM_BUFFERS] = o, False
        if p.order and self.cq != 0:
            self._last_up = ttnn.record_event(self.mesh, cq_id=self.cq)
        self.fence()
        self.prepin_ms = self.upload_host_ns / 1e6
        self.upload_host_ns, self._pass_ns = 0, 0

    def _read(self, job) -> None:
        """All experts of one of the layer's files, half of each to a card"""
        from models.demos.blackhole.nc95.tt import banked_host as BH

        o, k, file, views = job
        BH.read_halves(self.images.fd(o, k, file), k, 0, BH.CARD_EXPERTS, views, file * BH.CARD_EXPERTS, BH.ALL_EXPERTS, self.lay[k].bits)

    def _image_bytes(self) -> int:
        """one layer's w1 + w2 banked images per card (self.lay holds xlayout.Layout, which has no image_bytes: the
        same fields through banked_host.Layout's math)"""
        from models.demos.blackhole.nc95.tt import banked_host as BH

        return sum(BH.Layout(*(getattr(self.lay[k], f) for f in ("E", "KT", "NT", "BW", "KS", "order", "bits"))).image_bytes
                   for k in KINDS)

    def bytes_per_card(self) -> int:
        return STREAM_BUFFERS * self._image_bytes()

    def host_bytes(self) -> int:
        return len(self.plan.order) * self.tp * self._image_bytes()

    # -- the pass protocol: Plan's actions on the device
    def _apply(self, start: int) -> None:
        import ttnn

        two = self.cq != 0
        for act in self.plan.log[start:]:
            if act[0] == "upload":
                _, j, b, wait_free = act
                if two and wait_free and self._free_ev[b] is not None and self.breaks != "free":
                    ttnn.wait_for_event(self.cq, self._free_ev[b])
                o = self.plan.order[j]
                for k in KINDS:
                    self._copy(self.host[o][k], self.buffers[b][k].t)
                self._up_ev[j] = ttnn.record_event(self.mesh, cq_id=self.cq) if two else None
                self._last_up = self._up_ev[j] if two else self._last_up
                self.uploads += 1
            elif act[0] == "wait_upload":
                ev = self._up_ev.pop(act[1], None)
                if ev is not None and self.breaks != "upload":
                    ttnn.wait_for_event(0, ev)
            elif act[0] == "free":
                self._free_ev[act[1]] = ttnn.record_event(self.mesh, cq_id=0) if two else None
        del self.plan.log[:]

    def fence(self) -> None:
        """Host waits until the upload queue has passed every upload so far (a failed transfer surfaces here)."""
        import ttnn

        ev, self._last_up = self._last_up, None
        if ev is not None:
            ttnn.event_synchronize(ev)
            self.fences += 1

    def begin(self, users: int = 1) -> None:
        """users: the prompts whose passes run in lockstep and read each layer once each (SP1)"""
        self.fence()  # a pass that ended by an exception may have left uploads unfenced
        self.passes += 1
        self._pass_ns = 0
        self.plan.begin(users)
        self._apply(0)

    def weights(self, ordinal: int):
        b = self.plan.weights(ordinal)
        self._apply(0)
        return self.buffers[b]["w1"], self.buffers[b]["w2"]

    def done(self, ordinal: int) -> None:
        if not self.plan.done(ordinal):
            return  # another prompt of the group still reads this layer
        self._apply(0)
        if self.plan.pos[ordinal] == len(self.plan.order) - 1:  # the pass's last streamed layer: the cq 1 fence
            self.fence()
            self.pass_upload_ms.append(self._pass_ns / 1e6)

    def summary(self) -> dict:
        last = self.pass_upload_ms[-8:]
        return {"buffers_gb_per_card": round(self.bytes_per_card() / 1e9, 3), "host_gb": round(self.host_bytes() / 1e9, 2),
                "uploads": self.uploads, "passes": self.passes, "upload_cq": self.cq, "nonblocking": self.nonblocking,
                "fences": self.fences, "prepin_ms": round(getattr(self, "prepin_ms", 0.0), 1),
                "upload_host_ms": round(self.upload_host_ns / 1e6, 2), "pass_upload_host_ms": [round(x, 2) for x in last],
                "breaks": self.breaks}

    def close(self) -> None:
        """Fence, release the host tensors (their pins drain completed events while the queues are alive), then the
        buffers; even if the fence raises."""
        import ttnn

        try:
            self.fence()
        finally:
            self.host = {}
            for pair in self.buffers:
                for k in KINDS:
                    ttnn.deallocate(pair[k].t)
            self.buffers = []
