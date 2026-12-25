# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 N38 S5: streamed prefill of the cached MoE layers (q38fn's streamed prefill, banked form).

With the expert cache on (not the probe), a cached layer holds only its K slots on the device; its full banked weights
(``(w1, w2)``, 0.906 GB per card) are not loaded. A prefill pass (rows > 16: the grouped experts) needs every expert of
every layer, so the cached layers' full weights stream through two full-layer bank buffers per card:

- **open**: the two buffer pairs are allocated with the resident layers' banked layout (``xlayout.bank_buffer``, E =
  256), and one host tensor per cached layer and matrix holds the layer's banked image (``tt/banked_host``: the same
  bytes, read once from the image files; host memory 1.81 GB per layer for both cards). Nothing is allocated later.
- **a pass**: ``begin()`` (the model's forward of > 16 rows) enqueues the uploads of the first two cached layers on the
  upload queue (cq 1 with two CQs); at cached layer j, ``weights()`` makes queue 0 wait for layer j's upload and hands
  buffer j % 2 to the grouped experts; ``done()`` records queue 0's event after them and enqueues layer j + 2's upload
  into the same buffer behind that event. With one CQ the uploads are queue 0 work in order (no events).
- A buffer that already holds the layer (<= 2 cached layers, or a repeat) is not uploaded again.

Bitwise: the buffers hold the resident layout's bytes, so the grouped experts compute what the resident layer does.
"""

from __future__ import annotations

import os
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np

KINDS = ("w1", "w2")
STREAM_BUFFERS = 2


def host_image(tp: int, lay):
    """A host tensor of the bank buffer spec of ``lay`` (``xlayout.Layout``) and its per-card writable uint8 views
    (bank-major, ``banked_host``'s image order): ``xcache.banked_twin`` without the device buffer."""
    import torch
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import xcache as XC

    per_bank = lay.bank_units * lay.unit_tiles
    shape = (1, 1, 32, 32 * per_bank * XC.BANKS)
    shards = [ttnn.from_torch(torch.zeros(shape, dtype=torch.bfloat16), dtype=ttnn.bfloat4_b, layout=ttnn.TILE_LAYOUT)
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
        self.log: list[tuple] = []

    def begin(self) -> None:
        self.issued = {}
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

    def done(self, ordinal: int) -> None:
        j = self.pos[ordinal]
        b = j % STREAM_BUFFERS
        self.used[b] = True
        self.log.append(("free", b))
        self.issue(j + STREAM_BUFFERS)


class Streamer:
    """The device side of :class:`Plan` (see the module docstring). ``images``: ``cache_manager.Images`` of the cached
    layers; ``order``: their ordinals in forward order; ``upload_cq``: 1 with two CQs, else 0."""

    def __init__(self, mesh, tp: int, images, order, upload_cq: int, threads: int = 8) -> None:
        from models.demos.blackhole.nc95.tt.fused import xlayout as XL

        self.mesh, self.tp, self.images, self.cq = mesh, int(tp), images, int(upload_cq)
        self.plan = Plan(order)
        self.lay = {k: XL.Layout(*(getattr(images.lay[k], f) for f in ("E", "KT", "NT", "BW", "KS", "order")))
                    for k in KINDS}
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
                for d in range(self.tp):
                    jobs.append((o, k, d, views[d]))
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(self._read, jobs))
        self._up_ev: dict[int, object] = {}
        self._free_ev: list = [None] * STREAM_BUFFERS
        self.uploads = 0
        self.passes = 0

    def _read(self, job) -> None:
        o, k, d, view = job
        n = view.size
        fd = os.open(self.images.path(o, k, d), os.O_RDONLY)
        try:
            mv, done = memoryview(view), 0
            while done < n:
                got = os.preadv(fd, [mv[done:]], done)
                if got <= 0:
                    raise OSError(f"stream: short read of {self.images.path(o, k, d)} at {done} of {n}")
                done += got
        finally:
            os.close(fd)

    def bytes_per_card(self) -> int:
        return STREAM_BUFFERS * sum(self.lay[k].image_bytes for k in KINDS)

    def host_bytes(self) -> int:
        return len(self.plan.order) * self.tp * sum(self.lay[k].image_bytes for k in KINDS)

    # -- the pass protocol: Plan's actions on the device
    def _apply(self, start: int) -> None:
        import ttnn

        two = self.cq != 0
        for act in self.plan.log[start:]:
            if act[0] == "upload":
                _, j, b, wait_free = act
                if two and wait_free and self._free_ev[b] is not None:
                    ttnn.wait_for_event(self.cq, self._free_ev[b])
                o = self.plan.order[j]
                for k in KINDS:
                    ttnn.copy_host_to_device_tensor(self.host[o][k], self.buffers[b][k].t, cq_id=self.cq)
                self._up_ev[j] = ttnn.record_event(self.mesh, cq_id=self.cq) if two else None
                self.uploads += 1
            elif act[0] == "wait_upload":
                ev = self._up_ev.pop(act[1], None)
                if ev is not None:
                    ttnn.wait_for_event(0, ev)
            elif act[0] == "free":
                self._free_ev[act[1]] = ttnn.record_event(self.mesh, cq_id=0) if two else None
        del self.plan.log[:]

    def begin(self) -> None:
        self.passes += 1
        self.plan.begin()
        self._apply(0)

    def weights(self, ordinal: int):
        b = self.plan.weights(ordinal)
        self._apply(0)
        return self.buffers[b]["w1"], self.buffers[b]["w2"]

    def done(self, ordinal: int) -> None:
        self.plan.done(ordinal)
        self._apply(0)

    def summary(self) -> dict:
        return {"buffers_gb_per_card": round(self.bytes_per_card() / 1e9, 3), "host_gb": round(self.host_bytes() / 1e9, 2),
                "uploads": self.uploads, "passes": self.passes, "upload_cq": self.cq}

    def close(self) -> None:
        import ttnn

        for pair in self.buffers:
            for k in KINDS:
                ttnn.deallocate(pair[k].t)
        self.buffers = []
        self.host = {}
