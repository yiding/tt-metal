# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prompt passes of few new rows without the uploads of whole layers (note "2026-12-30 - nc95 short prompt path").

A layer with an expert cache has only a part of its experts on the cards. A long pass brings all of them there (tt/stream.py), which takes about 0.3 s
however few the rows are. A pass of up to ``LIMIT`` new rows does what decode does (tt/cache_path.py): the cards compute the experts that are in the cache, from
its slots, and the CPU the others. For each of these layers (tt/moe.MoELayer)

    route, down                                 as in a long pass; its results start for the host on the second queue
    moe_grouped's dispatch and product          only pairs whose expert is in the cache, which the kernels look up in the layer's row of the cache's table
    the shared expert                           on its way before the host computes, so that the cards have work meanwhile
    the host                                    the rows' experts, weights and latents of card 0; the sum of the missed ones; written to card 0's rows, card 1 has 0
    combine                                     adds the host's row to each token's slots
    all-reduce, norm, up                        as in a long pass

What is in the cache stays as it is, as in a long pass: a prompt's experts are not observed. As in decode, which experts the CPU computes depends on
what the cache has, and the CPU's numbers aren't bit for bit the cards': the same prompt gives the same bits with the same contents.

All buffers are made at the opening (``make``), before the recordings, for each form of up to ``LIMIT`` rows and the next one, as a pass has up to 31 rows in front of its
first new one. The kernels have one program for all forms. A form without buffers takes the long way.
"""

from __future__ import annotations

import time

import numpy as np
import torch
import ttnn

LIMIT = 512  # new rows of a pass, of all prompts that it has; 0: every pass takes the long way


def forms_for(limit: int, forms) -> tuple:
    """The row forms that a pass of up to `limit` new rows can have, with up to 31 rows in front"""
    return tuple(F for i, F in enumerate(sorted(forms)) if limit > 0 and (i == 0 or sorted(forms)[i - 1] < limit + 31))


def slot_ids(raw: np.ndarray, rows: int, k: int) -> np.ndarray:
    """[rows, k] of the storage (32 bits) of a TILE tensor [1, 1, F, k], k <= 16"""
    return raw.reshape(-1, 4, 16, 16)[:, ::2, :, :k].reshape(-1, k)[:rows]


def slot_weights(raw: np.ndarray, ids: np.ndarray, experts: int) -> np.ndarray:
    """raw[row, ids[row]] of the storage (fp32) of a TILE tensor [1, 1, F, experts]"""
    row = np.arange(len(ids))[:, None]
    tile = row // 32 * (experts // 32) + ids // 32
    return raw[tile * 1024 + (row % 32 // 16 * 2 + ids % 32 // 16) * 256 + row % 16 * 16 + ids % 16]


class Form:
    """What a pass of F rows needs: the host's rows on the cards, and on the host what is read and written"""

    def __init__(self, mesh, tp: int, F: int, k: int, latent: int, experts: int):
        from models.demos.blackhole.nc95.tt.cache_path import _shards

        same, own = ttnn.ReplicateTensorToMesh(mesh), ttnn.ShardTensorToMesh(mesh, dim=0)
        rows = lambda **to: ttnn.from_torch(torch.zeros(tp, 1, F, latent), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=own, **to)  # noqa: E731
        self.F, self.k, self.latent, self.experts, self.used = F, k, latent, experts, (0, 0)
        self.out, self.image = rows(device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG), rows()
        views = [raw.view(torch.float32) for _, raw in sorted(_shards(self.image), key=lambda x: x[0])]
        assert [v.numel() for v in views] == [F * latent] * tp, [v.numel() for v in views]
        self.rows = views[0].view(F, latent)  # card 0's; the others stay 0
        host = lambda width, dtype, layout: ttnn.from_torch(torch.zeros(1, 1, F, width, dtype=torch.float32 if dtype != ttnn.uint32 else torch.int32), dtype=dtype, layout=layout, mesh_mapper=same)  # noqa: E731
        self.host = [host(k, ttnn.uint32, ttnn.TILE_LAYOUT), host(experts, ttnn.float32, ttnn.TILE_LAYOUT), host(latent, ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT)]
        ids, weights, lat = (min(_shards(x), key=lambda x: x[0])[1] for x in self.host)
        self.ids, self.weights = ids.view(torch.int32).numpy(), weights.view(torch.float32).numpy()
        self.lat = lat.view(torch.bfloat16).view(F, latent)

    def clear(self, first: int, stop: int) -> None:
        """Rows that the last layer's sum has and this one's will not are 0 again."""
        a, b = self.used
        self.rows[a : max(a, min(b, first))] = 0
        self.rows[max(stop, a) : max(stop, b)] = 0
        self.used = first, stop


class ShortPass:
    """The short way of the cached layers' prompt passes. path: the CachePath"""

    def __init__(self, path):
        self.path, self.forms, self.on, self.limit = path, {}, False, LIMIT
        self.reset()

    def reset(self) -> None:
        self.passes = self.pairs = self.missed = 0
        self.ns = dict.fromkeys(("wait", "pick", "cpu", "write"), 0)

    def make(self, forms) -> None:
        """The buffers for passes of these row forms, once, at the opening"""
        p = self.path
        if p.manager is None or p.cpu is None:
            return  # a check without the CPU's part
        for F in forms_for(self.limit, forms):
            if F not in self.forms:
                self.forms[F] = Form(p.mesh, p.tp, F, p.k, p.latent, moe_experts())

    def begin(self, passes) -> bool:
        """Whether the pass that starts takes the short way. passes: (form, rows in front, new rows) of each prompt that it has"""
        p = self.path
        self.on = p.manager is not None and p.cpu is not None and not p.recorder.capturing and 0 < sum(n for *_, n in passes) <= self.limit and all(F in self.forms for F, *_ in passes)
        self.passes += self.on
        return self.on

    def layer(self, moe, front: int, real: int, rows: int) -> "Layer":
        if self.path.manager.masks_pending:
            raise RuntimeError("expert cache: a prompt pass before the last step's contents are switched")
        return Layer(self, moe, self.forms[rows], front, real)

    def close(self) -> None:
        """Before the mesh closes: tt-metal has pinned what the reads write, and a pin that is given back later asks a queue that is gone (as tt/stream.py's)."""
        path, self.on = self.path, False
        if self.forms:
            for cq in {0, path.replayer.read_cq_id}:
                ttnn.event_synchronize(ttnn.record_event(path.mesh, cq_id=cq))
            for f in self.forms.values():
                ttnn.deallocate(f.out)
            self.forms = {}

    def summary(self) -> dict:
        return {"limit": self.limit, "forms": sorted(self.forms), "passes": self.passes, "pairs": self.pairs, "missed": self.missed, "ms": {k: round(v / 1e6, 3) for k, v in self.ns.items()}}


def moe_experts() -> int:
    from models.demos.blackhole.nc95.tt.fused import moe_grouped

    return moe_grouped.EXPERTS


class Layer:
    """One layer of a short pass, what moe_grouped.routed needs of the cache (its `cached`)"""

    def __init__(self, short: ShortPass, moe, form: Form, front: int, real: int):
        self.short, self.moe, self.form, self.front, self.real = short, moe, form, front, real
        self.table, self.entry, self.host = short.path.table, moe.cache_row, form.out

    def start(self, idx, routing, lat_rm) -> None:
        """What the host needs is on its way to it, on the second queue behind what the first one has so far."""
        path, f = self.short.path, self.form
        cq = self.cq = path.replayer.read_cq_id
        if cq:
            ttnn.wait_for_event(cq, ttnn.record_event(path.mesh, cq_id=0))
        for x, host in zip((idx, routing, lat_rm), f.host):
            ttnn.copy_device_to_host_tensor(x, host, blocking=False, cq_id=cq)
        self.arrived = ttnn.record_event(path.mesh, cq_id=cq)

    def finish(self) -> None:
        """The missed experts' sum, on its way to card 0's rows"""
        short, f, clock = self.short, self.form, time.perf_counter_ns
        if self.beside is not None:
            self.beside()
        path, layer, (a, n) = short.path, self.moe.cache_layer, (self.front, self.real)
        t0 = clock()
        ttnn.event_synchronize(self.arrived)
        t1 = clock()
        ids = slot_ids(f.ids, n, f.k)
        weights = slot_weights(f.weights, ids, f.experts)[a:].copy()
        ids = ids[a:].astype(np.int64)
        miss = path.manager.misses(layer, ids)
        t2 = clock()
        f.clear(a, n)
        path.cpu.routed(layer, f.lat[a:n], torch.from_numpy(ids), torch.from_numpy(weights), miss=torch.from_numpy(miss), out=f.rows[a:n])
        t3 = clock()
        # Up to PIN_WRITE_THRESHOLD bytes are copied during the call, so the next layer can write its sum into the image.
        ttnn.copy_host_to_device_tensor(f.image, f.out, cq_id=0, blocking=False)
        t4 = clock()
        short.pairs += ids.size
        short.missed += int(np.count_nonzero(miss))
        for name, ns in zip(short.ns, (t1 - t0, t2 - t1, t3 - t2, t4 - t3)):
            short.ns[name] += ns
