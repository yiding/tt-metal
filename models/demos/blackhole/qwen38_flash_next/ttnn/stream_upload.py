# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Non-blocking expert uploads for the layer-major prefill streamer (PU1b, ``QWEN38_STREAM_UPLOAD_ASYNC``).

``bf4.Qwen38BF4PrefillStreamer`` uploads an offloaded layer on command queue 1 with blocking > 32 MB pinned writes: the
host waits in each write (~22 ms per layer at TP2) while cq0 runs what is already enqueued. Here the writes return once
enqueued (``ttnn.copy_host_to_device_tensor(..., blocking=False)``) and the host goes on enqueuing the next layer while
the device pulls the pinned pages. Nothing else changes on the device: the streamer's events order it, call for call:

1. a slot set is not overwritten while the cards read it: ``layer_done`` records a cq0 event after the holder's last
   pass and the upload issues ``wait_for_event(cq1, done)`` before the writes (the dispatcher runs cq1 in order; a
   non-blocking write is only enqueued earlier on the host);
2. a layer's MoE does not start before its experts have landed: ``record_event(cq1)`` after the writes (an event on a
   queue completes only after the writes before it have drained), then ``wait_for_event(cq0, uploaded)``;
3. the upload into a set waits for the layer two back (the same as 1: two slot sets).

The host tensors of the non-blocking writes (``from_host_shards`` views of the cache's mmapped pages) are held until a
cq1 fence (:meth:`Qwen38StreamUploadAsync.fence_uploads`): the end of each group, the start of the next (after a group
that ended by an exception) and close (before the slots are released), which also surfaces a failed transfer on the
caller's thread. A ttnn whose ``copy_host_to_device_tensor`` has no ``blocking=`` keeps the blocking writes (one log
line per process). cq0 uploads (outside a group, in compute order) stay blocking.

This lives outside ``bf4.py`` on purpose: ``bf4.py``'s digest is part of the routed BF4 cache identity
(``bf4.CONVERTER_SOURCES``; pinned by ``tests/test_model_dims_static.py``), and none of this changes a cached byte."""

from __future__ import annotations

import functools
import os
import time
from typing import Any

import ttnn

from models.demos.blackhole.qwen38_flash_next.ttnn import bf4

STREAM_UPLOAD_ASYNC_ENV = "QWEN38_STREAM_UPLOAD_ASYNC"


def stream_upload_async_from_env(environ=None) -> bool:
    """``QWEN38_STREAM_UPLOAD_ASYNC``: the streamer's cq1 uploads non-blocking (unset: on; 0 / off: blocking)."""

    value = (os.environ if environ is None else environ).get(STREAM_UPLOAD_ASYNC_ENV, "1").strip().lower()
    if value in ("1", "true", "on", "yes", ""):
        return True
    if value in ("0", "false", "off", "no"):
        return False
    raise ValueError(f"{STREAM_UPLOAD_ASYNC_ENV} must be 0 or 1, got {value!r}")


_NONBLOCKING_UPLOAD_LOGGED = []


def nonblocking_upload_supported() -> bool:
    """Whether the loaded ttnn's ``copy_host_to_device_tensor`` takes ``blocking=`` (an older build: no, and the
    streamer keeps the blocking writes; said once per process)."""

    function = getattr(getattr(getattr(ttnn, "_ttnn", None), "operations", None), "core", None)
    function = getattr(function, "copy_host_to_device_tensor", None)
    signature = (getattr(function, "__doc__", None) or "").split("\n", 1)[0]
    supported = "blocking" in signature
    if not supported and not _NONBLOCKING_UPLOAD_LOGGED:
        _NONBLOCKING_UPLOAD_LOGGED.append(True)
        from loguru import logger

        logger.info(
            "qwen38: this ttnn's copy_host_to_device_tensor has no blocking= argument; streamed expert uploads stay "
            "blocking"
        )
    return supported


def upload_layer_into_slots_nonblocking(
    cache, namespace: str, layer_index: int, slots: tuple[tuple[Any, ...], tuple[Any, ...]], *, cq_id: int, keep: list
) -> None:
    """:func:`bf4.upload_layer_into_slots` with every write non-blocking on ``cq_id``: the same slots, shards and
    writes in the same order. ``keep`` receives each write's host tensor before the write is enqueued; the caller holds
    them until the queue has passed the writes."""

    w01_slots, w2_slots = slots
    mesh_device = w01_slots[0].device()
    tp_size = int(mesh_device.shape[1])
    experts = bf4.slot_experts(slots)
    if experts != cache.shard_experts:
        raise ValueError(
            f"{experts}-expert weight slots upload from a cache of {experts}-expert shards; {cache.root} holds the "
            f"{cache.layout!r} layout ({cache.shard_experts}-expert shards)"
        )
    host = cache.host_shards(namespace, layer_index)
    for slot in range(bf4.expert_slots_per_device(tp_size, experts)):
        shards = bf4.slot_device_shards(tp_size, slot, experts)
        for name, device_tensor in (("w0_w1", w01_slots[slot]), ("w2", w2_slots[slot])):
            source = ttnn.from_host_shards([host[name][shard] for shard in shards], ttnn.MeshShape(1, tp_size))
            keep.append(source)
            ttnn.copy_host_to_device_tensor(source, device_tensor, cq_id=cq_id, blocking=False)
            bf4._stamp_expert_sharded(device_tensor, mesh_device)


class Qwen38StreamUploadAsync:
    """Mixin over a ``Qwen38BF4PrefillStreamer`` (see :func:`async_upload_streamer`): its cq1 uploads non-blocking.
    ``upload_async`` (None: ``QWEN38_STREAM_UPLOAD_ASYNC``) is effective only with ``upload_cq != 0`` and a ttnn that
    takes ``blocking=``; otherwise every method is the base's."""

    def __init__(self, *args, upload_async: bool | None = None, **kwargs) -> None:
        if upload_async is None:
            upload_async = stream_upload_async_from_env()
        # (cq1 event, host tensors) of non-blocking uploads not yet fenced; None until the writes are all enqueued
        self._inflight: list[tuple[Any, list]] = []
        # layers written non-blocking: their host tensors' pins carry a barrier event until released (see close)
        self._async_layers: set[tuple[str, int]] = set()
        super().__init__(*args, **kwargs)
        upload_cq = kwargs.get("upload_cq", 1)  # keyword-only in the base
        self.upload_async = bool(upload_async) and upload_cq != 0 and nonblocking_upload_supported()

    def begin(self, keys, *, first_set: int | None = None):
        self._require_open("begin")
        self.fence_uploads()  # a group that ended by an exception may have left uploads unfenced
        return super().begin(keys, first_set=first_set)

    def _upload(self, key: tuple[str, int], *, slot_set: int | None = None, cq_id: int | None = None) -> int:
        cq_id = self.upload_cq if cq_id is None else cq_id
        if cq_id == 0 or not self.upload_async:
            return super()._upload(key, slot_set=slot_set, cq_id=cq_id)
        # bf4.Qwen38BF4PrefillStreamer._upload with the writes non-blocking; the same events in the same order
        if slot_set is None:
            slot_set = (self._first_set + self._order[key]) % bf4.PREFILL_STREAM_SLOT_SETS
        started = time.perf_counter_ns()
        done = self._done_events[slot_set]
        if done is not None:
            # the set's previous layer must be finished on the compute queue before its slots are overwritten
            ttnn.wait_for_event(cq_id, done)
        self._holder[slot_set] = None
        sources: list = []
        # listed before the writes, so their host tensors are held even if one write raises
        self._inflight.append((None, sources))
        self._async_layers.add(key)
        upload_layer_into_slots_nonblocking(self.cache, key[0], key[1], self._sets[slot_set], cq_id=cq_id, keep=sources)
        uploaded = ttnn.record_event(self.mesh_device, cq_id=cq_id)
        self._inflight[-1] = (uploaded, sources)
        ttnn.wait_for_event(0, uploaded)
        self._done_events[slot_set] = None
        self._holder[slot_set] = key
        self._set_of[key] = slot_set
        self._last_set = slot_set
        self.uploads.append(
            bf4.Qwen38BF4StreamUpload(
                key[0], key[1], slot_set, self.layer_bytes_per_device, (time.perf_counter_ns() - started) / 1e6
            )
        )
        return slot_set

    def fence_uploads(self) -> None:
        """Wait (host) until cq1 has passed every non-blocking upload so far, then drop their host tensors. A failed
        transfer surfaces here. Cheap at a prefill's end: the last upload landed before its layer ran."""

        if not self._inflight:
            return
        inflight, self._inflight = self._inflight, []
        last = next((event for event, _sources in reversed(inflight) if event is not None), None)
        if last is not None:
            ttnn.event_synchronize(last)
        if inflight[-1][0] is None:
            # the last upload raised before its event: everything enqueued on cq1 so far must pass
            ttnn.synchronize_device(self.mesh_device, cq_id=self.upload_cq)

    def end(self):
        """The base's :meth:`end`, then the cq1 fence of the group's non-blocking uploads."""

        uploads = super().end()
        self.fence_uploads()
        return uploads

    def close(self) -> None:
        """Fence the uploads (no write may still target the slots), drop the cache's host tensors of every layer
        written non-blocking, then the base's :meth:`close`, even if the fence raises.

        Why the host tensors go: a pin keeps the barrier event of its last non-blocking write until the pin is released
        (``PinnedMemory`` drains it then), and ``MeshDevice::close_impl`` releases the pinned memory cache only after
        it has cleared the command queues, so draining an event there aborts the process (``cq_id 1 is out of
        range``). Released here, while the queues are alive (the chain closes the streamer first), the pins drain
        completed events. The cache maps the files again if it is used after this."""

        if self._active is not None:
            raise RuntimeError(f"cannot close the prefill streamer while layer {self._active} is active")
        try:
            self.fence_uploads()
            for key in sorted(self._async_layers):
                self.cache.release_host(*key)
            self._async_layers = set()
        finally:
            self._inflight = []
            super().close()


@functools.cache
def async_upload_streamer(base: type) -> type:
    """``base`` (a ``bf4.Qwen38BF4PrefillStreamer``) with :class:`Qwen38StreamUploadAsync`'s non-blocking uploads."""

    return type(base.__name__ + "AsyncUploads", (Qwen38StreamUploadAsync, base), {})
