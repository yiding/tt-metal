# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""PU1b: the prefill streamer's non-blocking expert uploads (``ttnn/stream_upload.py``, ``QWEN38_STREAM_UPLOAD_ASYNC``)
without a device. The
device-side order (cq1 waits for the set's previous layer, the writes, an event on cq1, cq0 waits for it) is the same
call for call as with blocking writes; only the writes' ``blocking`` changes. The host tensors of non-blocking writes are
held until a cq1 fence at the group's end, the next group's start or close, and close fences before releasing the
slots. A ttnn without ``blocking=`` keeps the blocking writes."""

from __future__ import annotations

import itertools
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import bf4 as bf4_module
from models.demos.blackhole.qwen38_flash_next.ttnn import stream_upload

LAYERS = 12


class FakeTTNN:
    TILE_SIZE = 32

    def __init__(self) -> None:
        self.log: list[tuple] = []
        self.events = itertools.count()

    def record_event(self, mesh, cq_id):
        event = ("event", next(self.events), cq_id)
        self.log.append(("record", event))
        return event

    def wait_for_event(self, cq_id, event):
        self.log.append(("wait", cq_id, event))

    def event_synchronize(self, event):
        self.log.append(("event_sync", event))

    def synchronize_device(self, mesh, cq_id=None):
        self.log.append(("sync", cq_id))

    def deallocate(self, tensor):
        self.log.append(("free", tensor))


class FakeCache:
    def __init__(self, log) -> None:
        self.log = log

    def release_host(self, namespace=None, layer_index=None):
        self.log.append(("release_host", namespace, layer_index))


class FakeResident:
    def __init__(self, keys) -> None:
        self.resident_layers = tuple(keys)

    @contextmanager
    def layer(self, layer_index, *, namespace="backbone"):
        yield (("resident", layer_index), ("resident-w2", layer_index))


def make(monkeypatch, *, supported=True, upload_async=None, fail_at=None, resident_layers=(0, 5)):
    fake = FakeTTNN()
    sets = iter(range(10))

    def allocate(mesh, contract, *, experts=128):
        index = next(sets)
        return ((f"w01-set{index}",), (f"w2-set{index}",))

    def upload(cache, namespace, layer_index, slots, *, cq_id=None):
        fake.log.append(("upload", layer_index, slots[0][0], cq_id, True))

    def upload_nonblocking(cache, namespace, layer_index, slots, *, cq_id, keep):
        keep.append(("host", layer_index, "w0_w1"))
        if fail_at == layer_index:
            raise RuntimeError("write failed")
        keep.append(("host", layer_index, "w2"))
        fake.log.append(("upload", layer_index, slots[0][0], cq_id, False))

    monkeypatch.setattr(bf4_module, "ttnn", fake)
    monkeypatch.setattr(stream_upload, "ttnn", fake)
    monkeypatch.setattr(bf4_module, "allocate_expert_slots", allocate)
    monkeypatch.setattr(bf4_module, "upload_layer_into_slots", upload)
    monkeypatch.setattr(stream_upload, "upload_layer_into_slots_nonblocking", upload_nonblocking)
    monkeypatch.setattr(bf4_module, "live_ring_size", lambda mesh: 8)
    monkeypatch.setattr(stream_upload, "nonblocking_upload_supported", lambda: supported)
    mesh = SimpleNamespace(shape=(1, 2))
    resident = FakeResident(("backbone", index) for index in resident_layers)
    streamer = stream_upload.async_upload_streamer(bf4_module.Qwen38BF4PrefillStreamer)(
        FakeCache(fake.log), mesh, "contract", resident=resident, upload_async=upload_async
    )
    return streamer, fake


def run_group(streamer, *, prefetch=True):
    keys = [("backbone", index) for index in range(LAYERS)]
    streamer.begin(keys)
    for index in range(LAYERS):
        with streamer.layer(index):
            pass
        streamer.layer_done(index)
        if prefetch:
            streamer.prefetch(index)
    return streamer.end()


def device_calls(log):
    """The device-visible calls, with the writes' blocking flag dropped."""

    return [entry[:4] if entry[0] == "upload" else entry for entry in log if entry[0] in ("record", "wait", "upload")]


@pytest.mark.parametrize("prefetch", [True, False])
def test_async_uploads_keep_the_blocking_device_order(monkeypatch, prefetch) -> None:
    blocking, blocking_fake = make(monkeypatch, upload_async=False)
    run_group(blocking, prefetch=prefetch)
    nonblocking, async_fake = make(monkeypatch, upload_async=True)
    assert nonblocking.upload_async and not blocking.upload_async
    run_group(nonblocking, prefetch=prefetch)
    assert device_calls(async_fake.log) == device_calls(blocking_fake.log)
    uploads = [entry for entry in async_fake.log if entry[0] == "upload"]
    assert uploads and all(entry[3] == 1 and entry[4] is False for entry in uploads)
    assert all(entry[4] is True for entry in blocking_fake.log if entry[0] == "upload")
    # each write: the cq1 event right after, and cq0 waits for it before the layer's MoE
    for entry in uploads:
        at = async_fake.log.index(entry)
        assert async_fake.log[at + 1][0] == "record" and async_fake.log[at + 1][1][2] == 1
        assert async_fake.log[at + 2] == ("wait", 0, async_fake.log[at + 1][1])


def test_host_tensors_are_held_until_the_groups_cq1_fence(monkeypatch) -> None:
    streamer, fake = make(monkeypatch, upload_async=True)
    keys = [("backbone", index) for index in range(LAYERS)]
    streamer.begin(keys)
    for index in range(LAYERS):
        with streamer.layer(index):
            pass
        streamer.layer_done(index)
    held = [source for _event, sources in streamer._inflight for source in sources]
    offloaded = [index for index in range(LAYERS) if index not in (0, 5)]
    assert held == [("host", index, name) for index in offloaded for name in ("w0_w1", "w2")]
    last_upload_event = [e[1] for e in fake.log if e[0] == "record" and e[1][2] == 1][-1]
    assert not any(e[0] == "event_sync" for e in fake.log)
    streamer.end()
    assert fake.log[-1] == ("event_sync", last_upload_event)
    assert streamer._inflight == []
    streamer.end()  # nothing left: no second fence
    assert [e for e in fake.log if e[0] == "event_sync"] == [("event_sync", last_upload_event)]


def test_a_failed_write_is_fenced_by_the_next_group_and_close(monkeypatch) -> None:
    streamer, fake = make(monkeypatch, upload_async=True, fail_at=3)
    keys = [("backbone", index) for index in range(LAYERS)]
    streamer.begin(keys)
    with pytest.raises(RuntimeError, match="write failed"):
        for index in range(LAYERS):
            with streamer.layer(index):
                pass
            streamer.layer_done(index)
    # the failed upload's first host tensor is still held, and there is no event for it
    assert streamer._inflight[-1] == (None, [("host", 3, "w0_w1")])
    streamer.begin(keys)  # the next group fences cq1 first: every write enqueued so far has passed
    fenced = fake.log.index(("sync", 1))
    assert fake.log[fenced - 1][0] == "event_sync"  # the last completed upload's event, then the whole queue
    assert streamer._inflight == []
    with streamer.layer(1):
        pass
    streamer.close()
    sync_at = max(i for i, e in enumerate(fake.log) if e[0] == "event_sync")
    frees = [i for i, e in enumerate(fake.log) if e[0] == "free"]
    assert frees and min(frees) > sync_at  # close fences the uploads before releasing the slots
    # the host tensors (pins) of every layer written non-blocking go at close, after the fence, before the slots
    released = [(i, e) for i, e in enumerate(fake.log) if e[0] == "release_host"]
    assert [e[1:] for _i, e in released] == [("backbone", 1), ("backbone", 2), ("backbone", 3)]
    assert all(sync_at < i < min(frees) for i, _e in released)
    assert streamer.closed


def test_close_releases_the_slots_even_when_the_fence_raises(monkeypatch) -> None:
    streamer, fake = make(monkeypatch, upload_async=True)
    streamer.begin([("backbone", 1)])
    with streamer.layer(1):
        pass

    def broken(event):
        raise RuntimeError("device error")

    fake.event_synchronize = broken
    with pytest.raises(RuntimeError, match="device error"):
        streamer.close()
    assert streamer.closed and streamer._inflight == []
    assert sum(1 for e in fake.log if e[0] == "free") == 4


def test_cq0_uploads_outside_a_group_stay_blocking(monkeypatch) -> None:
    streamer, fake = make(monkeypatch, upload_async=True)
    with streamer.layer(1):
        pass
    assert [e for e in fake.log if e[0] == "upload"] == [("upload", 1, "w01-set0", 0, True)]
    assert streamer._inflight == []


def test_switch_and_capability(monkeypatch) -> None:
    monkeypatch.setenv(stream_upload.STREAM_UPLOAD_ASYNC_ENV, "0")
    streamer, _fake = make(monkeypatch)
    assert not streamer.upload_async
    monkeypatch.delenv(stream_upload.STREAM_UPLOAD_ASYNC_ENV)
    streamer, _fake = make(monkeypatch)
    assert streamer.upload_async
    streamer, _fake = make(monkeypatch, supported=False)
    assert not streamer.upload_async
    for value, expected in (("1", True), ("on", True), ("", True), ("0", False), ("off", False)):
        assert stream_upload.stream_upload_async_from_env({stream_upload.STREAM_UPLOAD_ASYNC_ENV: value}) is expected
    assert stream_upload.stream_upload_async_from_env({}) is True
    with pytest.raises(ValueError):
        stream_upload.stream_upload_async_from_env({stream_upload.STREAM_UPLOAD_ASYNC_ENV: "maybe"})


def test_capability_reads_the_binding_signature(monkeypatch) -> None:
    def binding(doc):
        function = SimpleNamespace(__doc__=doc)
        return SimpleNamespace(_ttnn=SimpleNamespace(operations=SimpleNamespace(core=SimpleNamespace(
            copy_host_to_device_tensor=function))))

    new = "copy_host_to_device_tensor(host_tensor, device_tensor, cq_id = None, *, blocking: bool = True) -> None\n"
    old = "copy_host_to_device_tensor(host_tensor, device_tensor, cq_id = None) -> None\n\n  blocking in the text\n"
    monkeypatch.setattr(stream_upload, "ttnn", binding(new))
    assert stream_upload.nonblocking_upload_supported()
    monkeypatch.setattr(stream_upload, "ttnn", binding(old))
    assert not stream_upload.nonblocking_upload_supported()


class WalkTTNN:
    """Records the host-shard views and the copies of an upload walk."""

    def __init__(self) -> None:
        self.log: list[tuple] = []

    def MeshShape(self, *shape):
        return shape

    def from_host_shards(self, shards, shape):
        return ("host", tuple(shards), shape)

    def copy_host_to_device_tensor(self, source, device_tensor, cq_id=None, *, blocking=True):
        self.log.append((source, device_tensor, cq_id, blocking))


def test_nonblocking_walk_equals_the_blocking_one(monkeypatch) -> None:
    """The non-blocking walk writes the same host shards into the same slots, in the same order, on the same queue;
    each write's host tensor goes to ``keep`` first."""

    class Cache:
        shard_experts = 128
        root = "root"
        layout = "groups"

        def host_shards(self, namespace, layer_index):
            return {name: tuple(f"{name}-{shard}" for shard in range(16)) for name in ("w0_w1", "w2")}

    mesh = SimpleNamespace(shape=(1, 2))
    experts = 128
    count = bf4_module.expert_slots_per_device(2, experts)
    shape = (8, 1, experts, 1, 1, 128)
    slots = tuple(tuple(SimpleNamespace(device=lambda: mesh, shape=shape, name=f"{w}{i}") for i in range(count)) for w in "ab")
    monkeypatch.setattr(bf4_module, "_stamp_expert_sharded", lambda tensor, mesh_device: None)
    monkeypatch.setattr(bf4_module, "slot_experts", lambda slots: experts)
    blocking, nonblocking = WalkTTNN(), WalkTTNN()
    monkeypatch.setattr(bf4_module, "ttnn", blocking)
    bf4_module.upload_layer_into_slots(Cache(), "backbone", 3, slots, cq_id=1)
    monkeypatch.setattr(stream_upload, "ttnn", nonblocking)
    keep: list = []
    stream_upload.upload_layer_into_slots_nonblocking(Cache(), "backbone", 3, slots, cq_id=1, keep=keep)
    assert blocking.log and [entry[:3] for entry in nonblocking.log] == [entry[:3] for entry in blocking.log]
    assert all(entry[3] is True for entry in blocking.log) and all(entry[3] is False for entry in nonblocking.log)
    assert keep == [entry[0] for entry in nonblocking.log]


def test_bf4_module_is_untouched() -> None:
    """The switch lives outside bf4.py, whose digest is part of the routed BF4 cache identity."""

    assert not hasattr(bf4_module, "STREAM_UPLOAD_ASYNC_ENV")
    assert "blocking" not in bf4_module.upload_layer_into_slots.__code__.co_varnames
