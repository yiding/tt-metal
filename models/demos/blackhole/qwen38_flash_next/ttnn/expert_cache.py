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

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

ROUTED_EXPERTS = 512
CARD_SPAN = 256
SENTINEL_SLOT = 255
MAX_SLOTS = SENTINEL_SLOT  # slots 0..254; slot 255 is the never-local sentinel
MOE_LAYERS = 48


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
    ``fused.expert_cache.slot_copy`` (DRAM to DRAM, on queue 0). ttnn has no partial DRAM write."""

    def __init__(self, mesh_device, cache, *, staged: int = 8) -> None:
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

    def _source(self, layer: int, name: str):
        from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import _readonly_bytes, moe_layer_key

        key = (layer, name)
        src = self._sources.get(key)
        if src is None:
            namespace, index = moe_layer_key(layer)
            record = self._records.get(layer)
            if record is None:
                record = self._records[layer] = self.cache.verify_layer(namespace, index)
            src = self._sources[key] = (
                _readonly_bytes(self.cache._mmap(namespace, index, name)),
                int(record.files[name]["data_offset"]),
            )
        return src

    def stage(self, items: Sequence[tuple[int, int, int]]) -> list[list[tuple[int, int]]]:
        """``items``: ``(layer, expert, slot)``. Fill staging positions (card ``d``'s ``j``-th item at position ``j``)
        and return per card the ``(position, slot)`` pairs; the caller writes ``max(len(pairs))`` positions."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import expert_byte_runs

        pairs: list[list[tuple[int, int]]] = [[] for _ in range(self.tp_size)]
        for layer, expert, slot in items:
            d = home_card(expert, self.tp_size)
            j = len(pairs[d])
            if j >= self.staged:
                raise ValueError(f"card {d}: more than {self.staged} experts staged")
            for name, tensor in self.positions[j].items():
                source, offset = self._source(int(layer), name)
                run, view = tensor.run, tensor.views[d]
                spans = expert_byte_runs(
                    int(expert), ring_size=self.ring, data_offset=offset, name=name, shard_experts=self.cache.shard_experts
                )
                for bank, (start, size) in enumerate(spans):
                    view[bank * run : bank * run + size] = source[start : start + size]
            pairs[d].append((j, int(slot)))
        return pairs

    def write(self, count: int, cq_id: int = 0) -> None:
        """Write the first ``count`` staging positions to the devices on ``cq_id``."""

        import ttnn

        for position in self.positions[:count]:
            for tensor in position.values():
                ttnn.copy_host_to_device_tensor(tensor.host, tensor.device, cq_id=cq_id)

    def copy(self, w0_w1, w2, pairs_by_device: Sequence[Sequence[tuple[int, int]]]) -> None:
        """Staging position ``j`` -> slot ``s`` for each card's ``(j, s)`` pairs, into the slot tensors of one layer
        (queue 0). All pairs of one call target the same slot tensors."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import expert_cache as kernels

        for name, target in (("w0_w1", w0_w1), ("w2", w2)):
            sources = [position[name].device for position in self.positions]
            kernels.slot_copy(sources, target, [[(j, 0, s) for j, s in pairs] for pairs in pairs_by_device])

    def close(self) -> None:
        import ttnn

        for position in self.positions:
            for tensor in position.values():
                ttnn.deallocate(tensor.device)
        self.positions = []
