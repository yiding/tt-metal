# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""moe_grouped behind the row-group MoE's routed seam (``ttnn/moe.py`` ``register_routed_rows``, selected with
``QWEN38_ROW_GROUP_ROUTED=moe_grouped``).

A row group of at least ``MIN_ROWS`` whole row tiles runs the grouped form: the routing and the hidden rows converted
as the moe_compute form converts them (``routing_rows_rm``; the hidden untilized ROW_MAJOR: moe_compute's sparse-input
bytes), then ``routed_partial``. The result is the moe_compute form's partial bit for bit (moe_compute's tile products
in its K order, moe_slab_reduce's MAC chain). Smaller groups (tails) keep the moe_compute form: streaming every
expert's weights for fewer rows does not pay."""

from __future__ import annotations

import ttnn

from . import geometry, routed_partial, HIDDEN

MIN_ROWS = 4096


def _owner(moe):
    """Device d's ``[1, 512]`` expert owner row: the instance's (moe_post / slab reduce) or one made once here."""

    if moe.expert_owner is not None:
        return moe.expert_owner
    owner = getattr(moe, "_grouped_expert_owner", None)
    if owner is None:
        from ... import moe as moe_module
        from ..moe_post import owner_rows

        mesh = moe.mesh_device
        owner = ttnn.from_torch(
            owner_rows(moe_module.MESH_SHAPE[1]),
            device=mesh,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            dtype=ttnn.uint16,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=moe_module.MESH_SHAPE, dims=(None, 0)),
        )
        moe._grouped_expert_owner = owner
    return owner


def routed_rows(moe, full_hidden, routing, packed_w0_w1, packed_w2, slabs):
    """The seam's contract (``routed_rows_moe_compute``): this device's routed partial, BF16 TILE ``[1,1,R,2560]``
    DRAM, marked LOCAL_PARTIAL; inputs borrowed."""

    from ... import moe as moe_module

    rows = int(routing.rows)
    if rows < MIN_ROWS or rows % 32:
        return moe_module.routed_rows_moe_compute(moe, full_hidden, routing, packed_w0_w1, packed_w2, slabs)
    slots = moe._expert_slots(packed_w0_w1, packed_w2)
    w01 = [w for w, _ in slots]
    w2 = [w for _, w in slots]
    slot_width = int(w01[0].shape[2])
    mesh = full_hidden.device()
    geo = geometry(
        rows,
        local_experts=moe_module.EXPERTS_PER_DEVICE,
        columns=mesh.compute_with_storage_grid_size().x,
    )
    dram = ttnn.DRAM_MEMORY_CONFIG
    routing_rm = moe.routing_rows_rm(routing, 0, rows)
    hidden_rm = ttnn.to_layout(full_hidden, ttnn.ROW_MAJOR_LAYOUT, memory_config=dram)
    try:
        partial = routed_partial(
            hidden_rm, routing_rm.indices, routing_rm.scores, _owner(moe), w01, w2, slot_width=slot_width, geo=geo
        )
    finally:
        for t in (hidden_rm, routing_rm.indices, routing_rm.scores):
            ttnn.deallocate(t)
    moe.mesh_contract.mark_local_partial(partial, replicated_reference=full_hidden, expected_shape=(1, 1, rows, HIDDEN))
    return partial
