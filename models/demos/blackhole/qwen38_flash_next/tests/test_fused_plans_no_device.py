# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the fused programs' launch plans (``fused/program.py``: ``launch`` / ``ProgramPlan``, W45).

A plan builds a program's descriptor once per key with the builder's own code (addresses and per-launch integers as
slots) and writes each launch's values into it. Here every prefill program is launched three times (values A, B,
then A again: a hit that rewrites, a hit that rewrites back) with the plans on and with them off (the builder on the
launch's own values: the uncached path), on a fake mesh and fake tensors, and the descriptors generic_op would get
must be equal word for word: every kernel's per-core runtime args, compile-time args, defines, configs, CBs and
semaphores. ``QWEN38_FUSED_PLANS=check`` asserts the same on every launch of a real run.

``CASES`` is also what ``validation/host-cache/cmp_builders.py`` runs against the pre-W45 builders (another
workspace) to show the refactored builders give the old descriptors."""

from __future__ import annotations

import itertools
from types import SimpleNamespace

import pytest

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

GRID = (13, 10)  # the P150's compute grid


class FakeMesh:
    def __init__(self):
        self.grid = ttnn.CoreCoord(*GRID)

    def compute_with_storage_grid_size(self):
        return self.grid

    def worker_core_from_logical_core(self, core):
        return ttnn.CoreCoord(int(core.x) + 1, int(core.y) + 2)


class _Ranges:
    def __init__(self, banks):
        self._ranges = [SimpleNamespace(start=SimpleNamespace(x=b, y=0)) for b in banks]

    def ranges(self):
        return self._ranges


class FakeShape(tuple):
    """As a ttnn Shape: equal by value, hashed by identity, a new object on every ``tensor.shape`` (so a plan key that
    holds the object itself never hits; the str of it does)."""

    __hash__ = object.__hash__

    def __str__(self):
        return f"Shape({list(self)})"


class FakeTensor:
    """What the builders read of a device tensor; ``address`` is its buffer address."""

    def __init__(self, mesh, shape, dtype, layout=ttnn.TILE_LAYOUT, address=0, banks=None):
        self.mesh, self._shape, self.dtype, self.layout, self.address = mesh, tuple(shape), dtype, layout, address
        padded = list(shape)
        if layout == ttnn.TILE_LAYOUT:
            for d in (-1, -2):
                padded[d] = -(-padded[d] // 32) * 32
        self._padded = tuple(padded)
        self.banks = banks

    @property
    def shape(self):
        return FakeShape(self._shape)

    @property
    def padded_shape(self):
        return FakeShape(self._padded)

    def buffer_address(self):
        return self.address

    def device(self):
        return self.mesh

    def memory_config(self):
        grid = _Ranges(self.banks or ())
        return SimpleNamespace(shard_spec=SimpleNamespace(grid=grid), is_sharded=lambda: self.banks is not None)

    def tensor_topology(self):
        return None

    def update_tensor_topology(self, topology):
        pass


def fake_accessor_args(tensor) -> list[int]:
    """Stand-in TensorAccessor compile-time args: distinct per (layout, dtype, sharding)."""

    return [2 if tensor.layout == ttnn.TILE_LAYOUT else 3, len(str(tensor.dtype)), 7 if tensor.banks else 0]


class Harness:
    """Fake tensors with launch-dependent addresses, and the descriptors the launches hand to generic_op."""

    def __init__(self, mesh, launch: int):
        self.mesh, self.launch = mesh, launch
        self._next = itertools.count(1)

    def address(self) -> int:
        # launches 0 and 2 see the same addresses (A, B, A), and A != B everywhere
        base = 0x100000 if self.launch != 1 else 0x900000
        return base + 0x4000 * next(self._next)

    def t(self, shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, banks=None):
        return FakeTensor(self.mesh, shape, dtype, layout, self.address(), banks)

    def rm(self, shape, dtype=ttnn.bfloat16):
        return self.t(shape, dtype, ttnn.ROW_MAJOR_LAYOUT)

    def pick(self, a, b):
        """A per-launch scalar: ``a`` on launches 0 and 2, ``b`` on launch 1."""

        return b if self.launch == 1 else a


# ------------------------------------------------------------------------------------------------- the cases


def case_gdn_pre_rows(h: Harness, *, chunks=64, projected_tiles=None, token_major=False):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_pre_rows as m

    T = chunks * 32
    R = T if projected_tiles is None else projected_tiles * 32
    bf, f32 = ttnn.bfloat16, ttnn.float32
    projected = h.t((1, 1, R, m.PROJECTION_WIDTH))
    history = h.t((1, 1, 32, m.QKV_WIDTH))
    taps = [h.t((1, 1, 1, m.QKV_WIDTH)) for _ in range(m.CONV_KERNEL)]
    constants = h.t((1, m.CONST_TILES, 32, 32), f32)
    selects = h.t((1, m.SELECT_TILES, 32, 32))
    scalars = h.t((1, m.SCALAR_TILES, 32, 32))
    q_c, k_c = h.t((m.HEADS, chunks, 32, m.HEAD_DIM)), h.t((m.HEADS, chunks, 32, m.HEAD_DIM))
    v, sig = h.t((1, 1, T, m.VALUE_WIDTH)), h.t((1, 1, T, m.VALUE_WIDTH))
    gate = (1, T, m.HEADS) if token_major else (m.HEADS, chunks, 32, 1)
    beta_c, g_c = h.t(gate, f32), h.t(gate, f32)
    base = 0 if projected_tiles is None else h.pick(0, projected_tiles - chunks)
    m.run(
        projected, history, taps, constants, selects, scalars, q_c, k_c, v, beta_c, g_c, sig,
        rows=h.pick(T, T - 5), row_base=base, tile_rows=None if projected_tiles is None else T,
        token_major_gates=token_major, chain_softplus=token_major,
    )
    del bf


def case_gdn_post_rows(h: Harness, *, chunks=64, history=True):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_post_rows as m

    T = chunks * 32
    o = h.t((m.HEADS, T, m.HEAD_DIM), ttnn.float32)
    o16 = h.t((m.HEADS, T, m.HEAD_DIM))
    m.post_cast(o, o16)
    R = 4 * T
    sig = h.t((1, 1, T, m.VALUE_WIDTH))
    norm = h.t((1, 1, 1, m.HEAD_DIM))
    scalars = h.t((1, 1, 32, m.SCALAR_TILES * 32))
    projected = h.t((1, 1, R, m.PROJECTION_WIDTH))
    gated = h.t((1, 1, R, m.VALUE_WIDTH))
    history_next = h.t((1, 1, 32, m.QKV_WIDTH)) if history else None
    m.post_norm(
        o16, sig, norm, scalars, projected, gated, history_next, rows=h.pick(T, T - 31), history=history,
        projected_row_base=h.pick(0, 3 * chunks), gated_row_base=h.pick(chunks, 2 * chunks),
    )


def case_gr_rows(h: Harness, *, rows=8192):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_rows as m

    f32 = ttnn.float32
    residual = h.t((1, m.BRANCHES, rows, m.LOCAL_HIDDEN))
    m.write_stats(h.t((1, 1, rows, m.LOCAL_HIDDEN)), residual, h.t((1, 1, rows, m.BRANCHES)))
    stats = h.t((1, m.BRANCHES, rows, 32 * m.STATS_TILES))
    m.norm_down(residual, stats, h.t((1, m.BRANCHES, 32, m.LOCAL_HIDDEN), f32), h.t((1, 1, m.FLAT_WIDTH, m.PARTIAL_WIDTH)))
    partials = h.t((m.TP_SIZE, 1, rows, m.PARTIAL_WIDTH), f32)
    m.lowrank_gate(partials, h.t((1, 1, rows, m.FLAT_WIDTH)), h.t((1, 1, m.PARTIAL_WIDTH, m.FLAT_WIDTH)))


def case_gr_write(h: Harness, *, rows=2048):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_write as m

    m.gr_write(
        h.t((1, 1, rows, m.LOCAL_HIDDEN)), h.t((1, m.BRANCHES, rows, m.LOCAL_HIDDEN)), h.t((1, 1, rows, m.BRANCHES))
    )


def case_gr_slab(h: Harness, *, rows=2048):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gr_slab as m

    f32 = ttnn.float32
    residual = h.t((1, m.BRANCHES, rows, m.LOCAL_HIDDEN))
    stats = h.t((1, m.BRANCHES, rows, 32 * m.STATS_TILES))
    m.norm(residual, stats, h.t((1, m.BRANCHES, 32, m.LOCAL_HIDDEN), f32))
    m.gate(h.t((1, 1, rows, m.FLAT_WIDTH)), h.t((1, 1, rows, m.FLAT_WIDTH)))


def case_qsa_slab(h: Harness, *, rows=2048, width=4096, tiles=8, paged=False):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_slab as m

    u32 = ttnn.uint32
    position = h.rm((1, 1, 1, 1), u32)
    if paged:
        page_table = h.rm((1, 1, 32, 64), ttnn.int32)
        m.select(h.rm((1, 1, rows, m.BLOCK_TOPK), u32), position, page_table, page_size=256)
    else:
        m.select(h.rm((1, 1, rows, m.BLOCK_TOPK), u32), position)
    m.block_mask(position, h.pick(0, 512), 512, width, -1e30)
    partials_a = [h.rm((1, 1, 32, width + 128)) for _ in range(tiles)]
    partials_b = [h.rm((1, 1, 32, width + 128)) for _ in range(tiles)]
    m.score_merge_slab(partials_a, partials_b, position, h.pick(0, 32 * tiles), width, -1e30)


def case_moe_grouped(h: Harness, *, rows=4096, tiled_shared=False):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import moe_grouped as m
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused.moe_grouped import layout

    u32 = ttnn.uint32
    geo = m.geometry(rows, local_experts=256, columns=GRID[0])
    # T10's production form: the router's TILE indices / scores read in place, the combine's shared epilogue
    route = h.t if tiled_shared else h.rm
    m.dispatch(route((1, 1, rows, m.TOP_K), ttnn.uint16), h.rm((1, 512), ttnn.uint16), geo)
    banks = list(range(layout.RING))
    hidden = h.rm((1, 1, rows, m.HIDDEN))
    sorted_tokens = h.rm((1, 1, geo.max_passes * geo.cap_tiles, 32), u32)
    schedule = h.rm((1, 1, geo.max_passes * geo.columns, m.SCHED_WORDS), u32)
    out_sorted = h.rm((1, 1, geo.cap_rows, m.HIDDEN))
    w01 = [h.t((1, 1, 32, 32), ttnn.bfloat4_b, banks=banks) for _ in range(2)]
    w2 = [h.t((1, 1, 32, 32), ttnn.bfloat4_b, banks=banks) for _ in range(2)]
    m.grouped_gemm(
        hidden, sorted_tokens, schedule, out_sorted, w01, w2, slot_width=128, pass_index=h.pick(0, 1),
        cap_tiles=geo.cap_tiles,
    )
    shared = dict(shared=h.t((1, 1, rows, m.HIDDEN)), sig=h.t((1, 1, rows, 1))) if tiled_shared else {}
    m.combine(
        out_sorted, route((1, 1, rows, m.TOP_K)), h.rm((1, 1, rows, m.MAP_WORDS), u32),
        h.rm((1, 1, geo.max_passes, 16), u32), h.t((1, 1, rows, m.HIDDEN)), pass_index=h.pick(0, 1), **shared,
    )


def case_moe_grouped_shared(h: Harness, *, rows=2048, gate_tiles=16):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused.moe_grouped import shared as m

    m.shared_rows(h.t((1, 1, rows, (2 * gate_tiles + 1) * 32)), gate_tiles=gate_tiles)


def case_moe_slab_reduce(h: Harness, *, rows=512):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import moe_slab_reduce as m

    pages = h.rm((m.TOP_K, rows, m.HIDDEN))
    m.moe_slab_reduce(
        pages, h.rm((1, 1, rows, m.TOP_K)), h.rm((1, 1, rows, m.TOP_K), ttnn.uint16), owner=h.rm((1, m.EXPERTS), ttnn.uint16)
    )


def case_gdn_scan(h: Harness, *, chunks=64, decay=None):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_post_rows, gdn_scan as m

    heads, dim, T = gdn_post_rows.HEADS, 128, chunks * 32
    if heads > 24:
        pytest.skip(f"gdn_scan serves TP2 (no fused geometry fits {heads} heads on the grid; TP1 keeps the per-pass body)")
    f32 = ttnn.float32
    q_c, k_c = h.t((heads, chunks, 32, dim)), h.t((heads, chunks, 32, dim))
    v = h.t((1, T, heads * dim))
    g, beta = h.t((1, T, heads), f32), h.t((1, T, heads), f32)
    eye, tril, ones, masks = (h.t((1, 1, 32, 32), f32) for _ in range(4))
    state = h.t((heads, dim, dim), f32)
    m.run(q_c, k_c, v, g, beta, eye, tril, ones, masks, state, h.t((heads, chunks, 32, dim)), state, scale=dim**-0.5, nv=2,
          decay=decay)


def case_qsa_pages(h: Harness, *, rows=2048, width=512, page_size=256, device_position=False):
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages as m

    page_table = h.rm((1, 1, 32, 64), ttnn.int32)
    pool = h.rm((1, 1, 64 * page_size, width))
    position = h.rm((1, 1, 1, 1), ttnn.uint32)
    if device_position:
        m.kv_page_scatter(h.rm((1, 1, rows, width)), pool, page_table, rows=rows, page_size=page_size, position=position)
    else:
        m.kv_page_scatter(
            h.rm((1, 1, rows + 64, width)), pool, page_table, rows=rows, page_size=page_size, start=h.pick(0, 4096),
            src_row0=h.pick(32, 64), table_row=3,
        )
    index_pool = h.t((64, 1, page_size // 4, m.INDEX_WIDTH))
    m.index_page_fill(h.t((1, 1, rows // 4, m.INDEX_WIDTH)), index_pool, page_table, position, page_size=page_size)


CASES = {
    "gdn_pre_rows-2048": lambda h: case_gdn_pre_rows(h, chunks=64),
    "gdn_pre_rows-8192": lambda h: case_gdn_pre_rows(h, chunks=256),
    "gdn_pre_rows-rowgroup": lambda h: case_gdn_pre_rows(h, chunks=64, projected_tiles=512),
    "gdn_pre_rows-slab": lambda h: case_gdn_pre_rows(h, chunks=64, token_major=True),
    "gdn_post_rows-2048": lambda h: case_gdn_post_rows(h, chunks=64),
    "gdn_post_rows-8192-nohistory": lambda h: case_gdn_post_rows(h, chunks=256, history=False),
    "gr_rows-8192": lambda h: case_gr_rows(h, rows=8192),
    "gr_rows-16384": lambda h: case_gr_rows(h, rows=16384),
    "gr_write-2048": lambda h: case_gr_write(h, rows=2048),
    "gr_write-512": lambda h: case_gr_write(h, rows=512),
    "gr_slab-2048": lambda h: case_gr_slab(h, rows=2048),
    "qsa_slab-2048": lambda h: case_qsa_slab(h),
    "qsa_slab-paged": lambda h: case_qsa_slab(h, width=8192, tiles=16, paged=True),
    "qsa_pages-host-start": lambda h: case_qsa_pages(h),
    "qsa_pages-device-position": lambda h: case_qsa_pages(h, rows=512, width=1024, page_size=1024, device_position=True),
    "moe_grouped-4096": lambda h: case_moe_grouped(h, rows=4096),
    "moe_grouped-16384": lambda h: case_moe_grouped(h, rows=16384),
    "moe_grouped-16384-tiled-shared": lambda h: case_moe_grouped(h, rows=16384, tiled_shared=True),
    "moe_grouped_shared-2048": lambda h: case_moe_grouped_shared(h, rows=2048),
    "moe_grouped_shared-16384": lambda h: case_moe_grouped_shared(h, rows=16384, gate_tiles=10),
    "moe_slab_reduce-512": lambda h: case_moe_slab_reduce(h, rows=512),
    "gdn_scan-2048": lambda h: case_gdn_scan(h, chunks=64),
    "gdn_scan-8192": lambda h: case_gdn_scan(h, chunks=256),
    "gdn_scan-2048-matmul-decay": lambda h: case_gdn_scan(h, chunks=64, decay="matmul"),
    "gdn_scan-2048-split-decay": lambda h: case_gdn_scan(h, chunks=64, decay="split"),
}


def capture(fp_module, describe, case, launches=3):
    """The io addresses and descriptors (``describe``d) of ``launches`` runs of ``case`` with launch-dependent
    addresses / scalars."""

    mesh, out = FakeMesh(), []

    def run_program(io, descriptor, *, meta=None):
        out.append((tuple(t.buffer_address() for t in io), describe(descriptor)))  # generic_op's io list too
        return io[-1]

    def allocate(shape, dtype, layout, mesh_, memory_config=None):
        return harness.t(shape, dtype, layout)

    saved = {name: getattr(fp_module, name) for name in ("run_program", "allocate")}
    accessor = "tensor_accessor_args" if hasattr(fp_module, "tensor_accessor_args") else "accessor_args"
    saved[accessor] = getattr(fp_module, accessor)
    fp_module.run_program, fp_module.allocate = run_program, allocate
    setattr(fp_module, accessor, fake_accessor_args)
    deallocate = ttnn.deallocate
    ttnn.deallocate = lambda tensor, *args, **kwargs: None if type(tensor) is FakeTensor else deallocate(tensor, *args, **kwargs)
    try:
        for launch in range(launches):
            harness = Harness(mesh, launch)
            case(harness)
    finally:
        ttnn.deallocate = deallocate
        for name, value in saved.items():
            setattr(fp_module, name, value)
    return out


@pytest.mark.parametrize("name", sorted(CASES))
def test_plan_matches_fresh_build_no_device(name, monkeypatch):
    case = CASES[name]
    monkeypatch.setenv(fp.PLANS_ENV, "off")
    fresh = capture(fp, fp.describe, case)
    monkeypatch.setenv(fp.PLANS_ENV, "on")
    fp.clear_plans()
    before = dict(fp.plan_stats)
    cached = capture(fp, fp.describe, case)
    assert len(cached) == len(fresh) > 0
    for launch, (a, b) in enumerate(zip(cached, fresh)):
        assert a == b, f"{name}: launch {launch} of program {launch % (len(fresh) // 3)} differs from a fresh build"
    programs = len(fresh) // 3
    assert fp.plan_stats["built"] - before["built"] <= programs  # every program's second and third launch is a hit
    assert fp.plan_stats["hits"] - before["hits"] >= 2 * programs
    # the launches really differ (the hit rewrote words), and the third equals the first
    assert cached[:programs] == cached[2 * programs :]
    assert cached[:programs] != cached[programs : 2 * programs]
    fp.clear_plans()


def test_check_mode_no_device(monkeypatch):
    """``check`` builds fresh beside the plan on every launch and compares; it passes on a correct plan."""

    monkeypatch.setenv(fp.PLANS_ENV, "check")
    fp.clear_plans()
    before = fp.plan_stats["checked"]
    capture(fp, fp.describe, CASES["gr_write-2048"])
    assert fp.plan_stats["checked"] - before == 3
    fp.clear_plans()


def test_slot_rejects_branching_no_device():
    slot = fp.Slot(0)
    assert (slot * 3 + 2).scale == 3 and (slot * 3 + 2).offset == 2 and (4 + slot - 1).offset == 3
    for bad in (lambda: slot == 1, lambda: slot < 1, lambda: bool(slot), lambda: int(slot), lambda: slot + 1.5):
        with pytest.raises(TypeError):
            bad()
    with pytest.raises(TypeError):
        fp.reader_kernel("x.cpp", ttnn.CoreRangeSet([]), [], [(ttnn.CoreCoord(0, 0), [slot])])  # outside a plan build


def test_plans_mode_no_device(monkeypatch):
    monkeypatch.delenv(fp.PLANS_ENV, raising=False)
    assert fp.plans_mode() == "on"
    monkeypatch.setenv(fp.PLANS_ENV, "bogus")
    with pytest.raises(ValueError):
        fp.plans_mode()


def test_mesh_cache_is_per_mesh_object_no_device():
    """``fp.MeshCache``: a value is returned only to the mesh object that stored it, even when another mesh's entry
    sits under its ``id()`` (a freed mesh's id reused by a later one); the entry holds its mesh."""

    import gc
    import weakref

    cache = fp.MeshCache()
    first, second = FakeMesh(), FakeMesh()
    assert cache.get(first) is None and cache.get(first, 3, default="unset") == "unset"
    assert cache.put(first, "a") == "a" and cache.put(first, "b", 3) == "b"
    assert cache.get(first) == "a" and cache.get(first, 3) == "b" and cache.get(second) is None
    cache._entries[(id(second),)] = (first, "stale")  # another mesh's entry under this mesh's id
    assert cache.get(second) is None
    assert cache.put(second, "c") == "c" and cache.get(second) == "c"

    held = FakeMesh()
    ref = weakref.ref(held)
    cache.put(held, "d")
    del held
    gc.collect()
    assert ref() is not None, "the entry must keep its mesh (and so its id) alive"
    assert len(cache) == 4
    cache.clear()
    gc.collect()
    assert ref() is None and len(cache) == 0
