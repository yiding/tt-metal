# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""GDN at the process's mesh width (``QWEN38_TP`` = 1, 2 or 4) on the torch-backed ttnn (no device).

Run once per width:  ``QWEN38_TP=2 pytest models/demos/blackhole/qwen38_flash_next/tests/test_gdn_tp_no_device.py``

- the per-device geometry and the ``[q|k|v|z|a|b]`` packing (``a`` / ``b`` on their own whole tiles: two each at TP1);
- the fused decode step is compiled for each width's head geometry and admitted at every width; the rows programs
  (``gdn_rows_wrap`` / ``gdn_rows_scan``) are TP4 programs: admission refuses every other width, and nothing is attached;
- the rows commit selects the fused pick / wrap layouts by the forward body's admission, never by attached buffers;
- the composed decode, 32-row, 128-row and slab paths with their commits and history hand-offs, against the CPU oracle
  (``tt/gdn.py``) over one sequence, the state carried throughout.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen38_flash_next.tests.helpers.mtp_verify import row_serial_torch
from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import (
    GDN_HEADS,
    TP,
    cat_shards,
    gdn_rows_selectors,
    hidden_sharded,
    make_gdn_module,
    run_gdn_steps,
)
from models.demos.blackhole.qwen38_flash_next.tt.gdn import Qwen38GDN, Qwen38GDNState
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_scan, gdn_rows_wrap, gdn_step

HIDDEN = 2560
QK_LOCAL = gdn_module.QK_WIDTH_PER_DEVICE
QKV_LOCAL = gdn_module.QKV_WIDTH_PER_DEVICE


def pcc(actual: torch.Tensor, expected: torch.Tensor) -> float:
    stacked = torch.stack((actual.float().flatten(), expected.float().flatten()))
    return float(torch.corrcoef(stacked)[0, 1])


def oracle_conv_state(state) -> torch.Tensor:
    """The ring's three history slots as the oracle's conv state ``[1, 10240, 3]``: device d's local ``[q|k|v]``
    columns are q/k heads ``[16d/TP, ...)`` and v heads ``[48d/TP, ...)`` of the global streams."""

    stacked = torch.stack(
        [cat_shards(slot, 3).reshape(TP, QKV_LOCAL) for slot in state.conv_window()[: gdn_module.CONV_HISTORY_ROWS]],
        dim=-1,
    )
    q = stacked[:, :QK_LOCAL].reshape(-1, 3)
    k = stacked[:, QK_LOCAL : 2 * QK_LOCAL].reshape(-1, 3)
    v = stacked[:, 2 * QK_LOCAL :].reshape(-1, 3)
    return torch.cat([q, k, v], dim=0).reshape(1, gdn_module.QKV_WIDTH, 3)


# --------------------------------------------------------------------------- geometry and packing


def test_static_contract_and_geometry_of_this_width() -> None:
    gdn_module.validate_gdn_static_contract()
    assert gdn_module.TP_SIZE == TP_SIZE == TP
    assert gdn_module.VALUE_HEADS_PER_DEVICE == GDN_HEADS == 48 // TP
    assert gdn_module.HIDDEN_SIZE_PER_DEVICE * TP == HIDDEN
    # a and b each start a tile and never overlap (48 heads at TP1 take two tiles each)
    gate = gdn_module.GATE_COLUMNS_PER_DEVICE
    assert (
        gate % 32 == 0 and gate >= gdn_module.VALUE_HEADS_PER_DEVICE and gate - gdn_module.VALUE_HEADS_PER_DEVICE < 32
    )
    assert gdn_module.A_COLUMN % 32 == 0 and gdn_module.B_COLUMN == gdn_module.A_COLUMN + gate
    assert gdn_module.B_COLUMN >= gdn_module.A_COLUMN + gdn_module.VALUE_HEADS_PER_DEVICE
    assert gdn_module.PROJECTION_WIDTH_PER_DEVICE == gdn_module.B_COLUMN + gate
    assert (gate, gdn_module.PROJECTION_WIDTH_PER_DEVICE) == {4: (32, 4160), 2: (32, 8256), 1: (64, 16512)}[TP]


def test_packing_puts_each_devices_streams_on_whole_tiles(gdn_weights) -> None:
    oracle, _ = gdn_weights
    shards = [oracle.device_shard(index) for index in range(TP)]
    packed = gdn_module.pack_projection_columns(shards)
    width = gdn_module.PROJECTION_WIDTH_PER_DEVICE
    heads = gdn_module.VALUE_HEADS_PER_DEVICE
    assert packed.shape == (1, 1, HIDDEN, TP * width)
    for device, shard in enumerate(shards):
        block = packed[0, 0, :, device * width : (device + 1) * width]
        qkvz = gdn_module.QKV_WIDTH_PER_DEVICE + gdn_module.VALUE_WIDTH_PER_DEVICE
        assert torch.equal(block[:, : gdn_module.QKV_WIDTH_PER_DEVICE], shard.qkv.t())
        assert torch.equal(block[:, gdn_module.QKV_WIDTH_PER_DEVICE : qkvz], shard.z.t())
        assert torch.equal(block[:, gdn_module.A_COLUMN : gdn_module.A_COLUMN + heads], shard.a.t())
        assert torch.equal(block[:, gdn_module.B_COLUMN : gdn_module.B_COLUMN + heads], shard.b.t())
        assert torch.count_nonzero(block[:, gdn_module.A_COLUMN + heads : gdn_module.B_COLUMN]) == 0
        assert torch.count_nonzero(block[:, gdn_module.B_COLUMN + heads :]) == 0
        # device d's heads are the global heads [d * heads, (d + 1) * heads)
        assert torch.equal(shard.a, oracle.a[device * heads : (device + 1) * heads])


def test_decode_linear_k_block_fits_the_l1_budget() -> None:
    """Off TP4 the DRAM-sharded decode linears narrow their K block until the weight blocks fit; TP4 keeps its
    programs (``_decode_linear_configs`` returns decode_matmul's config untouched there)."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.decode_matmul import DENSE_TILE_BYTES

    for dtype, tile_bytes in DENSE_TILE_BYTES.items():
        for k, n, cores in (
            (HIDDEN, gdn_module.PROJECTION_WIDTH_PER_DEVICE, 8),
            (gdn_module.VALUE_WIDTH_PER_DEVICE, HIDDEN, 16),
        ):
            width = gdn_module.decode_in0_block_w(k, n, num_cores=cores, dtype=dtype, workers=1)
            k_tiles = k // (32 * cores)
            assert k_tiles % width == 0
            reader_tiles = math.ceil(math.ceil(n / 32) / 8)
            assert reader_tiles * width * 3 * tile_bytes <= gdn_module.DECODE_IN1_BLOCK_BUDGET_BYTES or width == 1
    # two readers per bank only where decode_matmul qualified both projection shapes (TP4)
    assert gdn_module.gdn_decode_dram_workers(2) == (2 if TP == 4 else 1)
    assert gdn_module.gdn_decode_dram_workers(1) == 1


def test_slab_linear_blocks_and_scratch_placement() -> None:
    """Off TP4 the slab in-projection runs in whole-tile column blocks of at most TP4's width, and the slab's
    temporaries live in DRAM; TP4 and the 32 / 128-row forms are unchanged."""

    import ttnn

    blocks = gdn_module.slab_linear_column_blocks(gdn_module.PROJECTION_WIDTH_PER_DEVICE)
    expected = {
        4: ((0, 4160),),
        2: ((0, 4128), (4128, 8256)),
        1: ((0, 4128), (4128, 8256), (8256, 12384), (12384, 16512)),
    }[TP]
    assert blocks == expected
    assert all(end - start <= gdn_module.SLAB_LINEAR_MAX_COLUMNS and start % 32 == 0 for start, end in blocks)
    assert gdn_module.slab_linear_column_blocks(HIDDEN) == ((0, HIDDEN),)  # the out-projection: one block
    for rows in (32, 128):
        assert gdn_module.rows_scratch_memory_config(rows) == ttnn.L1_MEMORY_CONFIG
    slab = gdn_module.rows_scratch_memory_config(256)
    assert slab == (ttnn.L1_MEMORY_CONFIG if TP == 4 else ttnn.DRAM_MEMORY_CONFIG)
    # the reduce-scatter (TP2, TP4) keeps its semaphores out of the L1 the chain's temporaries recycle
    assert gdn_module.REDUCE_SCATTER_OPTIONS == ({"use_l1_small_for_semaphores": True} if TP > 1 else {})


# --------------------------------------------------------------------------- the fused programs by width


class _Device:
    """A device-tensor stand-in: shape, dtype and a buffer address (the fused forms refuse host fakes)."""

    def __init__(self, shape, dtype):
        self.shape, self.dtype = tuple(shape), dtype

    def buffer_address(self):
        return 0


def _verify_rows_state(rows: int = 5):
    constants = SimpleNamespace(rows=rows, tile_rows=32)
    return SimpleNamespace(
        constants=constants,
        owns_body=True,
        v=_Device((1, 1, 32, gdn_step.VALUE_WIDTH), "bf16"),
        wrap_buffers=None,
        scan_buffers=None,
    )


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_fused_gdn_programs_serve_the_geometry_they_are_compiled_for(monkeypatch, tp: int) -> None:
    """Every fused GDN program (the step, the wrap's pre / post programs, the fold) is compiled for the process width's
    head geometry: admitted at that width, refused under any other (a monkeypatched width whose split the module
    constants do not describe); the fold's lanes form and the fused lanes body only at TP4 (lanes)."""

    monkeypatch.setattr(gdn_step, "TP_SIZE", tp)
    served = tp == TP
    lanes = served  # the plain lanes serve every width (M4 W14a)
    assert gdn_step.geometry_admitted() is served and gdn_step.geometry_admitted(tp) is served
    assert gdn_step.lanes_admitted() is lanes
    assert gdn_rows_wrap.geometry_admitted() is served and gdn_rows_scan.geometry_admitted() is served
    rows_state = _verify_rows_state()
    assert gdn_rows_wrap.qualifies(rows_state) is served and gdn_rows_scan.qualifies(rows_state) is served
    # attach allocates the process geometry's buffers, and nothing under another width
    allocated = []
    monkeypatch.setattr(gdn_rows_scan.fp, "allocate", lambda *a, **k: allocated.append(a) or _Device(a[0], a[1]))
    monkeypatch.setattr(gdn_rows_scan.fp, "stamp_topology", lambda tensor, reference, shard_dim=None: tensor)
    monkeypatch.setattr(gdn_step, "_constants", lambda gdn: "tiles")
    gdn = SimpleNamespace(mesh_device="mesh", out_proj_act_memory_config="shard")
    attached = gdn_rows_scan.attach(gdn, rows_state, {})
    assert (attached is not None) is served and bool(allocated) is served
    if served:
        assert allocated[0][0] == (5, GDN_HEADS, 128, 128)
    # with buffers in place (as a wrongly gated attach would leave them) admission still refuses another width
    rows_state.scan_buffers = rows_state.scan_buffers or "buffers"
    rows_state.wrap_buffers = "buffers"
    recurrent = _Device((1, gdn_step.HEADS, 128, 128), gdn_rows_scan.FP32)
    state = SimpleNamespace(recurrent=recurrent)
    assert gdn_rows_scan.admits(None, None, rows_state, state) is served
    assert gdn_rows_wrap.admits(None, None, rows_state, state) is served
    assert (gdn_rows_scan.admitted_buffers(rows_state, state) is not None) is served
    assert (gdn_rows_wrap.admitted_buffers(rows_state, recurrent) is not None) is served
    # a state of another geometry's head count is refused even at the served width
    other = SimpleNamespace(recurrent=_Device((1, 12 if GDN_HEADS != 12 else 24, 128, 128), gdn_rows_scan.FP32))
    assert not gdn_rows_scan.admits(None, None, rows_state, other)
    assert not gdn_rows_wrap.admits(None, None, rows_state, other)
    # the step: a call shaped for the process geometry is admitted at the process width only
    projected = _Device((1, 1, 32, gdn_step.PROJECTION_WIDTH), "bf16")
    monkeypatch.setattr(gdn_step.fp, "is_row_tile", lambda tensor: True)
    monkeypatch.setattr(gdn_step.fp, "is_tile_width", lambda tensor, width: tensor.shape[-1] == width)
    step_state = SimpleNamespace(recurrent=_Device((32, gdn_step.HEADS, 128, 128), gdn_step.FP32))
    assert gdn_step.admits(None, projected, (0, 1, 2, 3), step_state) is served


def test_the_step_geometry_is_this_widths_and_tp4_keeps_its_literals() -> None:
    """``gdn_step``'s geometry (and so the named compile-time args of its kernels) is gdn.py's per-device layout at
    this width; at TP4 the tile offsets are the literals the programs were written with."""

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_geometry

    geometry = gdn_step.GEOMETRY
    assert geometry == gdn_geometry.for_tp(TP) == gdn_geometry.for_value_heads(GDN_HEADS)
    assert (gdn_step.HEADS, gdn_step.QK_HEADS) == (gdn_module.VALUE_HEADS_PER_DEVICE, gdn_module.QK_HEADS_PER_DEVICE)
    assert gdn_step.QKV_WIDTH == gdn_module.QKV_WIDTH_PER_DEVICE and gdn_step.VALUE_WIDTH == gdn_module.VALUE_WIDTH_PER_DEVICE
    assert (gdn_step.A_COLUMN, gdn_step.B_COLUMN) == (gdn_module.A_COLUMN, gdn_module.B_COLUMN)
    assert gdn_step.PROJECTION_WIDTH == gdn_module.PROJECTION_WIDTH_PER_DEVICE
    assert geometry.gate_columns == gdn_module.GATE_COLUMNS_PER_DEVICE
    expected = {
        4: dict(value_heads=12, qk_heads=4, k_tile0=16, v_tile0=32, z_tile0=80, a_tile=128, b_tile=129),
        2: dict(value_heads=24, qk_heads=8, k_tile0=32, v_tile0=64, z_tile0=160, a_tile=256, b_tile=257),
        1: dict(value_heads=48, qk_heads=16, k_tile0=64, v_tile0=128, z_tile0=320, a_tile=512, b_tile=514),
    }
    for width, args in expected.items():
        named = gdn_geometry.for_tp(width).named_args()
        assert {key: named[key] for key in args} == args, width
        assert named["projection_tiles"] * 32 == gdn_geometry.for_tp(width).projection_width
    # every GDN program serves at every width (TP_ADMITTED's U2 block)
    served = fused.enabled_names({}, tp=TP)
    for name in ("gdn_step", "gdn_rows_wrap", "gdn_rows_scan"):
        assert fused.registry.tp_admitted(name) == frozenset({1, 2, 4}), name
        assert name in served, name
    assert gdn_step.geometry_admitted()
    assert "gdn_step" not in fused.enabled_names({"QWEN38_FUSED_OFF": "gdn_step"}, tp=TP)


def test_the_step_kernels_read_the_geometry_as_named_args() -> None:
    """No head count or tile offset literal is left in the step's dataflow kernels: they come from the host's
    geometry (``named_args``), and the a / b element of head h is column h % 32 of tile h / 32 (two tiles at TP1)."""

    import inspect
    from pathlib import Path

    kernels = Path(gdn_step.__file__).parent / "kernels"
    reader, writer = (kernels / "reader.cpp").read_text(), (kernels / "writer.cpp").read_text()
    for name in ("value_heads", "qk_heads", "k_tile0", "v_tile0", "z_tile0", "a_tile", "b_tile"):
        assert f'get_named_compile_time_arg_val("{name}")' in reader, name
    assert 'get_named_compile_time_arg_val("value_heads")' in writer
    for literal in ("value_heads = 12", "k_tile0 = 16", "a_tile = 128", "b_tile = 129", "head / 3"):
        assert literal not in reader and literal not in writer, literal
    assert "{a_tile + gate_tile, b_tile + gate_tile}" in reader and "face_element(lane, gate_column)" in reader
    source = inspect.getsource(gdn_step.run)
    # W32: the value-column split is a named arg of all three kernels (the reader's through ``named``)
    assert "named=named" in source
    # D4: the classic form passes the no-sharing args (NO_SHARE: gather semaphore 0, share 1) with them
    assert 'named={"value_heads": heads, "qk_heads": geometry.qk_heads, "split": split, "role": 0, **NO_SHARE}' in source
    # G5: the compute kernel also takes the call's lane rows (its SiLU / sigmoid(z) run over those rows only)
    assert 'named={"split": split, "role": 0, "share": 1, "lane_rows": rows}' in source
    assert '"split": split, "role": 0, **NO_SHARE}' in source.split("named = ", 1)[1].split("\n")[0]
    # W36: the q/k-core form passes the same geometry, its split (D4: the value cores' qk_split) and its role to all
    # three kernels, plus (D4) the gather / lane-sharing args
    qk_source = inspect.getsource(gdn_step._run_qk)
    assert 'role_split = split if role == 1 else 1' in qk_source
    assert 'named={**geometry_named, "split": role_split, "role": role, **role_named}' in qk_source
    assert 'named={"value_heads": heads, "qk_heads": qk_heads, "split": role_split, "role": role, **role_named}' in qk_source
    assert 'named={"split": role_split, "role": role, "share": role_named["share"], "lane_rows": rows}' in qk_source
    for text in (reader, writer, (kernels / "compute.cpp").read_text()):
        assert 'get_named_compile_time_arg_val("split")' in text
        assert 'get_named_compile_time_arg_val("role")' in text
    assert "geometry = gdn_geometry.for_value_heads(recurrent.shape[1])" in source


def test_the_rows_programs_take_this_widths_geometry() -> None:
    """The wrap's pre / post programs and the fold at this width: column groups, gate units (one a/b unit per gate tile:
    two at TP1), the constant tiles (heads 32 j .. 32 j + 31 in gate tile j), the named args, the history heads, the
    fold's split; at TP4 the values the programs were written with."""

    from pathlib import Path

    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_post_rows as post
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_pre_rows as pre
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_reference as ref

    geometry = gdn_step.GEOMETRY
    assert ref.GEOMETRY == pre.GEOMETRY == geometry
    assert (ref.HEADS, ref.QK_HEADS, ref.PROJECTION_WIDTH) == (GDN_HEADS, 16 // TP, gdn_module.PROJECTION_WIDTH_PER_DEVICE)
    assert (ref.A_COLUMN, ref.B_COLUMN) == (gdn_module.A_COLUMN, gdn_module.B_COLUMN)
    gate_tiles = {4: 1, 2: 1, 1: 2}[TP]
    assert pre.GATE_TILES == gate_tiles and pre.CONST_TILES == 2 * gate_tiles and pre.CONST_NEG_EXP_A == gate_tiles
    assert pre.GROUPS == 2 * (16 // TP) + GDN_HEADS and pre.GATE_UNITS == gate_tiles + GDN_HEADS
    assert pre.group_b_units(2)[: gate_tiles + 1] == [(0, kind) for kind in range(gate_tiles + 1)]
    assert pre.NAMED_ARGS == {**geometry.named_args(), "value_tiles": GDN_HEADS * 4, "gate_tiles": gate_tiles}
    if TP == 4:
        assert (pre.GROUPS, pre.GATE_UNITS, pre.PROJECTION_TILES, post.HISTORY_HEADS) == (20, 13, 130, 10)
    # the constant tiles: dt_bias tile j = heads 32 j .., then the neg_exp_A tiles, zero past the heads
    dt = torch.arange(GDN_HEADS, dtype=torch.float32) + 1
    tiles = pre.constant_row_tiles(dt, -dt)
    assert tuple(tiles.shape) == (2 * gate_tiles, 32, 32)
    for j in range(gate_tiles):
        heads = dt[32 * j : 32 * (j + 1)]
        assert torch.equal(tiles[j, :, : len(heads)], heads.expand(32, -1))
        assert torch.equal(tiles[gate_tiles + j, :, : len(heads)], -heads.expand(32, -1))
        assert torch.count_nonzero(tiles[j, :, len(heads) :]) == 0
    # post: the history heads are the q|k|v tiles over 8 per unit, all within the value heads
    assert post.HISTORY_HEADS == geometry.qkv_tiles // 8 <= GDN_HEADS
    assert post.NORM_NAMED_ARGS == {
        "value_tiles": GDN_HEADS * 4,
        "projection_tiles": geometry.projection_tiles,
        "history_heads": post.HISTORY_HEADS,
    }
    # the fold: SPLIT blocks per head where an 11 x 10 grid holds them (TP4, TP2), whole heads at TP1
    grid = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    assert gdn_rows_scan.default_split(grid) == {4: 4, 2: 4, 1: 1}[TP]
    # the decode step's value-column split (W32): 2 parts per item for one row when they fit one per core, else 1
    assert gdn_step.choose_split(GDN_HEADS, 110) == 2
    assert gdn_step.choose_split(2 * GDN_HEADS, 110, rows=2) == 1
    assert gdn_step.choose_split(200, 110) == 1
    # the q/k-core form (W36): one core per (lane, value head) and per (lane, qk head, q | k)
    assert gdn_step.qk_cores_fit(1, GDN_HEADS, GDN_HEADS // 3, 110)
    assert gdn_step.qk_cores_fit(2, GDN_HEADS, GDN_HEADS // 3, 110) == (TP != 1)
    assert gdn_step.qk_cores_fit(5, GDN_HEADS, GDN_HEADS // 3, 110) == (TP == 4)
    # no geometry literal is left in the rows kernels
    for package, name in (
        (pre, "reader_qkv.cpp"),
        (pre, "writer_qkv.cpp"),
        (pre, "compute_qkv.cpp"),
        (pre, "compute_qkv_fused.cpp"),
        (pre, "conv_silu_sfpu.h"),
        (pre, "reader_gates.cpp"),
        (pre, "writer_gates.cpp"),
        (pre, "compute_gates.cpp"),
        (post, "reader_norm.cpp"),
        (post, "writer_norm.cpp"),
    ):
        text = (Path(package.__file__).parent / "kernels" / name).read_text()
        for literal in ("qk_heads = 4", "value_heads = 12", "value_tiles = 48", "projection_tiles = 130", "a_tile = 128"):
            assert literal not in text, (name, literal)
        assert "history_heads = 10;" not in text, name


def test_this_widths_layer_resolves_the_fused_forms(rows_fake, gdn_weights) -> None:
    """The constructor's step and the rows forms follow the registry at every width: the fused step (through its
    admission), the wrap's prim-layout constants on the 32-row form."""

    module = make_gdn_module(gdn_weights[1])
    # make_gdn_module skips __init__: _gdn_step resolves through the registry's admission
    step = module._gdn_step()
    assert isinstance(step, fused.AdmittedStep) and step.fused is gdn_step.gdn_step
    assert gdn_step.geometry_admitted() and gdn_rows_wrap.geometry_admitted() and gdn_rows_scan.geometry_admitted()
    constants = module.allocate_rows_constants(32)
    assert constants.arange_c is not None and tuple(constants.arange_c.shape) == (GDN_HEADS, 1, 32, 1)
    assert module.allocate_rows_constants(128).arange_c is None  # the wrap serves the 32-row form only


# --------------------------------------------------------------------------- commit selection by admission


def _rows_pass(module, state, hidden, constants, *, history=None):
    rows_state = module.allocate_rows_state(constants, history=history)
    if history is None:
        module.sync_rows_history_from_state(state, rows_state)
    return module.forward_rows(hidden_sharded(hidden), state, rows_state), rows_state


@pytest.mark.parametrize("rows,accepted", [(5, 2), (32, 31)])
def test_commit_ignores_buffers_its_forward_pass_did_not_run(rows_fake, gdn_weights, rows: int, accepted: int) -> None:
    """The hazard: buffers attached to a rows state whose forward pass ran the chain (not admitted) must not select
    the fused commit; the chain's masked re-run lands the committed prefix state."""

    module = make_gdn_module(gdn_weights[1])
    torch.manual_seed(5)
    hidden = torch.randn(1, rows, HIDDEN).to(torch.bfloat16)
    state_step = module.allocate_state()
    state_rows = module.allocate_state()
    constants = module.allocate_rows_constants(rows)
    run_gdn_steps(module, state_step, hidden[:, : accepted + 1])
    result, rows_state = _rows_pass(module, state_rows, hidden, constants)
    # what an admission-blind attach would leave: buffers the fused commit would read but nothing wrote
    rows_state.scan_buffers = SimpleNamespace(prefix=None, rows=rows, deallocate=lambda: None)
    rows_state.wrap_buffers = SimpleNamespace(deallocate=lambda: None)
    assert gdn_rows_scan.admitted_buffers(rows_state, state_rows) is None
    assert gdn_rows_wrap.admitted_buffers(rows_state, state_rows.recurrent) is None
    calls = len(rows_fake.chunk.calls)
    module.commit_rows(state_rows, rows_state, gdn_rows_selectors(accepted, constants))
    assert len(rows_fake.chunk.calls) == calls + 1  # the chain's masked re-run, not the pick
    torch.testing.assert_close(
        cat_shards(state_rows.recurrent, 1), cat_shards(state_step.recurrent, 1), rtol=1e-4, atol=1e-5
    )
    # the full commit takes the forward pass's own final state (the fold would have returned None)
    if rows == 32:
        module.commit_rows_full(state_rows, rows_state, result.final_state)
        with pytest.raises(RuntimeError, match="fold does not serve"):
            module.commit_rows_full(state_rows, rows_state, None)


# --------------------------------------------------------------------------- one sequence against the CPU oracle


def test_decode_rows_and_commits_follow_the_cpu_oracle_over_one_sequence(rows_fake, gdn_weights) -> None:
    """3 decode steps, a 32-row chunk (commit of every row), a 128-row chunk (full commit, the 32-row state's
    history shared), the hand-off back to the ring, 2 decode steps; outputs and the carried state against
    ``Qwen38GDN`` over the same 165 positions."""

    oracle, weights = gdn_weights
    module = make_gdn_module(weights)
    torch.manual_seed(77)
    sizes = (3, 32, 128, 2)
    hidden = torch.randn(1, sum(sizes), HIDDEN).to(torch.bfloat16)
    segments = torch.split(hidden, sizes, dim=1)
    with row_serial_torch():
        expected, oracle_state = [], None
        for segment in segments:
            output, oracle_state = Qwen38GDN(oracle).forward(segment, oracle_state)
            expected.append(output)

    state = module.allocate_state()
    got = [torch.cat(run_gdn_steps(module, state, segments[0]), dim=2)]
    position = sizes[0]

    constants32 = module.allocate_rows_constants(32)
    result, rows32 = _rows_pass(module, state, segments[1], constants32)
    got.append(cat_shards(result.hidden_rows, 3).clone())
    module.commit_rows(state, rows32, gdn_rows_selectors(31, constants32))
    position += 32

    constants128 = module.allocate_rows_constants(128)
    result, rows128 = _rows_pass(module, state, segments[2], constants128, history=rows32.history)
    got.append(cat_shards(result.hidden_rows, 3).clone())
    module.commit_rows_full(state, rows128, result.final_state)
    position += 128

    # the hand-off: the next token lands in slot position % 4, the ring's history rows from the shared history
    state.conv_phase = position % gdn_module.CONV_KERNEL_SIZE
    module.sync_state_from_rows_history(rows32, state)
    got.append(torch.cat(run_gdn_steps(module, state, segments[3]), dim=2))

    for index, (actual, reference) in enumerate(zip(got, expected)):
        actual = actual.reshape(-1, HIDDEN)
        reference = reference.reshape(-1, HIDDEN)
        score = pcc(actual, reference)
        error = (actual.float() - reference.float()).abs().max().item()
        print(f"TP{TP} segment {index} ({sizes[index]} rows): PCC {score:.6f}, max abs {error:.3e}")
        assert score >= 0.999, (index, score)
        assert error <= 0.1 * reference.float().abs().max().item(), (index, error)
    recurrent = cat_shards(state.recurrent, 1)
    assert pcc(recurrent, oracle_state.recurrent) >= 0.999
    # the ring's history is the projected q|k|v of the last three positions (bf16; the projections round apart by an
    # ulp here and there between the fake's fp32-accumulated linear and torch's bf16 GEMM)
    torch.testing.assert_close(oracle_conv_state(state).float(), oracle_state.conv.float(), rtol=2**-6, atol=2**-6)


def test_slab_rows_follow_the_cpu_oracle(rows_fake, gdn_weights, monkeypatch) -> None:
    """A 256-row slab (row shifts for the FIR taps, one 2D linear per projection, the full commit's history by row
    shifts) from a decoded state, then decode on: against the oracle."""

    oracle, weights = gdn_weights
    module = make_gdn_module(weights)
    module.prefill_dense = SimpleNamespace(program_config=lambda rows, k, n: ("prefill", rows, k, n))
    torch.manual_seed(78)
    sizes = (5, 256, 2)
    hidden = torch.randn(1, sum(sizes), HIDDEN).to(torch.bfloat16)
    segments = torch.split(hidden, sizes, dim=1)
    with row_serial_torch():
        expected, oracle_state = [], None
        for segment in segments:
            output, oracle_state = Qwen38GDN(oracle).forward(segment, oracle_state)
            expected.append(output)

    state = module.allocate_state()
    got = [torch.cat(run_gdn_steps(module, state, segments[0]), dim=2)]
    constants = module.allocate_rows_constants(256)
    rows_state = module.allocate_rows_state(constants)
    module.sync_rows_history_from_state(state, rows_state)
    result = module.forward_rows(hidden_sharded(segments[1]), state, rows_state)
    got.append(cat_shards(result.hidden_rows, 3).clone())
    module.commit_rows_full(state, rows_state, result.final_state)
    state.conv_phase = (sizes[0] + sizes[1]) % gdn_module.CONV_KERNEL_SIZE
    module.sync_state_from_rows_history(rows_state, state)
    got.append(torch.cat(run_gdn_steps(module, state, segments[2]), dim=2))
    for index, (actual, reference) in enumerate(zip(got, expected)):
        score = pcc(actual.reshape(-1, HIDDEN), reference.reshape(-1, HIDDEN))
        print(f"TP{TP} slab sequence segment {index}: PCC {score:.6f}")
        assert score >= 0.999, (index, score)
    assert pcc(cat_shards(state.recurrent, 1), oracle_state.recurrent) >= 0.999
