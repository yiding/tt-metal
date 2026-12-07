# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""No-device contract of ``gdn_rows_scan`` (the verify rows' fold): CB table, kernel arguments, registry entry,
admission, attach, the gdn.py wiring and ``reference_rows``."""

from __future__ import annotations

import ast
import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn import fused
from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_scan as module
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_rows_wrap as wrap
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import gdn_step
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import program as fp

NAME = module.NAME
KERNELS = Path(module.__file__).parent / "kernels"
TILE, HEADS, HEAD_DIM = module.TILE, module.HEADS, module.HEAD_DIM
GDN_SOURCE = Path(gdn_module.__file__).read_text(encoding="utf-8")
# The single form is compiled for every width's head geometry (test_gdn_tp_no_device.py).
tp4_programs = pytest.mark.skipif(
    not module.geometry_admitted(), reason="the fold's programs are not compiled for this width"
)
# The lanes form serves every width since M4 W14a, capped by the heads per device (MAX_LANES_BY_TP: 8 / 4 / 2); the
# tests below pin TP4's 8-lane fixtures, so they run where the cap is TP4's (the caps: test_lanes_admission_*).
LANE_CAP = module.MAX_LANES_BY_TP.get(gdn_step.GEOMETRY.tp, module.MAX_LANES)
tp4_lanes = pytest.mark.skipif(
    not gdn_step.lanes_admitted() or LANE_CAP != module.MAX_LANES,
    reason="pins TP4's 8-lane admission; TP2 / TP1 cap the lanes form at 4 / 2 lanes",
)


def _constants(source: str) -> dict[str, int]:
    """The kernel's CB index constants (``cb_snewc = 30``) under the host's names (``CB_SNEWC``)."""
    text = (KERNELS / source).read_text()
    return {name.upper(): int(value) for name, value in re.findall(r"\b(cb_[a-z0-9]+)\s*=\s*(\d+)", text)}


# ------------------------------------------------------------------------------------------- the CB table


def test_cb_indices_agree_between_kernels_and_python():
    compute, reader, writer = _constants("compute.cpp"), _constants("reader.cpp"), _constants("writer.cpp")
    for name, index in reader.items():
        assert compute[name] == index, name
    for name, index in writer.items():
        assert compute[name] == index, name
    for rows, vbt in ((5, 4), (2, 1), (8, 4)):
        table = module.cb_table(rows, vbt)
        # CB_SIGZ: the q/k-core form's value cores only (run_qk declares it next to the table)
        declared = {index for index, _, _ in table} | {module.CB_SNEWC, module.CB_OUTS, module.CB_SIGZ}
        assert len(declared) == len(table) + 3 and max(declared) <= 31
        used = set(compute.values())
        assert used <= declared, sorted(used - declared)
        # the depths that follow the item: the conv tiles, the state tiles, one a/b pair and one mask per row
        pages = {index: pages for index, _, pages in table}
        assert pages[0] == 8 + vbt and pages[1] == 3 * (8 + vbt) and pages[2] == 4 * (8 + vbt) and pages[11] == 8 + vbt
        assert pages[7] == pages[20] == pages[21] == pages[24] == 4 * vbt
        assert pages[4] == 2 and pages[8] == rows and pages[31] == 2 * vbt  # the a / b tiles once, one mask per row
        assert pages[18] == rows and pages[19] == rows  # one beta / decay tile per row, replicated by the reader
        dtypes = {index: dtype for index, dtype, _ in table}
        assert pages[13] == 2 and dtypes[13] == ttnn.float32  # beta_all / decay_all (compute -> reader)
    assert (
        compute["CB_SNEWC"] == module.CB_SNEWC == 30
        and compute["CB_OUTS"] == module.CB_OUTS == 25
        and compute["CB_OROWS"] == module.CB_OROWS == 29
        and compute["CB_OBF"] == module.CB_OBF == 31
        and compute["CB_STATE"] == module.CB_STATE
    )
    # the o hand-off to the writer is its own buffer (gdn_step aliases it with the conv sum, which only the compute pops)
    assert compute["CB_OBF"] != compute["CB_CONVSUM"]
    # exact fp32 copies: the CBs the compute consumes with copy_tile; matmul / reduce / bcast operands stay Default
    assert set(module.FP32_COPY_CBS) == {
        compute[n] for n in ("CB_STATE", "CB_DTNA", "CB_BETA", "CB_DECAY", "CB_SDECC", "CB_VREAD", "CB_SNEWC")
    }
    assert not set(module.FP32_COPY_CBS) & {
        compute[n] for n in ("CB_QROW", "CB_KROW", "CB_KCOL", "CB_SDEC", "CB_DELTAB", "CB_SNEW", "CB_SCALER", "CB_RS")
    }
    # the state carry is read back by copy_tile (CB_SNEWC) and multiplied by matmul (CB_SNEW): two packs, two modes
    text = (KERNELS / "compute.cpp").read_text()
    assert "pack_tile(j, cb_snew);" in text and "pack_tile(j, cb_snewc);" in text
    assert "matmul_tiles(cb_qrow, cb_snew" in text and "copy_tile(src, t, 0)" in text
    # the gates: one whole-tile SFPU pass per gate (no per-row scalar chain), the results to the reader as fp32 tiles,
    # which fans each row's element out into the full tiles the recurrence multiplies (exact 32-bit copies)
    assert "gates_all();" in text and "gate_scalars" not in text and "unary_bcast" not in text
    assert (
        "copy_tile(cb_ab, 1, 0);" in text
        and "copy_tile(cb_ab, 0, 0);" in text
        and "CircularBuffer(cb_gall).push_back(2);" in text
    )
    assert (
        "CircularBuffer(cb_beta).wait_front(row + 1);" in text
        and "CircularBuffer(cb_decay).wait_front(row + 1);" in text
    )
    reader_text = (KERNELS / "reader.cpp").read_text()
    assert "CircularBuffer(cb_gall).wait_front(2);" in reader_text and "fill_tile_words(" in reader_text
    assert "fused_rows::face_element(r, gate_column)" in reader_text and "CircularBuffer(cb_ab).push_back(2);" in reader_text
    # head h's gates are column h % 32 of gate tile h / 32 (two gate tiles at TP1)
    assert "{.page_id = a_tile + gate_tile}" in reader_text and "{.page_id = b_tile + gate_tile}" in reader_text
    assert reader["CB_GALL"] == compute["CB_GALL"] == 13 and reader["CB_BETA"] == 18 and reader["CB_DECAY"] == 19


def test_per_core_l1_of_the_largest_form_fits():
    for rows, vbt in ((module.MAX_ROWS, 4), (5, 4), (5, 1)):
        table = module.cb_table(rows, vbt)
        total = (
            sum(pages * fp.TILE_BYTES[dtype] for _, dtype, pages in table) + 2 * 4 * vbt * fp.TILE_BYTES[ttnn.float32]
        )
        assert total <= 1_100_000, (rows, vbt, total)  # a Blackhole Tensix holds 1.5 MB of L1


def test_kernel_argument_layouts():
    reader = (KERNELS / "reader.cpp").read_text()
    assert reader.count("TensorAccessorArgs<") == 9  # projected, history, 4 taps, dtna, norm, state
    assert reader.count("get_arg_val<uint32_t>(arg++)") == 10 + 2  # 9 addresses, items, then (head, vb)
    assert "TensorAccessorArgs<2>" in reader and "get_compile_time_arg_val(0)" in reader
    writer = (KERNELS / "writer.cpp").read_text()
    assert writer.count("TensorAccessorArgs<") == 2 and "TensorAccessorArgs<2>" in writer  # prefix, out
    assert writer.count("get_arg_val<uint32_t>(arg++)") == 2 + 1 + 2 + 2  # addresses, items, (head, vb), peers' (x, y)
    assert "exchange.wait_min(peers)" in writer and "exchange_semaphore_id = 0" in writer
    pick = (KERNELS / "pick.cpp").read_text()
    assert pick.count("TensorAccessorArgs<") == 3 and "TensorAccessorArgs<1>" in pick  # accepted, prefix, recurrent
    assert pick.count("get_arg_val<uint32_t>(arg++)") == 4 + 2
    compute = (KERNELS / "compute.cpp").read_text()
    assert "get_arg_val<uint32_t>(0)" in compute
    assert "get_compile_time_arg_val(0)" in compute and "get_compile_time_arg_val(1)" in compute
    # the pick converts the fp32 accept count to a slot index on the RISC and clamps it to the rows
    assert "CoreLocalMem<volatile float>" in pick and "accepted >= rows" in pick
    # the row helpers are the shared header's
    for source in ("reader.cpp", "writer.cpp"):
        assert '#include "../../kernels/row_mask.h"' in (KERNELS / source).read_text()
    header = (KERNELS.parent.parent / "kernels" / "row_mask.h").read_text()
    assert "one_hot_row_bf16" in header and "copy_row_bf16" in header and "face_element" in header


def test_the_builder_passes_the_rows_and_the_split_as_compile_time_args():
    source = inspect.getsource(module.run)
    assert "reader_cta = [rows, vbt]" in source and "writer_cta = [rows, vbt," in source and "[rows, vbt]," in source
    assert "gr_read.noc_map(mesh)" in source and "fp.semaphore_descriptor(0, cores)" in source
    assert "unpack_to_dest_fp32=FP32_COPY_CBS" in source and "fidelity=ttnn.MathFidelity.HiFi4" in source
    assert "fp32_dest=True" in source and 'fp.program_meta(\n        NAME,\n        "verify_rows",' in source
    assert module.SPLIT in (1, 4) and module.HT % module.SPLIT == 0
    assert module.MAX_ROWS == 8 and module.PROGRAMS_PER_LAYER == 7 and module.COMMIT_PROGRAMS_PER_LAYER == 3
    pick = inspect.getsource(module.run_pick)
    assert 'fp.program_meta(\n        NAME,\n        "commit_pick",' in pick and "fp.reader_kernel(\n        PICK," in pick
    # the geometry: the reader takes gdn_step's named args, the writer and the pick the value heads; the split is
    # SPLIT where the grid holds HEADS x SPLIT items, else one whole head per core
    assert "named=_geometry_named()" in source and 'named={"value_heads": HEADS}' in source
    assert 'named={"value_heads": HEADS}' in pick
    assert "default_split(projected.device()) if split is None else int(split)" in source
    grid = SimpleNamespace(compute_with_storage_grid_size=lambda: SimpleNamespace(x=11, y=10))
    assert module.default_split(grid) == (module.SPLIT if HEADS * module.SPLIT <= 110 else 1)
    for name in ("reader.cpp", "reader_lanes.cpp", "writer.cpp", "writer_lanes.cpp", "pick.cpp", "pick_lanes.cpp"):
        text = (KERNELS / name).read_text()
        assert 'get_named_compile_time_arg_val("value_heads")' in text and "value_heads = 12" not in text, name
    for name in ("reader.cpp", "reader_lanes.cpp"):
        text = (KERNELS / name).read_text()
        assert "head / qk_repeat" in text and "head / 3" not in text and "a_tile = 128" not in text, name


# --------------------------------------------------------------------------------------- the registry entry


def test_registry_entry_is_a_default_component_kernel_with_its_gate_record():
    entry = fused.kernel(NAME)
    assert entry.tolerance == fused.COMPONENT and entry.default_on is True and NAME in fused.DEFAULT_ON
    assert entry.fused is module.rows_body_scan and entry.composed is module.rows_body_fallback
    assert entry.admits is module.admits and entry.gate is None
    proof = entry.component_proof
    assert "CPU oracle" in proof and "\n" not in proof, f"the proof names its reference on one line: {proof!r}"
    assert "gdn_pre_rows" in entry.replaces and "prefix" in entry.replaces
    # the default: the admitted dispatcher; QWEN38_FUSED_OFF restores the wrap outright
    assert fused.resolve_admitted(NAME, {fused.OFF_ENV: NAME}) is module.rows_body_fallback
    assert fused.resolve(NAME, {fused.OFF_ENV: NAME}) is module.rows_body_fallback
    on = fused.resolve_admitted(NAME, {})
    assert isinstance(on, fused.AdmittedStep) and on.fused is module.rows_body_scan
    assert on.composed is module.rows_body_fallback and on.admits is module.admits
    assert fused.resolve_admitted(NAME, {fused.ENV: NAME, fused.OFF_ENV: NAME}) is module.rows_body_fallback
    assert fused.enabled(NAME, {}) is True and fused.enabled(NAME, {fused.OFF_ENV: NAME}) is False
    # the wrap stays the default beside it
    assert fused.kernel(wrap.NAME).default_on is True


# ------------------------------------------------------------------------------------- admission and attach


class _Fake:
    def __init__(self, shape=(1,), dtype=None):
        self.shape, self.dtype = tuple(shape), dtype

    def is_allocated(self) -> bool:
        return True

    def buffer_address(self) -> int:
        return 0


class _HostFake(_Fake):
    buffer_address = None


class _Constants:
    def __init__(self, *, rows=5, tile_rows=TILE):
        self.rows, self.tile_rows = rows, tile_rows


class _RowsState:
    def __init__(self, *, rows=5, tile_rows=TILE, owns_body=True, host=False):
        self.constants = _Constants(rows=rows, tile_rows=tile_rows)
        self.owns_body = owns_body
        fake = _HostFake if host else _Fake
        self.v = fake((1, 1, tile_rows, module.VALUE_WIDTH), ttnn.bfloat16)
        self.history = fake((1, 1, TILE, module.QKV_WIDTH), ttnn.bfloat16)
        self.qkv = fake((1, 1, tile_rows, module.QKV_WIDTH), ttnn.bfloat16)


def _state(shape=(1, HEADS, HEAD_DIM, HEAD_DIM), dtype=ttnn.float32):
    return SimpleNamespace(recurrent=_Fake(shape, dtype))


@tp4_programs
def test_qualifies_is_the_verify_form_with_up_to_max_rows():
    assert (
        module.qualifies(_RowsState()) and module.qualifies(_RowsState(rows=1)) and module.qualifies(_RowsState(rows=8))
    )
    assert not module.qualifies(_RowsState(rows=9))  # the prefix states are rows x 786 KB per layer
    assert not module.qualifies(_RowsState(rows=32)) and not module.qualifies(_RowsState(rows=128, tile_rows=128))
    assert not module.qualifies(_RowsState(owns_body=False))
    assert not module.qualifies(_RowsState(host=True))  # a host fake keeps the unfused stream
    assert not module.qualifies(SimpleNamespace())


@tp4_programs
def test_attach_needs_the_form_and_honours_the_off_switch(monkeypatch):
    allocated = []
    monkeypatch.setattr(
        fp, "allocate", lambda shape, dtype, layout, mesh, *a: allocated.append((shape, dtype)) or _Fake(shape, dtype)
    )
    monkeypatch.setattr(fp, "stamp_topology", lambda tensor, reference, shard_dim=None: tensor)
    monkeypatch.setattr(gdn_step, "_constants", lambda gdn: "dt-na-tiles")
    gdn = SimpleNamespace(mesh_device="mesh", out_proj_act_memory_config="out-proj-shard")
    # off (QWEN38_FUSED_OFF names the fold): nothing allocated; the default with a form past MAX_ROWS: refused
    assert module.attach(gdn, _RowsState(), {fused.OFF_ENV: NAME}) is None and allocated == []
    assert module.attach(gdn, _RowsState(rows=9), {}) is None and allocated == []
    state = _RowsState(rows=5)
    buffers = module.attach(gdn, state, {})  # the default: no switch needed
    assert buffers is module.buffers_of(state) is state.scan_buffers
    assert allocated == [((5, HEADS, HEAD_DIM, HEAD_DIM), ttnn.float32)]
    assert buffers.rows == 5 and buffers.constants == "dt-na-tiles" and buffers.gated_memory_config == "out-proj-shard"
    assert module.buffers_of(_RowsState()) is None


@tp4_programs
def test_admits_is_the_fused_bodys_input_contract():
    state = _RowsState()
    assert module.admits(None, None, state, _state()) is False  # no buffers attached
    state.scan_buffers = "buffers"
    assert module.admits(None, None, state, _state()) is True
    assert module.admits(None, None, state, _state((2, HEADS, HEAD_DIM, HEAD_DIM))) is False
    assert module.admits(None, None, state, _state(dtype=ttnn.bfloat16)) is False
    assert module.admits(None, None, state, SimpleNamespace()) is False
    other = _RowsState(rows=9)
    other.scan_buffers = "buffers"
    assert module.admits(None, None, other, _state()) is False


def test_commit_needs_the_selectors_accept_count(expect_error):
    with expect_error(RuntimeError):
        module.commit(None, None, SimpleNamespace(prefix=None), _state(), SimpleNamespace(accepted=None))
    selectors = gdn_module.Qwen38TTNNRowsSelectors(5, None, (), None)
    assert selectors.accepted is None  # defaulted: the wrap's selectors carry none


# ------------------------------------------------------------------------------------------ the gdn.py wiring


def _methods():
    tree = ast.parse(GDN_SOURCE)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Qwen38TTNNGDN")
    return {n.name: ast.get_source_segment(GDN_SOURCE, n) for n in cls.body if isinstance(n, ast.FunctionDef)}


def test_the_layer_resolves_the_fold_once_and_dispatches_through_it():
    methods = _methods()
    assert f'self._rows_scan_call = fused.resolve_admitted("{NAME}")' in methods["__init__"]
    assert 'self.__dict__.get("_rows_scan_call")' in methods["_rows_body"]
    assert f'fused.resolve_admitted("{NAME}")' in methods["_rows_body"]
    assert 'self.__dict__.get("_rows_body_call")' in methods["_rows_body_wrap"]
    assert "body = self._rows_body()" in methods["forward_rows"]
    # the fallback is the layer's wrap-or-chain getter
    assert "gdn._rows_body_wrap()(gdn, full_hidden, rows_state, state, full_tile=full_tile)" in inspect.getsource(
        module.rows_body_fallback
    )
    # the fold is attached first; the wrap only where it did not attach
    allocate = methods["allocate_rows_state"]
    assert "if fused.gdn_rows_scan.attach(self, rows_state) is None:" in allocate
    assert "fused.gdn_rows_wrap.attach(self, rows_state)" in allocate
    assert allocate.index("gdn_rows_scan.attach") < allocate.index("gdn_rows_wrap.attach")


def test_the_commit_under_the_fold_is_the_pick_and_the_history_advance():
    methods = _methods()
    commit = methods["commit_rows"]
    # the pick is selected by the forward body's admission on the same rows state and state, never by the buffers alone
    fold = commit[commit.index("scan = fused.gdn_rows_scan.admitted_buffers(rows_state, state)") :]
    fold = fold[: fold.index("if step_committed_rows:")]
    assert "fused.gdn_rows_scan.commit(self, rows_state, scan, state, selectors)" in fold
    assert "self._advance_history_rows(rows_state, selectors)" in fold and "state.validate()" in fold
    assert "raise ValueError" in fold and "step_on_full_rejection" in fold  # the 1-row anchors are refused
    assert "_chunk_rows" not in fold  # no masked re-run
    full = methods["commit_rows_full"]
    assert "scan = fused.gdn_rows_scan.admitted_buffers(rows_state, state)" in full
    assert "if final_state is None and scan is not None:" in full
    assert "fused.gdn_rows_scan.commit_all_rows(scan, state)" in full
    assert "buffers_of(" not in commit and "buffers_of(" not in full
    # the fused body returns no final state: the rows result says so
    assert ", None\n" in inspect.getsource(module.rows_body_scan)
    assert "under the verify-rows fold" in GDN_SOURCE
    # the selectors carry the accept count the pick reads
    assert "accepted=accepted" in inspect.getsource(gdn_module.build_rows_selectors)
    assert "accepted: Any = None" in GDN_SOURCE and "scan_buffers: Any = None" in GDN_SOURCE


def test_the_fused_body_is_the_wraps_frame_around_one_program():
    calls = [
        ast.unparse(node.func)
        for node in sorted(
            (n for n in ast.walk(ast.parse(inspect.getsource(module.rows_body_scan))) if isinstance(n, ast.Call)),
            key=lambda n: (n.lineno, n.col_offset),
        )
    ]
    assert [c for c in calls if c.startswith("gdn._")] == [
        "gdn._project_rows_linear",
        "gdn._land_rows_qkv",
        "gdn._out_proj_tile",
        "gdn._rows_output_tile",
    ]
    # the placements come from the launch itself (the program meta's outputs), not from a hand stamp after it
    assert calls.count("run") == 1 and "fp.stamp_topology" not in calls
    source = inspect.getsource(module)
    assert "outputs=((out, 3), (prefix, 1))," in source
    assert "outputs=((recurrent, 1),)," in source  # commit_pick: the state slot written in place


# ------------------------------------------------------------------------------------------ the reference


def test_reference_rows_is_rows_sequential_reference_steps():
    g = torch.Generator().manual_seed(9)
    rows = 3
    projected = (torch.randn(TILE, module.PROJECTION_WIDTH, generator=g) * 0.6).to(torch.bfloat16)
    history = (torch.randn(TILE, module.QKV_WIDTH, generator=g) * 0.6).to(torch.bfloat16)
    taps = [(torch.randn(module.QKV_WIDTH, generator=g) * 0.5).to(torch.bfloat16) for _ in range(4)]
    dt, na = torch.randn(HEADS, generator=g), -torch.exp(torch.rand(HEADS, generator=g) * 3)
    norm = (1 + torch.randn(HEAD_DIM, generator=g) * 0.1).to(torch.bfloat16)
    state = torch.randn(HEADS, HEAD_DIM, HEAD_DIM, generator=g) * 0.4
    prefix, gated = module.reference_rows(projected, history, taps, dt, na, norm, state, rows)
    assert prefix.shape == (rows, HEADS, HEAD_DIM, HEAD_DIM) and prefix.dtype == torch.float32
    assert gated.shape == (rows, module.VALUE_WIDTH) and gated.dtype == torch.bfloat16
    # by hand: the ring of row r is window rows r .. r + 2 of [history rows 0..2 | the rows' q|k|v]
    window = torch.cat([history[:3], projected[:, : module.QKV_WIDTH]], dim=0)
    current = state.unsqueeze(0)
    for row in range(rows):
        older = [window[row + i : row + i + 1] for i in range(3)]
        current, expected, *_ = gdn_step.reference_step(projected[row : row + 1], older, taps, dt, na, norm, current)
        assert torch.equal(prefix[row], current[0]) and torch.equal(gated[row], expected[0])
    # rows past the real ones do not enter: the same prefix from a tile whose tail differs
    other = projected.clone()
    other[rows:] = 1.0
    prefix2, gated2 = module.reference_rows(other, history, taps, dt, na, norm, state, rows)
    assert torch.equal(prefix, prefix2) and torch.equal(gated, gated2)


def test_the_served_admission_charges_the_prefix_states_when_the_fold_is_on():
    """The MTP DRAM admission charges the fold's prefix states; the asserted bounds are from a device measurement."""

    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_session as session

    assert session.fold_prefix_states_bytes_per_bank(4) == 36 * -(-(5 * HEADS * (HEAD_DIM // TILE) ** 2) // 8) * 4096
    assert session.fold_prefix_states_bytes_per_bank(module.MAX_ROWS) == 0
    record = session.mtp_capacity_admission(32768, drafts=4, verify_forms=2, gdn_rows_scan=True)
    assert record["mtp_growth_estimate_bytes_per_bank"]["states"] >= 31_093_824
    assert record["required_free_bytes_per_bank"] >= 87_394_112 and record["fits"]
    assert session.mtp_capacity_admission(32768, drafts=4, verify_forms=2)["required_free_bytes_per_bank"] < 87_394_112


# ------------------------------------------------------------------------------------------ the lanes form


def test_lanes_form_shares_the_compute_kernel_and_leaves_the_single_form_untouched():
    """The lanes form reuses the single form's compute kernel with its own reader / writer / pick; the single form's
    kernels and ``run`` do not know the lanes exist."""

    for source in ("reader.cpp", "writer.cpp", "pick.cpp"):
        text = (KERNELS / source).read_text()
        assert "lanes" not in text and "lane *" not in text and "row0" not in text, source
    # G4: the compute's lanes loop is the q/k form's value core only (role 1); every other role compiles lanes = 1
    text = (KERNELS / "compute.cpp").read_text()
    assert 'static_assert(lanes == 1 || role == 1' in text and "row0" not in text
    # (the single form names the compute's lanes = 1 and nothing else)
    assert "lanes" not in inspect.getsource(module.run).replace('"lanes": 1', "")
    assert "lanes" not in inspect.getsource(module.run_pick)
    for source in ("reader_lanes.cpp", "writer_lanes.cpp", "pick_lanes.cpp"):
        assert (KERNELS / source).is_file(), source
    assert module.READER_LANES.endswith("reader_lanes.cpp") and module.WRITER_LANES.endswith("writer_lanes.cpp")
    assert module.PICK_LANES.endswith("pick_lanes.cpp")
    lanes_run = inspect.getsource(module.run_lanes)
    assert "COMPUTE," in lanes_run and "READER_LANES," in lanes_run and "WRITER_LANES," in lanes_run
    assert "reader_cta = [rows, vbt, lanes]" in lanes_run and "writer_cta = [rows, vbt, lanes," in lanes_run
    assert "[rows, vbt]," in lanes_run and "vbt = HT" in lanes_run  # the compute's args: R rows, the whole head
    assert "unpack_to_dest_fp32=FP32_COPY_CBS" in lanes_run and "fp32_dest=True" in lanes_run
    assert "fp.semaphore_descriptor" not in lanes_run  # no cross-core exchange: one core owns one lane of one head
    assert 'fp.program_meta(\n        NAME,\n        "verify_rows_lanes",' in lanes_run
    assert "outputs=((out, 3), (prefix, 1))," in lanes_run
    pick = inspect.getsource(module.run_pick_lanes)
    assert (
        'fp.program_meta(\n        NAME,\n        "commit_pick_lanes",' in pick
        and "fp.reader_kernel(\n        PICK_LANES," in pick
    )
    assert "outputs=((recurrent, 1),)," in pick


def test_lanes_kernel_argument_layouts_and_the_finiteness_rule():
    reader = (KERNELS / "reader_lanes.cpp").read_text()
    assert reader.count("TensorAccessorArgs<") == 9 and "TensorAccessorArgs<3>" in reader  # after rows, vbt, lanes
    assert reader.count("get_arg_val<uint32_t>(arg++)") == 10 + 2  # 9 addresses, items, then (head, lane)
    assert "get_compile_time_arg_val(2)" in reader and "static_assert(block_tiles == head_tiles" in reader
    assert "lanes * rows <= 32" in reader
    # lane u's state pages, lane u's history tile row, the masks and gates of tile rows row0 + r
    assert "(lane * value_heads + head) * head_tiles * head_tiles + kt * head_tiles + c" in reader
    assert "history_page0 + conv_pages[t + 1]" in reader
    assert "one_hot_row_bf16(mask_l1 + r * bf16_tile_bytes, row0 + r)" in reader
    assert "fused_rows::face_element(row0 + r, head % tile_columns)" in reader
    # the per-lane patch after the assembly's barrier, RISC word copies, no-op for lane 0
    assert "patch_lane_rows(conv_l1.slots + (3 * t) * bf16_tile_bytes, row0)" in reader and "if (lane > 0)" in reader
    assert reader.index("noc.async_read_barrier();  // group t + 1") < reader.index("patch_lane_rows(conv_l1")
    assert "j < shift && j < rows" in reader
    assert "copy_row_bf16_between(dst_tile, row0 + j, slot0_tile, i + j)" in reader
    assert "FINITENESS RULE" in reader and "NaN * 0 = NaN" in reader
    writer = (KERNELS / "writer_lanes.cpp").read_text()
    assert writer.count("TensorAccessorArgs<") == 2 and "TensorAccessorArgs<3>" in writer  # prefix, out
    assert writer.count("get_arg_val<uint32_t>(arg++)") == 3 + 2  # addresses, items, (head, lane)
    assert "((row0 + row) * value_heads + head) * head_state_tiles + kt * head_tiles + c" in writer  # slot row0 + r
    assert "fused_rows::copy_row_bf16(o_rows + j * bf16_tile_bytes, o_tiles + j * bf16_tile_bytes, row0 + r)" in writer
    assert "{.page_id = page, .offset_bytes = offset}" in writer and "if (lane + 1 == lanes)" in writer  # row pieces
    assert "Semaphore" not in writer and "peers" not in writer
    pick = (KERNELS / "pick_lanes.cpp").read_text()
    assert pick.count("TensorAccessorArgs<") == 3 and "TensorAccessorArgs<2>" in pick  # counts, prefix, recurrent
    assert pick.count("get_arg_val<uint32_t>(arg++)") == 4 + 3  # addresses, items, (lane, head, col)
    assert "if (count == 0) {" in pick and "continue;" in pick  # c_u = 0 keeps the lane's state
    assert "const uint32_t slot = lane * rows + count - 1;" in pick and "count > rows ? rows : count" in pick
    for source in ("reader_lanes.cpp", "writer_lanes.cpp"):
        assert '#include "../../kernels/row_mask.h"' in (KERNELS / source).read_text()


def test_lanes_admission_and_prefix_bytes():
    assert module.MAX_LANES == 8 and module.MAX_LANES_BY_TP == {4: 8, 2: 4, 1: 2}
    if LANE_CAP == module.MAX_LANES:
        assert module.lanes_admitted(4, 5) and module.lanes_admitted(6, 5) and module.lanes_admitted(8, 4)
        assert not module.lanes_admitted(8, 5) and not module.lanes_admitted(9, 3)  # the tile; the lane count
    else:  # one (head, lane) item per core: the cap, not the tile, bounds the lanes at TP2 / TP1
        assert module.lanes_admitted(LANE_CAP, 5) and not module.lanes_admitted(LANE_CAP + 1, 1)
    assert module.lanes_admitted(2, 8) and module.lanes_admitted(1, 1)
    assert not module.lanes_admitted(2, 9) and not module.lanes_admitted(0, 5)  # MAX_ROWS per lane
    assert module.lanes_prefix_shape(4, 5) == (20, HEADS, HEAD_DIM, HEAD_DIM)
    # one slot = 12 x 16 tile pages of 4 KiB at TP4 (the process width's value heads per device: x2 at TP2, x4 at
    # TP1); 36 GDN layers at rows 20 = 70,778,880 B per bank over 8 banks at TP4
    scale = HEADS // 12
    assert module.prefix_states_bytes(1) == 786_432 * scale
    assert module.prefix_states_bytes(20, 36) // 8 == 70_778_880 * scale
    assert (
        module.prefix_states_bytes(30, 36) // 8 == 106_168_320 * scale
        and module.prefix_states_bytes(32, 36) // 8 == 113_246_208 * scale
    )


class _LaneConstants:
    def __init__(self, lanes, rows):
        self.lanes, self.rows = lanes, rows


class _LaneRowsState:
    def __init__(self, *, lanes=4, rows=5, tile_rows=TILE, host=False, mismatch=False):
        self.lanes = lanes
        self.constants = _Constants(rows=rows, tile_rows=tile_rows)
        self.lane_constants = _LaneConstants(lanes + (1 if mismatch else 0), rows)
        fake = _HostFake if host else _Fake
        self.v = fake((1, lanes, TILE, module.VALUE_WIDTH), ttnn.bfloat16)
        self.history = fake((1, lanes, TILE, module.QKV_WIDTH), ttnn.bfloat16)
        self.qkv = fake((1, 1, TILE, module.QKV_WIDTH), ttnn.bfloat16)
        self.qkv_lanes = fake((1, 1, lanes * TILE, module.QKV_WIDTH), ttnn.bfloat16)
        self.scan_buffers = None


def _lane_state(lanes=4, dtype=ttnn.float32):
    return SimpleNamespace(recurrent=_Fake((lanes, HEADS, HEAD_DIM, HEAD_DIM), dtype))


@tp4_lanes
def test_qualifies_lanes_is_the_lane_major_verify_form_within_the_admission():
    assert module.qualifies_lanes(_LaneRowsState()) and module.qualifies_lanes(_LaneRowsState(lanes=8, rows=4))
    assert module.qualifies_lanes(_LaneRowsState(lanes=2, rows=8))
    assert not module.qualifies_lanes(_LaneRowsState(lanes=8, rows=5))  # 40 rows: not one tile
    assert not module.qualifies_lanes(_LaneRowsState(lanes=4, rows=9))  # MAX_ROWS per lane
    assert not module.qualifies_lanes(_LaneRowsState(tile_rows=128)) and not module.qualifies_lanes(
        _LaneRowsState(host=True)
    )
    assert not module.qualifies_lanes(_LaneRowsState(mismatch=True))  # the lane constants disagree with the state
    assert not module.qualifies_lanes(_RowsState())  # the single form's rows state has no lanes
    assert not module.qualifies_lanes(SimpleNamespace())


@tp4_lanes
def test_attach_lanes_needs_the_form_and_honours_the_shared_off_switch(monkeypatch):
    allocated = []
    monkeypatch.setattr(
        fp, "allocate", lambda shape, dtype, layout, mesh, *a: allocated.append((shape, dtype)) or _Fake(shape, dtype)
    )
    monkeypatch.setattr(fp, "stamp_topology", lambda tensor, reference, shard_dim=None: tensor)
    monkeypatch.setattr(gdn_step, "_constants", lambda gdn: "dt-na-tiles")
    gdn = SimpleNamespace(mesh_device="mesh", out_proj_act_memory_config="out-proj-shard")
    # the same switch as the single form: QWEN38_FUSED_OFF=gdn_rows_scan turns the lanes form off too
    assert module.attach_lanes(gdn, _LaneRowsState(), {fused.OFF_ENV: NAME}) is None and allocated == []
    assert module.attach_lanes(gdn, _LaneRowsState(lanes=8, rows=5), {}) is None and allocated == []
    state = _LaneRowsState(lanes=4, rows=5)
    buffers = module.attach_lanes(gdn, state, {})  # the default: no switch needed
    assert buffers is module.lane_buffers_of(state) is state.scan_buffers
    assert allocated == [((20, HEADS, HEAD_DIM, HEAD_DIM), ttnn.float32)]
    assert (buffers.lanes, buffers.rows) == (4, 5) and buffers.constants == "dt-na-tiles"
    assert buffers.gated_memory_config == "out-proj-shard"
    assert module.lane_buffers_of(_LaneRowsState()) is None
    # the single form's buffers are not the lanes form's and vice versa
    single = _RowsState()
    module.attach(gdn, single, {})
    assert module.lane_buffers_of(single) is None and module.buffers_of(state) is state.scan_buffers


@tp4_lanes
def test_admits_lanes_is_the_lane_bodys_input_contract(expect_error):
    state = _LaneRowsState()
    assert module.admits_lanes(state, _lane_state()) is False  # no buffers attached
    state.scan_buffers = module.LaneBuffers(prefix=None, constants=None, gated_memory_config=None, lanes=4, rows=5)
    assert module.admits_lanes(state, _lane_state()) is True
    assert module.admits_lanes(state, _lane_state(lanes=2)) is False  # another lane count
    assert module.admits_lanes(state, _lane_state(dtype=ttnn.bfloat16)) is False
    assert module.admits_lanes(state, SimpleNamespace()) is False
    with expect_error(RuntimeError):
        module.rows_body_scan_lanes(None, None, state, _lane_state(lanes=2))  # a wiring error, not a fallback


def test_commit_lanes_needs_the_selectors_committed_counts(expect_error):
    buffers = module.LaneBuffers(prefix=None, constants=None, gated_memory_config=None, lanes=4, rows=5)
    with expect_error(RuntimeError):
        module.commit_lanes(None, None, buffers, _lane_state(), SimpleNamespace(committed_counts=None))
    selectors = gdn_module.Qwen38TTNNRowsSelectorsLanes(4, 5, None, None, None, None, ())
    assert selectors.committed_counts is None  # defaulted
    assert "committed_counts=committed" in inspect.getsource(gdn_module.build_rows_selectors_lanes)
    assert "self.committed_counts," in inspect.getsource(gdn_module.Qwen38TTNNRowsSelectorsLanes.deallocate)


@tp4_lanes
def test_the_lane_layer_attaches_the_fold_and_dispatches_the_body_and_the_commit():
    methods = _methods()
    assert "fused.gdn_rows_scan.attach_lanes(self, rows_state)" in methods["allocate_lane_rows_state"]
    # the lane body follows the registry exactly as forward_rows does: the one resolved step, its fused callable the
    # fold's lanes form on a lane rows state, its composed callable the lanes chain
    forward = methods["forward_rows_lanes"]
    assert "body = self._rows_body()" in forward and "body(self, full_hidden, rows_state, state)" in forward
    assert "_project_rows(" not in forward and "_chunk_rows_lanes(" not in forward
    chain = methods["_rows_body_lanes_chain"]
    assert "self._chunk_rows_lanes(rows_state, initial_state=state.recurrent)" in chain
    assert "return output, final_state" in chain
    assert "return rows_body_scan_lanes(gdn, full_hidden, rows_state, state)" in inspect.getsource(
        module.rows_body_scan
    )
    assert "gdn._rows_body_lanes_chain(full_hidden, rows_state, state)" in inspect.getsource(module.rows_body_fallback)
    assert "return admits_lanes(rows_state, state)" in inspect.getsource(module.admits)
    lane_state = _LaneRowsState()
    assert module.is_lane_rows_state(lane_state) and not module.is_lane_rows_state(_RowsState())
    assert module.admits(None, None, lane_state, _lane_state()) is False  # no lanes buffers: the lanes chain
    lane_state.scan_buffers = module.LaneBuffers(prefix=None, constants=None, gated_memory_config=None, lanes=4, rows=5)
    assert module.admits(None, None, lane_state, _lane_state()) is True
    commit = methods["commit_rows_lanes"]
    fold = commit[commit.index("scan = fused.gdn_rows_scan.admitted_lane_buffers(rows_state, state)") :]
    assert "fused.gdn_rows_scan.commit_lanes(self, rows_state, scan, state, selectors)" in fold
    assert fold.index("commit_lanes(") < fold.index("_chunk_rows_lanes(")  # the pick, else the masked re-run
    assert "self._lane_conv_window(rows_state)" in fold and "state.validate()" in fold  # the history advance stays
    assert "scan_buffers: Any = None" in ast.get_source_segment(
        GDN_SOURCE,
        next(
            n
            for n in ast.parse(GDN_SOURCE).body
            if isinstance(n, ast.ClassDef) and n.name == "Qwen38TTNNGDNLaneRowsState"
        ),
    )
    # the lane body: the projection frame, the landing and its expand (the commit's window), one program, the out-proj
    calls = [
        ast.unparse(node.func)
        for node in sorted(
            (n for n in ast.walk(ast.parse(inspect.getsource(module.rows_body_scan_lanes))) if isinstance(n, ast.Call)),
            key=lambda n: (n.lineno, n.col_offset),
        )
    ]
    assert [c for c in calls if c.startswith("gdn._")] == [
        "gdn._project_rows_linear",
        "gdn._land_rows_qkv",
        "gdn._select_rows",
        "gdn._out_proj_tile",
    ]
    assert calls.count("run_lanes") == 1 and "fp.stamp_topology" not in calls


def test_reference_rows_lanes_is_reference_rows_per_lane():
    g = torch.Generator().manual_seed(11)
    lanes, rows = 3, 2
    projected = (torch.randn(TILE, module.PROJECTION_WIDTH, generator=g) * 0.6).to(torch.bfloat16)
    history = (torch.randn(lanes, TILE, module.QKV_WIDTH, generator=g) * 0.6).to(torch.bfloat16)
    taps = [(torch.randn(module.QKV_WIDTH, generator=g) * 0.5).to(torch.bfloat16) for _ in range(4)]
    dt, na = torch.randn(HEADS, generator=g), -torch.exp(torch.rand(HEADS, generator=g) * 3)
    norm = (1 + torch.randn(HEAD_DIM, generator=g) * 0.1).to(torch.bfloat16)
    state = torch.randn(lanes, HEADS, HEAD_DIM, HEAD_DIM, generator=g) * 0.4
    prefix, gated = module.reference_rows_lanes(projected, history, taps, dt, na, norm, state, lanes, rows)
    assert prefix.shape == (lanes * rows, HEADS, HEAD_DIM, HEAD_DIM) and gated.shape == (
        lanes * rows,
        module.VALUE_WIDTH,
    )
    for lane in range(lanes):
        tile = torch.zeros_like(projected)
        tile[:rows] = projected[lane * rows : (lane + 1) * rows]
        p_lane, g_lane = module.reference_rows(tile, history[lane], taps, dt, na, norm, state[lane], rows)
        assert torch.equal(prefix[lane * rows : (lane + 1) * rows], p_lane)
        assert torch.equal(gated[lane * rows : (lane + 1) * rows], g_lane)


# ------------------------------------------------------------------------------------------ G3: the q/k-core form


def _blackhole_noc():
    """A Blackhole-like logical -> NoC map (11 x 10 workers, the DRAM / ARC columns 8 and 9 skipped)."""

    return {(x, y): (x + 1 if x < 7 else x + 3, y + 2) for x in range(11) for y in range(10)}


def test_qk_form_kernels_share_the_cb_indices_and_the_compute_kernel():
    compute = _constants("compute.cpp")
    for source in ("reader_qk.cpp", "writer_qk.cpp"):
        for name, index in _constants(source).items():
            if name == "CB_LANEHIST":  # G4: the q/k reader's own CB, declared by run_qk_lanes only (lanes > 1)
                assert index == module.CB_LANEHIST and source == "reader_qk.cpp"
                continue
            assert compute[name] == index, (source, name)
    assert compute["CB_SIGZ"] == module.CB_SIGZ == 28 and module.CB_SIGZ in module.QK_FP32_COPY_CBS
    declared = {index for index, _, _ in module.cb_table(5, 4)} | {module.CB_SNEWC, module.CB_OUTS}
    assert module.CB_SIGZ not in declared  # its own CB, declared by run_qk only
    assert module.READER_QK.endswith("reader_qk.cpp") and module.WRITER_QK.endswith("writer_qk.cpp")
    text = (KERNELS / "compute.cpp").read_text()
    assert 'get_named_compile_time_arg_val("role")' in text and "qk_core(" in text and "value_core(" in text
    # role 0 (the single and lanes forms) is named explicitly by both existing builders
    # (G5) with the tile rows that hold real rows: rows, and B x rows in the per-lane form
    # (G4) and lanes = 1 (the compute's lanes loop is the q/k lanes form's value core only)
    assert 'named={"role": 0, "tile_rows": rows, "lanes": 1}' in inspect.getsource(module.run)
    assert 'named={"role": 0, "tile_rows": lanes * rows, "lanes": 1}' in inspect.getsource(module.run_lanes)
    assert '"role": role, "tile_rows": lanes * rows, "lanes": lanes if role == 1 else 1}' in inspect.getsource(
        module.run_qk_lanes
    )
    for source in ("reader_qk.cpp", "writer_qk.cpp"):
        assert 'get_named_compile_time_arg_val("role")' in (KERNELS / source).read_text()


def test_qk_form_builder_and_the_switch(monkeypatch):
    # run_qk is the q/k lanes form at one lane (G4)
    assert "return run_qk_lanes(projected, [history], taps, constants, norm, [recurrent], [prefix], out, plan)" in (
        inspect.getsource(module.run_qk)
    )
    source = inspect.getsource(module.run_qk_lanes)
    assert "READER_QK," in source and "WRITER_QK," in source and "COMPUTE," in source
    assert "unpack_to_dest_fp32=QK_FP32_COPY_CBS" in source and "fp32_dest=True" in source
    assert "for sem in (0, QK_K_SEM, QK_Q_SEM)" in source and '"verify_rows" if lanes == 1' in source
    assert "outputs=((out, 3), *((p, 1) for p in prefixes))" in source
    run_source = inspect.getsource(module.run)
    assert "qk_from_env() if qk is None else qk" in run_source and "return run_qk(" in run_source
    monkeypatch.delenv(module.QK_ENV, raising=False)
    assert module.qk_from_env() is True
    monkeypatch.setenv(module.QK_ENV, "0")
    assert module.qk_from_env() is False
    monkeypatch.setenv(module.QK_ENV, "maybe")
    with pytest.raises(ValueError):
        module.qk_from_env()


@pytest.mark.parametrize("heads, qk_heads, per_head", [(24, 8, 1), (16, 8, 2), (12, 4, 2)])
def test_qk_placement_covers_each_group_with_noc_rectangles(heads, qk_heads, per_head):
    noc = _blackhole_noc()
    plan = module.qk_placement(noc, 11, 10, heads, qk_heads, module.SPLIT)
    assert plan is not None
    repeat = heads // qk_heads
    assert sorted(plan.value_at) == sorted((h, b) for h in range(heads) for b in range(module.SPLIT))
    used = list(plan.value_at.values()) + [cell for cell, _, _ in plan.qk]
    assert len(set(used)) == len(used)  # one role per core
    assert len(plan.qk) == qk_heads * per_head
    for group in range(qk_heads):
        whiches = sorted(which for _, g, which in plan.qk if g == group)
        assert whiches == ([0, 1] if per_head == 2 else [2])
        dests = {noc[plan.value_at[(group * repeat + r, b)]] for r in range(repeat) for b in range(module.SPLIT)}
        covered = set()
        for x0, y0, x1, y1, n in plan.rectangles[group]:
            cells = {(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)}
            assert len(cells) == n and not cells & covered
            covered |= cells
        assert covered == dests  # the multicasts reach exactly the group's value cores
    # no placement where the value cores alone overflow the grid
    assert module.qk_placement(noc, 11, 10, 48, 16, module.SPLIT) is None


def _exact_cover(cells, rectangles):
    covered = []
    for x0, y0, x1, y1 in rectangles:
        assert x0 <= x1 and y0 <= y1
        covered += [(x, y) for x in range(x0, x1 + 1) for y in range(y0, y1 + 1)]
    assert len(covered) == len(set(covered))  # no overlap
    assert set(covered) == set(cells)  # the same core set


@pytest.mark.parametrize("heads, qk_heads, per_head", [(24, 8, 1), (16, 8, 2), (12, 4, 2)])
def test_qk_core_sets_merge_into_an_exact_rectangle_cover(heads, qk_heads, per_head):
    # dg9: the q/k form's value / q/k / every core sets, as run_qk_lanes builds them, merge into few rectangles that
    # cover exactly the same cores, without overlap
    plan = module.qk_placement(_blackhole_noc(), 11, 10, heads, qk_heads, module.SPLIT)
    value = list(plan.value_at.values())
    qk = [cell for cell, _, _ in plan.qk]
    for cells in (value, qk, value + qk):
        rectangles = fp.cell_rectangles(cells)
        _exact_cover(cells, rectangles)
        assert len(rectangles) < len(set(cells)) or len(set(cells)) <= 2


def test_cell_rectangles_is_an_exact_cover_of_any_cell_set():
    generator = torch.Generator().manual_seed(9)
    assert fp.cell_rectangles([]) == []
    assert fp.cell_rectangles([(3, 4), (3, 4)]) == [(3, 4, 3, 4)]
    assert fp.cell_rectangles([(x, y) for x in range(2, 5) for y in range(1, 7)]) == [(2, 1, 4, 6)]
    for _ in range(200):
        mask = torch.rand(11, 10, generator=generator) < float(torch.rand(1, generator=generator))
        cells = [(x, y) for x in range(11) for y in range(10) if mask[x, y]]
        _exact_cover(cells, fp.cell_rectangles(cells))


def test_qk_merge_switch_and_the_builder(monkeypatch):
    source = inspect.getsource(module.run_qk_lanes)
    assert "merge = qk_merge_from_env()" in source and "fp.cells_to_ranges(cores) if merge else" in source
    assert module.QK_MERGE_ENV == "QWEN38_GDN_ROWS_SCAN_QK_MERGE"
    monkeypatch.delenv(module.QK_MERGE_ENV, raising=False)
    assert module.qk_merge_from_env() is True
    monkeypatch.setenv(module.QK_MERGE_ENV, "0")
    assert module.qk_merge_from_env() is False
    monkeypatch.setenv(module.QK_MERGE_ENV, "maybe")
    with pytest.raises(ValueError):
        module.qk_merge_from_env()
    cores = [ttnn.CoreCoord(x, y) for x in range(2) for y in range(3)] + [ttnn.CoreCoord(5, 5)]
    ranges = fp.cells_to_ranges(cores)
    assert ranges.num_cores() == len(cores) and len(ranges.ranges()) == 2
