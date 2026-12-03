# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The TP1 / TP2 decode-matmul program table (``decode_matmul.TP_DECODE_PROGRAMS``, the default ordered (unrotated,
bitwise) pipeline programs over it ``TP_DECODE_ORDERED_PIPELINE_PROGRAMS``, and the opt-in rotated pipeline programs
``TP_DECODE_PIPELINE_PROGRAMS``) at the process width (``QWEN38_TP`` = 1, 2 or 4; run this file at each): every entry
is a program the DRAM-sharded factory accepts with the one-reader output layout, the weight layouts it implies, the
call sites' shapes it serves, the ``QWEN38_DECODE_TP_PROGRAMS`` modes, the fallback on meshes that run one reader per
bank, and that TP4's programs and layouts do not change.

    QWEN38_TP=2 pytest models/demos/blackhole/qwen38_flash_next/tests/test_decode_matmul_tp_no_device.py
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from models.demos.blackhole.qwen38_flash_next.ttnn import decode_matmul as dm
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

TILE = 32
BANKS = 8
L1_BUDGET_BYTES = 640 * 1024  # per-core L1 a table program's weight / activation buffers may take
TILE_BYTES = {"bf16": 2048, "bf8b": 1088, "bf4b": 576}


class FakeMesh:
    """``dram_grid_size`` and the per-coordinate optimal bank -> worker assignment ``qualify_decode_dram_workers``
    reads; ``rows`` differing max-y per device make the mesh run one reader per bank."""

    def __init__(self, devices: int = 1, banks: int = BANKS, rows=None):
        self.devices = devices
        self.banks = banks
        self.rows = rows or [7] * devices
        self.shape = (1, devices)

    def dram_grid_size(self):
        return SimpleNamespace(x=self.banks, y=1)

    def get_optimal_dram_bank_to_logical_worker_assignment(self, noc, coordinate):
        column = int(coordinate[1]) if hasattr(coordinate, "__getitem__") else 0
        last_row = self.rows[column]
        return {bank: SimpleNamespace(x=bank, y=last_row if bank == 0 else bank % last_row) for bank in range(self.banks)}


@pytest.fixture
def fake_programs(monkeypatch):
    captured = []

    def program_config(**fields):
        captured.append(fields)
        return SimpleNamespace(**fields)

    monkeypatch.setattr(dm.ttnn, "MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig", program_config)
    monkeypatch.setattr(dm.ttnn, "create_sharded_memory_config", lambda *a, **k: ("sharded", a))
    monkeypatch.setattr(dm.ttnn, "MeshCoordinate", lambda row, column: (row, column))
    return captured


def _one_reader_tiles(n: int) -> int:
    return math.ceil(n / (TILE * BANKS))


# The per-device decode linears of each width (K, N, activation storage cores) and the module that runs them.
CALL_SITES = {
    2: {
        "gdn in": (2560, 8256, 8),
        "gdn out": (3072, 2560, 16),
        "qsa q-gate": (2560, 6144, 8),
        "qsa k / v / index q": (2560, 256, 8),
        "qsa index k": (2560, 128, 8),
        "qsa out": (3072, 2560, 16),
        "gr down": (5120, 384, 5),
        "gr up": (384, 5120, 2),
        "router": (2560, 512, 5),
        "shared gate / up": (2560, 320, 5),
        "shared down": (320, 2560, 5),
        "shared scalar": (2560, 1, 5),
        "shared [gate | up | scalar]": (2560, 672, 5),
        "final mixer down": (5120, 320, 5),
        "final mixer up": (320, 5120, 2),
        "mtp input fc (D37)": (2560, 1280, 8),
    },
    1: {
        "gdn in": (2560, 16512, 8),
        "gdn out": (6144, 2560, 16),
        "qsa q-gate": (2560, 12288, 8),
        "qsa k / v / index q": (2560, 512, 8),
        "qsa index k": (2560, 128, 8),
        "qsa out": (6144, 2560, 16),
        "gr down": (10240, 384, 5),
        "gr up": (384, 10240, 2),
        "router": (2560, 512, 5),
        "shared gate / up": (2560, 640, 5),
        "shared down": (640, 2560, 5),
        "shared scalar": (2560, 1, 5),
        "shared [gate | up | scalar]": (2560, 1312, 5),
        "final mixer down": (10240, 320, 5),
        "final mixer up": (320, 10240, 2),
    },
}


TABLES = {
    "programs": dm.TP_DECODE_PROGRAMS,
    "pipeline": dm.TP_DECODE_PIPELINE_PROGRAMS,
    "ordered": dm.TP_DECODE_ORDERED_PIPELINE_PROGRAMS,
}
MODE_TABLES = {
    "on": {**TABLES["programs"], **TABLES["ordered"]},
    "single": dm.TP_DECODE_PROGRAMS,
    "off": {},
    "pipeline": {**TABLES["programs"], **TABLES["pipeline"]},
}


@pytest.fixture
def mode(monkeypatch):
    """Set ``QWEN38_DECODE_TP_PROGRAMS`` for the configs built in the test (the module reads it at import)."""

    def set_mode(value: str) -> None:
        monkeypatch.setattr(dm, "TP_DECODE_PROGRAMS_MODE", value)
        monkeypatch.setattr(dm, "TP_DECODE_PROGRAMS_ENABLED", value != "off")

    return set_mode


@pytest.mark.parametrize(
    "table, key",
    [(name, key) for name, table in TABLES.items() for key in sorted(table)],
    ids=lambda value: "x".join(map(str, value)) if isinstance(value, tuple) else value,
)
def test_table_program_is_one_the_factory_accepts(table, key) -> None:
    k, n, cores = key
    program = TABLES[table][key]
    assert program.pipeline == (table in ("pipeline", "ordered"))
    # the ordered pipeline turns the K-block rotation off; the others keep tt-metal's default
    assert program.rotate_k_blocks == (table != "ordered")
    k_tiles, n_tiles = k // TILE, math.ceil(n / TILE)
    assert k % (TILE * cores) == 0 and (cores <= 8 or cores % 8 == 0)
    shard_tiles = k_tiles // cores
    layout_readers = program.layout_readers
    tiles = math.ceil(n_tiles / (BANKS * layout_readers)) * layout_readers
    # every storage-core variant of one (K, N) shares one layout; a wider layout is named in TP_DECODE_LAYOUT_CHANGES
    # (the pipeline keeps the one-reader layout)
    assert (tiles != _one_reader_tiles(n)) == (table == "programs" and (k, n) in dm.TP_DECODE_LAYOUT_CHANGES)
    if program.pipeline:
        # the pipeline splits any bank width and runs a ragged last K block; its weight blocks (two streams, three
        # deep) and the resident activation stay within the budget
        cn = min(program.readers, tiles)
        passes = math.ceil(math.ceil(tiles / cn) / 8)
        columns = math.ceil(math.ceil(tiles / cn) / passes)
        weight_bytes = 2 * 3 * program.in0_block_w * columns * TILE_BYTES["bf16"]
        activation_bytes = math.ceil(k_tiles / program.in0_block_w) * program.in0_block_w * 2048
        assert weight_bytes + activation_bytes <= L1_BUDGET_BYTES
        if not program.rotate_k_blocks:
            # bitwise only without a K split: no more cores per bank than the bank has column tiles
            assert program.readers <= tiles
        return
    # single-reader program: the block divides K and is a fraction or a whole number of activation shards
    assert k_tiles % program.in0_block_w == 0
    assert shard_tiles % program.in0_block_w == 0 or program.in0_block_w % shard_tiles == 0
    # the readers take equal whole-tile shares of the (unpadded-bank-trimmed) shard
    assert tiles % program.readers == 0
    used_banks = BANKS - (BANKS * tiles - n_tiles) // tiles
    sender = math.ceil(n_tiles / (used_banks * program.readers))
    assert tiles == program.readers * sender
    # three in1 slots of the reader's columns x the K block, at the widest dense tile (bf16)
    assert sender * program.in0_block_w * 3 * TILE_BYTES["bf16"] <= L1_BUDGET_BYTES
    # the one-reader output layout: no storage core is left without a worker writing to it
    per_core_n = math.ceil(n_tiles / cores)
    assert per_core_n * math.ceil(n_tiles / per_core_n) >= n_tiles


def test_tables_cover_call_sites_and_agree_on_layouts() -> None:
    sites = {site for width in CALL_SITES.values() for site in width.values()}
    # every table program serves a TP1 / TP2 call site; the pipeline only replaces programs of the bitwise table
    assert set(dm.TP_DECODE_PROGRAMS) <= sites
    assert set(dm.TP_DECODE_PIPELINE_PROGRAMS) <= set(dm.TP_DECODE_PROGRAMS)
    assert set(dm.TP_DECODE_ORDERED_PIPELINE_PROGRAMS) <= set(dm.TP_DECODE_PROGRAMS)
    assert dm.TP_DECODE_LAYOUT_CHANGES <= {(k, n) for k, n, _ in dm.TP_DECODE_PROGRAMS}
    for table in TABLES.values():
        for k, n, _ in table:
            assert len({program.layout_readers for (pk, pn, _), program in table.items() if (pk, pn) == (k, n)}) == 1


def test_default_runs_the_ordered_pipeline_on_tp2_large_projections() -> None:
    """The default TP2 programs of the four large projections are the unrotated multi-core pipeline with no K split
    (bitwise the single-reader table); TP1 keeps the single-reader table."""

    assert dm.TP_DECODE_ORDERED_PIPELINE_PROGRAMS == {
        (2560, 8256, 8): dm.TPDecodeProgram(3, 4, pipeline=True, rotate_k_blocks=False),
        (3072, 2560, 16): dm.TPDecodeProgram(2, 2, pipeline=True, rotate_k_blocks=False),
        (2560, 6144, 8): dm.TPDecodeProgram(3, 4, pipeline=True, rotate_k_blocks=False),
    }
    assert set(dm.TP_DECODE_ORDERED_PIPELINE_PROGRAMS) <= set(CALL_SITES[2].values())
    with pytest.raises(ValueError, match="multi-core pipeline only"):
        dm.TPDecodeProgram(2, 4, rotate_k_blocks=False)


def test_mode_parsing() -> None:
    assert dm.tp_decode_programs_mode({}) == "on"
    assert dm.tp_decode_programs_mode({dm.TP_DECODE_PROGRAMS_ENV: " Pipeline "}) == "pipeline"
    assert dm.tp_decode_programs_mode({dm.TP_DECODE_PROGRAMS_ENV: "single"}) == "single"
    assert not dm.tp_decode_programs_enabled({dm.TP_DECODE_PROGRAMS_ENV: "off"})
    with pytest.raises(ValueError, match="must be one of"):
        dm.tp_decode_programs_mode({dm.TP_DECODE_PROGRAMS_ENV: "1"})


@pytest.mark.parametrize("program_mode", ["on", "single", "off", "pipeline"])
def test_tp_programs_serve_the_call_sites_with_the_one_reader_output_layout(fake_programs, mode, program_mode) -> None:
    mode(program_mode)
    mesh = FakeMesh(devices=TP_SIZE if TP_SIZE != 4 else 1)
    expected_table = MODE_TABLES
    assert dm.active_tp_decode_programs() == ({} if TP_SIZE == 4 else expected_table[program_mode])
    for name, (k, n, cores) in CALL_SITES.get(TP_SIZE, {}).items():
        program = dm.tp_decode_program(mesh, k, n, cores)
        assert program == expected_table[program_mode].get((k, n, cores)), name
        _, config = dm.dram_sharded_matmul_configs(mesh, k, n, num_cores=cores)
        assert config.per_core_N == math.ceil(n / (TILE * cores)), name
        if program is None:
            continue
        assert config.in0_block_w == program.in0_block_w, name
        assert getattr(config, "num_workers_per_dram_bank", 1) == program.readers, name
        assert getattr(config, "use_multicore_pipeline", False) == program.pipeline, name
        # the field is passed only to turn the rotation off (so the default path builds on any tt-metal)
        assert getattr(config, "rotate_k_blocks", True) == program.rotate_k_blocks, name
        # the weight layout every call site uploads and validates with (requested readers do not matter)
        tiles = dm.bank_tiles(mesh, k, n)
        assert tiles == dm.bank_tiles(mesh, k, n, 2) == dm.bank_tiles(mesh, k, n, 1)
        tag = dm.weight_layout_tag(mesh, k, n, num_workers_per_dram_bank=1)
        assert (tag != "") == (not program.pipeline and (k, n) in dm.TP_DECODE_LAYOUT_CHANGES), name
        if tag:
            assert tag == f"_bank{tiles * TILE}"


@pytest.mark.parametrize("program_mode", ["on", "single", "pipeline"])
def test_tp_programs_need_a_mesh_that_runs_several_readers(fake_programs, mode, program_mode) -> None:
    mode(program_mode)
    if TP_SIZE == 4:
        assert all(dm.tp_decode_program(FakeMesh(), *key) is None for table in TABLES.values() for key in table)
        return
    # a mesh object without the per-device worker query (the other suites' fakes) is one geometry of its bank count
    bare = SimpleNamespace(dram_grid_size=lambda: SimpleNamespace(x=BANKS, y=1))
    assert all(dm.tp_decode_program(bare, *key) is not None for key in dm.active_tp_decode_programs())
    for mesh in (
        FakeMesh(devices=TP_SIZE, banks=7),
        FakeMesh(devices=2, rows=[7, 6]),
        SimpleNamespace(dram_grid_size=lambda: SimpleNamespace(x=7, y=1)),
    ):
        for key, program in dm.active_tp_decode_programs().items():
            if program.readers == 1:
                continue
            k, n, cores = key
            assert dm.tp_decode_program(mesh, k, n, cores) is None
            if int(mesh.dram_grid_size().x) == BANKS:
                # the one-reader layout and today's rules
                assert dm.bank_tiles(mesh, k, n) == _one_reader_tiles(n)
                assert dm.weight_layout_tag(mesh, k, n, num_workers_per_dram_bank=1) == ""
                _, config = dm.dram_sharded_matmul_configs(mesh, k, n, num_cores=cores)
                assert "num_workers_per_dram_bank" not in vars(config) or (k, n) in dm.TWO_WORKER_PROJECTIONS


def test_tp4_programs_and_layouts_are_unchanged(fake_programs) -> None:
    """TP4 keeps the qualified two-reader table, the pipeline set and its layouts (the values the TP4 release ran)."""

    assert dm.TWO_WORKER_PROJECTIONS == {
        (2560, 4160): 8,
        (1536, 2560): 16,
        (2560, 3072): 8,
        (2560, 8192): 40,
        (2560, 7040): 40,
    }
    assert dm.PIPELINE_PROJECTIONS == frozenset({(2560, 8192, 40), (2560, 7040, 40), (320, 2560, 2)})
    if TP_SIZE != 4:
        return
    mesh = FakeMesh(devices=4)
    expected = {
        # (K, N, cores, requested readers): (in0_block_w, per_core_N, readers, pipeline, bank tiles, layout tag)
        (2560, 4160, 8, 2): (5, 18, 2, False, 18, "_bank576"),
        (1536, 2560, 16, 2): (3, 10, 2, False, 10, ""),
        (2560, 3072, 8, 2): (5, 12, 2, False, 12, ""),
        (1536, 2560, 16, 1): (3, 5, 1, False, 10, ""),
        (2560, 8192, 40, 2): (2, 32, 3, True, 32, ""),
        (2560, 7040, 40, 2): (2, 28, 3, True, 28, ""),
        (320, 2560, 2, 1): (5, 40, 3, True, 10, ""),
        (2560, 640, 5, 1): (8, 4, 1, False, 3, ""),
        (2560, 512, 5, 1): (8, 4, 1, False, 2, ""),
        (640, 2560, 5, 1): (4, 16, 1, False, 10, ""),
        (2560, 1280, 8, 1): (5, 5, 1, False, 5, ""),
    }
    for (k, n, cores, readers), (width, per_core_n, workers, pipeline, tiles, tag) in expected.items():
        _, config = dm.dram_sharded_matmul_configs(mesh, k, n, num_cores=cores, num_workers_per_dram_bank=readers)
        assert config.in0_block_w == width, (k, n, cores)
        assert config.per_core_N == per_core_n, (k, n, cores)
        assert getattr(config, "num_workers_per_dram_bank", 1) == workers, (k, n, cores)
        assert getattr(config, "use_multicore_pipeline", False) == pipeline, (k, n, cores)
        assert dm.bank_tiles(mesh, k, n, readers) == tiles, (k, n, cores)
        assert dm.weight_layout_tag(mesh, k, n, num_workers_per_dram_bank=readers) == tag, (k, n, cores)
