# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""DRAM-sharded decode matmul configuration shared by the device modules.

Every decode ``ttnn.linear`` here multiplies one padded tile row of activations by a resident weight; the DRAM-sharded
program streams each weight shard from its own bank into worker cores next to it. Upload the weight with
:func:`dram_sharded_weight_memory_config`, move the activation to the config from :func:`dram_sharded_matmul_configs`,
and call ``ttnn.linear`` with the returned program config and ``memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG``;
both calls of one linear take the same ``num_workers_per_dram_bank``.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Mapping

import ttnn
from models.demos.blackhole.qwen38_flash_next.manifests import ACTIVE_MANIFEST, QWEN4_35B_A3B
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE


def _dram_bank_count(mesh_device) -> int:
    grid = mesh_device.dram_grid_size()
    if grid.y != 1:
        raise ValueError(f"DRAM weight sharding expects an Nx1 bank grid, got {grid.x}x{grid.y}")
    return grid.x


# Readers per DRAM bank for the projections in ``TWO_WORKER_PROJECTIONS`` (Blackhole admits two; bitwise equal to one).
# A bank's shard holds whole tiles per reader, which widens only the GDN input projection (544 -> 576 columns per bank).
DEFAULT_WORKERS_PER_DRAM_BANK = 2
WORKERS_PER_DRAM_BANK = (1, 2)
# (K, N) -> activation storage cores of the decode linears that run two readers per bank: the GDN input (2560 x 4160)
# and output (1536 x 2560) projections, the QSA query-gate (2560 x 3072) and output (1536 x 2560) projections, the
# two LM-head chunk widths (2560 x 8192 and 7040).  The K/V/index projections, the router, the gated-residual linears
# and the shared expert keep one reader.
TWO_WORKER_PROJECTIONS: dict[tuple[int, int], int] = {
    (2560, 4160): 8,
    (1536, 2560): 16,
    (2560, 3072): 8,
    (2560, 8192): 40,
    (2560, 7040): 40,
}
# Decode linears, by (K, N, activation storage cores), that run tt-metal's multi-core DRAM-sharded pipeline
# (``use_multicore_pipeline``) on PIPELINE_WORKERS_PER_DRAM_BANK cores per bank: the LM-head chunks (40 cores) and the
# TP4 final mixer's up projection (2 cores). The per-layer projections keep the single-reader program, because on the
# pipeline their served greedy streams change. The storage-core count is part of the key: the TP2 QSA merged
# projection is also K=2560 x N=7040 (on 8 cores) and must not take the LM-head program.
PIPELINE_WORKERS_PER_DRAM_BANK = 3
PIPELINE_PROJECTIONS: frozenset[tuple[int, int, int]] = frozenset({(2560, 8192, 40), (2560, 7040, 40), (320, 2560, 2)})
# At TP1/TP2 the decode linears are wider (N or K scale by 4 / TP) and the in1 circular buffer of the DRAM-sharded
# program (``per-worker N tiles x in0_block_w x 3`` weight tiles) can outgrow a core's L1. There ``in0_block_w`` is the
# largest one whose in1 buffer fits this budget at BF16 tiles (the widest dense dtype); TP4 keeps its qualified
# programs unchanged.
TP_WIDE_IN1_CB_BUDGET_BYTES = 512 * 1024
_BF16_TILE_BYTES = 2048


@dataclass(frozen=True)
class TPDecodeProgram:
    """The measured DRAM-sharded program of one TP1 / TP2 decode linear (``TP_DECODE_PROGRAMS``).

    ``readers`` cores per DRAM bank run the single-reader program (each takes an equal share of its bank's columns; at
    any reader count and K block every output tile accumulates its K tiles in the same order through fp32 Dest, so the
    output is bitwise the one-reader program's), or with ``pipeline`` tt-metal's multi-core pipeline on ``readers``
    cores per bank. ``in0_block_w`` is the K block in tiles. The output shard layout (``per_core_N``) is the
    one-reader program's in every case: fused consumers read the L1 output shards in place."""

    readers: int
    in0_block_w: int
    pipeline: bool = False
    # pipeline only: tt-metal's K-block rotation (``rotate_k_blocks``). False sums K in order on every core, which with
    # fp32 Dest and no K split (cores per bank <= the bank's column tiles) is bitwise the single-reader program.
    rotate_k_blocks: bool = True

    def __post_init__(self) -> None:
        if self.readers not in (1, 2, 3) or self.in0_block_w < 1:
            raise ValueError(f"decode program needs 1-3 readers per bank and a K block >= 1, got {self}")
        if self.pipeline and self.readers < 2:
            raise ValueError("the multi-core pipeline needs at least two cores per bank")
        if not self.rotate_k_blocks and not self.pipeline:
            raise ValueError("rotate_k_blocks applies to the multi-core pipeline only")

    @property
    def layout_readers(self) -> int:
        """The reader count the weight's bank shard is padded for: the pipeline splits any shard width itself."""

        return 1 if self.pipeline else self.readers


# TP1 / TP2 decode linears by (K, N, activation storage cores): the program of each, measured on a p150
# (tools/qwen38_decode_matmul_bench.py) and qualified bitwise against the one-reader program for every dense dtype
# (tools/qualify_dense_two_readers.py --tp-programs). Used only at TP != 4 and only on meshes that admit several
# readers per bank (qualify_decode_dram_workers); elsewhere the rules above serve. A reader count whose bank shard is
# wider than the one-reader shard changes the weight's DRAM layout: only the GDN in-projection, whose cache name
# carries the layout (weight_layout_tag), may do that (TP_DECODE_LAYOUT_CHANGES).
# Times: device kernel time on one p150 (trace replay; one reader -> table program), 2026-11-18; see the lab note
# "2026-11-18 - q38fn decode matmul". Every K block below keeps the in1 buffer (sender tiles x K block x 3) within
# 640 KiB at BF16 tiles, so QWEN38_DENSE_WEIGHT_DTYPE=bf16 runs them too.
TP_DECODE_PROGRAMS: dict[tuple[int, int, int], TPDecodeProgram] = {
    # TP2
    (2560, 8256, 8): TPDecodeProgram(3, 5),  # GDN in (qkvzab): 137.5 -> 77.9 us
    (3072, 2560, 16): TPDecodeProgram(2, 6),  # GDN out, QSA out: 50.2 -> 31.1 us
    (2560, 6144, 8): TPDecodeProgram(2, 5),  # QSA q-gate: 163.9 -> 52.1 us
    (5120, 384, 5): TPDecodeProgram(2, 16),  # GR down_inject (fp32 out): 25.3 -> 15.9 us
    (384, 5120, 2): TPDecodeProgram(2, 3),  # GR up: 24.5 -> 19.0 us
    (2560, 256, 8): TPDecodeProgram(1, 40),  # QSA K, V, index q: 14.5 -> 7.5 us
    (2560, 320, 5): TPDecodeProgram(2, 16),  # shared gate, up: 10.7 -> 8.0 us
    (320, 2560, 5): TPDecodeProgram(2, 10),  # shared down: 11.3 -> 6.4 us
    (2560, 672, 5): TPDecodeProgram(3, 16),  # shared [gate | up | scalar] (fused shared expert): 13.2 -> 10.0 us
    (5120, 320, 5): TPDecodeProgram(2, 32),  # final mixer down: 19.1 -> 11.2 us
    (320, 5120, 2): TPDecodeProgram(2, 5),  # final mixer up: 30.5 -> 11.7 us
    # MTP input mixer fc_embedding / fc_hidden (D37, 6-tile banks: TP_DECODE_LAYOUT_CHANGES; mtp.py builds the DS copy
    # only under its mtp_mixer_ds switch): 39.45 (the interleaved linear) / 24.2 (one reader) -> 13.65 us
    (2560, 1280, 8): TPDecodeProgram(2, 10),
    # QSA merged [index_q | index_k | qg | k | v] (QS1, qsa.MERGED_ONLY_TP): the single-reader base of its ordered
    # pipeline entry, served only under QWEN38_DECODE_TP_PROGRAMS=single (two readers of 14 tiles keep the in1 buffer
    # within 640 KiB at bf16; untimed; one reader at K block 10, over budget, is 87.7 us). Bitwise by construction.
    (2560, 7040, 8): TPDecodeProgram(2, 5),
    # TP1 and TP2
    (2560, 128, 8): TPDecodeProgram(1, 40),  # QSA index k: 13.7 -> 7.4 us
    (2560, 512, 5): TPDecodeProgram(2, 16),  # router (BF16): 13.7 -> 12.3 us
    (2560, 1, 5): TPDecodeProgram(1, 16),  # shared scalar gate: 9.5 -> 6.9 us
    # TP1
    (2560, 16512, 8): TPDecodeProgram(3, 2),  # GDN in (66-tile banks: TP_DECODE_LAYOUT_CHANGES): 457.5 -> 169.9 us
    (6144, 2560, 16): TPDecodeProgram(2, 6),  # GDN out, QSA out: 98.1 -> 57.4 us
    (2560, 12288, 8): TPDecodeProgram(3, 5),  # QSA q-gate: 543.9 -> 111.9 us
    (10240, 384, 5): TPDecodeProgram(2, 16),  # GR down_inject (fp32 out): 48.2 -> 28.6 us
    (384, 10240, 2): TPDecodeProgram(2, 2),  # GR up: 55.6 -> 35.1 us
    (2560, 512, 8): TPDecodeProgram(2, 40),  # QSA K, V, index q: 14.7 -> 7.9 us
    (2560, 640, 5): TPDecodeProgram(1, 16),  # shared gate, up: 13.2 -> 11.1 us
    (640, 2560, 5): TPDecodeProgram(2, 4),  # shared down: 14.1 -> 10.1 us
    (2560, 1312, 5): TPDecodeProgram(2, 16),  # shared [gate | up | scalar] (fused shared expert): 22.1 -> 13.9 us
    (10240, 320, 5): TPDecodeProgram(2, 64),  # final mixer down: 35.9 -> 18.1 us
    (320, 10240, 2): TPDecodeProgram(2, 5),  # final mixer up: 58.5 -> 20.9 us
}
# (K, N) whose TP_DECODE_PROGRAMS layout is wider than the one-reader layout (their call sites name the cache file by
# weight_layout_tag and validate the loaded members): the TP1 GDN in-projection, 516 column tiles in 8 x 66 (three
# readers of 22) instead of 8 x 65; the TP2 MTP input fc (D37), 40 column tiles in 8 x 6 (two readers of 3) instead of
# 8 x 5 (its DS copy is moved on device from the resident interleaved weight: no tensorbin).
TP_DECODE_LAYOUT_CHANGES: frozenset[tuple[int, int]] = frozenset({(2560, 16512), (2560, 1280)})
# Opt-in (QWEN38_DECODE_TP_PROGRAMS=pipeline), NOT bitwise: tt-metal's multi-core pipeline for the four large BF16-out
# projections, over TP_DECODE_PROGRAMS. Its cores start their K blocks at a rotated position (the factory's ROT = 1),
# which re-associates each output's fp32 K sum: ~1 fp32 ULP, so a BF16 output flips by one ULP only when the sum sits
# within that of a rounding boundary (0-1 elements of 264K-528K per call measured on random data). One-reader layout
# (the TP1 GDN in-projection keeps its 65-tile banks). TP2 end to end (D6, lab note "2026-11-27 - q38fn d6 decode
# pipeline"): device step -1.7 ms at B=1 and B=2; nb-gate v2 FAIL on the short / eval128 median bars, so it stays
# opt-in. The QSA K / V / index linears (one tile per bank: the pipeline also splits K there, ~8 % of the elements
# move) and PLE (interleaved BF16) stay off it: <= 0.1 ms per step together.
TP_DECODE_PIPELINE_PROGRAMS: dict[tuple[int, int, int], TPDecodeProgram] = {
    # TP2 (re-swept on main 7269fba0 by D6, 2026-11-27: table program -> pipeline; K block 2 for the out projections)
    (2560, 8256, 8): TPDecodeProgram(3, 4, pipeline=True),  # GDN in: 77.7 -> 50.8 us
    (3072, 2560, 16): TPDecodeProgram(2, 2, pipeline=True),  # GDN out, QSA out: 30.8 -> 21.8 us
    (2560, 6144, 8): TPDecodeProgram(3, 4, pipeline=True),  # QSA q-gate: 51.7 -> 37.6 us
    # TP1
    (2560, 16512, 8): TPDecodeProgram(3, 4, pipeline=True),  # GDN in: 457.5 -> 97.4 us
    (6144, 2560, 16): TPDecodeProgram(2, 4, pipeline=True),  # GDN out, QSA out: 98.1 -> 43.7 us
    (2560, 12288, 8): TPDecodeProgram(3, 4, pipeline=True),  # QSA q-gate: 543.9 -> 72.7 us
}
# Default on TP2 (D6c, lab note "2026-11-27 - q38fn d6c bitwise pipeline"): the multi-core pipeline with tt-metal's
# K-block rotation off (``rotate_k_blocks=False``) for the four large projections, over TP_DECODE_PROGRAMS. Every core
# sums its K blocks in order; with fp32 Dest, packer_l1_acc off and no K split (cores per bank <= the bank's column
# tiles) each output accumulates its K tiles in the single-reader program's order, so the output is bitwise the
# table's (simulator: fp32 and BF16 outputs, BF8 and BF16 weights, every p2 / p3 x K block 2-8; served gates bitwise
# against main). One-reader weight layout, as the single-reader entries they replace. TP2 B=1 device step -1.7 ms per
# token (the same as the rotated pipeline: unrotated starts cost 0.3-2.8 us per call on one chip). K block 4 for the
# K=2560 projections: K block 2 is ~1 us faster per call on one chip and in the kernel profile, but 0.24 ms per token
# slower in device time (trace replay) at B=1. TP1 keeps the single-reader table.
TP_DECODE_ORDERED_PIPELINE_PROGRAMS: dict[tuple[int, int, int], TPDecodeProgram] = {
    (2560, 8256, 8): TPDecodeProgram(3, 4, pipeline=True, rotate_k_blocks=False),  # GDN in: 77.9 -> 53.7 us
    (3072, 2560, 16): TPDecodeProgram(2, 2, pipeline=True, rotate_k_blocks=False),  # GDN out, QSA out: 31.0 -> 22.7 us
    (2560, 6144, 8): TPDecodeProgram(3, 4, pipeline=True, rotate_k_blocks=False),  # QSA q-gate: 51.9 -> 39.6 us
    # QS1 (2026-12-14): the merged QSA projection [index_q | index_k | qg | k | v] (qsa.MERGED_ONLY_TP), one p150 by
    # trace replay: 193.0 us on the rules' single reader, 44.3 us here (p2 K block 2; p3k2 45.7, p2k4 46.8) against
    # 69.6 us for the five separate linears; bitwise their columns (every p2 / p3 x K block 2-8, r1 x K block 1-10)
    (2560, 7040, 8): TPDecodeProgram(2, 2, pipeline=True, rotate_k_blocks=False),
}
# The TP2 decode programs of the models after the first, by manifest key (the first model's are the tables above, which
# never serve another model's shapes). Each entry keeps the one-reader weight layout (no TP_DECODE_LAYOUT_CHANGES) and
# is bitwise the one-reader program by construction: several single-reader cores per bank (``readers``, a bank shard
# the readers split evenly), or the multi-core pipeline with the K-block rotation off and no K split (cores per bank
# <= the bank's column tiles), as TP_DECODE_ORDERED_PIPELINE_PROGRAMS. Measured on one p150 by
# tools/qwen38_decode_matmul_bench.py --shape-file (trace replay, kernel us, one reader -> entry; every candidate also
# bitwise the one-reader program with model and fp32 outputs), 2026-12-06, lab note
# "2026-12-06 - q4a3b q4a decode fused kernels". The pipeline's K split on one-tile banks (QSA K / V / index, router,
# shared scalar) is not bitwise there, so those take the single-reader program with a wider K block.
MODEL_TP_DECODE_PROGRAMS: dict[str, dict[tuple[int, int, int], TPDecodeProgram]] = {
    QWEN4_35B_A3B.key: {
        (2048, 6208, 8): TPDecodeProgram(3, 4, pipeline=True, rotate_k_blocks=False),  # GDN in: 96.3 -> 34.3 us
        (2048, 2048, 16): TPDecodeProgram(2, 4, pipeline=True, rotate_k_blocks=False),  # GDN / QSA out: 29.9 -> 15.4
        (2048, 4096, 8): TPDecodeProgram(3, 4, pipeline=True, rotate_k_blocks=False),  # QSA q-gate: 58.7 -> 23.3 us
        (2048, 4992, 8): TPDecodeProgram(3, 4, pipeline=True, rotate_k_blocks=False),  # 71.9 -> 27.6 us
        (2048, 256, 8): TPDecodeProgram(1, 16),  # QSA K, V: 9.0 -> 7.0 us
        (2048, 128, 8): TPDecodeProgram(1, 16),  # QSA index k: 8.7 -> 7.0 us
        (4096, 320, 4): TPDecodeProgram(2, 16),  # GR down: 20.6 -> 13.5 us
        (320, 4096, 2): TPDecodeProgram(2, 5),  # GR up: 15.7 -> 14.1 us
        (2048, 256, 4): TPDecodeProgram(1, 16),  # router (BF16 9.2 -> 7.0 us), shared gate / up (8.8 -> 6.7 us)
        (256, 2048, 4): TPDecodeProgram(3, 4, pipeline=True, rotate_k_blocks=False),  # shared down: 7.4 -> 4.1 us
        (2048, 544, 4): TPDecodeProgram(3, 16),  # shared [gate | up | scalar]: 11.0 -> 8.3 us
        (2048, 1, 4): TPDecodeProgram(1, 16),  # shared scalar gate: 7.8 -> 5.9 us
        (4096, 256, 4): TPDecodeProgram(1, 16),  # final mixer down: 15.8 -> 10.8 us
        (256, 4096, 2): TPDecodeProgram(3, 4, pipeline=True, rotate_k_blocks=False),  # final mixer up: 9.7 -> 6.2 us
        (2048, 8192, 32): TPDecodeProgram(3, 4, pipeline=True, rotate_k_blocks=False),  # LM head chunk: 176.0 -> 41.5
        (2048, 7040, 32): TPDecodeProgram(3, 4, pipeline=True, rotate_k_blocks=False),  # LM head last: 152.8 -> 37.5
    },
}
# ``QWEN38_DECODE_TP_PROGRAMS``: ``on`` (default) TP_DECODE_PROGRAMS with TP_DECODE_ORDERED_PIPELINE_PROGRAMS over it;
# ``single`` TP_DECODE_PROGRAMS alone (the single-reader table before D6c: the same bits, for timing A/B); ``off`` the
# rules above instead of the table (A/B runs; the table's wider layouts are other cache files, so both coexist);
# ``pipeline`` TP_DECODE_PROGRAMS with TP_DECODE_PIPELINE_PROGRAMS over it (rotated, not bitwise; numerics A/B against
# the CPU oracle).
TP_DECODE_PROGRAMS_ENV = "QWEN38_DECODE_TP_PROGRAMS"
TP_DECODE_PROGRAM_MODES = ("on", "single", "off", "pipeline")


def tp_decode_programs_mode(environ: Mapping[str, str] | None = None) -> str:
    raw = (os.environ if environ is None else environ).get(TP_DECODE_PROGRAMS_ENV, "on").strip().lower()
    if raw not in TP_DECODE_PROGRAM_MODES:
        raise ValueError(f"{TP_DECODE_PROGRAMS_ENV} must be one of {TP_DECODE_PROGRAM_MODES}, got {raw!r}")
    return raw


def tp_decode_programs_enabled(environ: Mapping[str, str] | None = None) -> bool:
    return tp_decode_programs_mode(environ) != "off"


TP_DECODE_PROGRAMS_MODE = tp_decode_programs_mode()
TP_DECODE_PROGRAMS_ENABLED = TP_DECODE_PROGRAMS_MODE != "off"


def active_tp_decode_programs() -> dict[tuple[int, int, int], TPDecodeProgram]:
    """The TP1 / TP2 program table this process runs (empty at TP4 and with ``QWEN38_DECODE_TP_PROGRAMS=off``)."""

    if TP_SIZE == 4 or not TP_DECODE_PROGRAMS_ENABLED:
        return {}
    if not ACTIVE_MANIFEST.reference_dims:
        # a later model: its own TP2 table (``single``: its single-reader entries; no rotated pipeline table)
        table = MODEL_TP_DECODE_PROGRAMS.get(ACTIVE_MANIFEST.key, {}) if TP_SIZE == 2 else {}
        if TP_DECODE_PROGRAMS_MODE == "single":
            return {key: program for key, program in table.items() if not program.pipeline}
        return table
    if TP_DECODE_PROGRAMS_MODE == "pipeline":
        return {**TP_DECODE_PROGRAMS, **TP_DECODE_PIPELINE_PROGRAMS}
    if TP_DECODE_PROGRAMS_MODE == "single":
        return TP_DECODE_PROGRAMS
    return {**TP_DECODE_PROGRAMS, **TP_DECODE_ORDERED_PIPELINE_PROGRAMS}


def _one_reader_bank_tiles(n: int, banks: int) -> int:
    return math.ceil(n / (ttnn.TILE_SIZE * banks))


def tp_multi_reader_mesh(mesh_device) -> bool:
    """Whether ``mesh_device`` runs several cores per DRAM bank: eight banks and one bank -> worker geometry on every
    device (``qualify_decode_dram_workers``, the TP4 builder's two-reader check). A mesh object without the per-device
    worker query (the no-device suites' fakes, which model the bank count only) counts as one geometry."""

    if not hasattr(mesh_device, "get_optimal_dram_bank_to_logical_worker_assignment"):
        return _dram_bank_count(mesh_device) == 8
    return qualify_decode_dram_workers(mesh_device, DEFAULT_WORKERS_PER_DRAM_BANK)[0] != 1


def tp_decode_program(mesh_device, k: int, n: int, num_cores: int) -> TPDecodeProgram | None:
    """The ``TP_DECODE_PROGRAMS`` program a ``K x N`` decode linear on ``num_cores`` storage cores runs at this TP
    width on ``mesh_device``, or ``None`` (TP4, a shape not in the table, or a mesh that runs one reader per bank)."""

    program = active_tp_decode_programs().get((k, n, num_cores))
    if program is None or (program.readers > 1 and not tp_multi_reader_mesh(mesh_device)):
        return None
    return program


def _tp_layout_readers(mesh_device, k: int, n: int) -> int | None:
    """The bank-layout reader count of ``K x N`` at this TP width from ``TP_DECODE_PROGRAMS`` (every storage-core
    variant of one (K, N) shares one layout), or ``None``."""

    programs = [program for (pk, pn, _), program in active_tp_decode_programs().items() if (pk, pn) == (k, n)]
    if not programs:
        return None
    layouts = {program.layout_readers for program in programs}
    if len(layouts) != 1:
        raise ValueError(f"TP decode programs of K={k}, N={n} disagree on the weight layout: {sorted(layouts)}")
    if any(program.readers > 1 for program in programs) and not tp_multi_reader_mesh(mesh_device):
        return None
    return layouts.pop()


def qualified_workers_per_dram_bank(k: int, n: int, requested: int) -> int:
    """The readers per bank a ``K x N`` decode linear runs with: ``requested``, except that at TP1/TP2 a shape outside
    ``TWO_WORKER_PROJECTIONS`` (only the TP4 shapes and the LM-head chunks were qualified for two readers) runs one.
    At TP4 an unqualified two-reader request still raises in ``bank_tiles``."""

    validate_decode_dram_workers(requested)
    if TP_SIZE != 4 and requested != 1 and (k, n) not in TWO_WORKER_PROJECTIONS:
        return 1
    return requested


def validate_decode_dram_workers(value) -> int:
    if type(value) is not int or value not in WORKERS_PER_DRAM_BANK:
        raise ValueError(f"decode DRAM workers per bank must be one of {WORKERS_PER_DRAM_BANK}, got {value!r}")
    return value


# ``bf8`` (default) | ``bf16`` | ``bf4``: the dtype of the resident dense decode matmul weights (GDN, QSA, shared
# expert, LM head, final mixer, MTP fc); ``QWEN38_DENSE_WEIGHT_DTYPE_<M>`` overrides one module. Those matmuls run
# HiFi4 / HiFi2 / LoFi for BF16 / BFP8 / BFP4 with fp32 accumulation. The embedding, router, norms, GDN conv taps /
# dt_bias / A_log, PLE tables and GR mixers stay BF16 (the fused gr_read uses BF16 circular buffers). Converted
# tensorbins carry the dtype tag in their name, so caches of different dtypes never collide.
DENSE_DTYPE_ENV = "QWEN38_DENSE_WEIGHT_DTYPE"
DEFAULT_DENSE_DTYPE_NAME = "bf8"
DENSE_MODULES = ("gdn", "qsa", "shared_expert", "lm_head", "final_mixer", "mtp")
DENSE_DTYPE_NAMES: dict[str, Any] = {"bf16": ttnn.bfloat16, "bf8": ttnn.bfloat8_b, "bf4": ttnn.bfloat4_b}
DENSE_DTYPE_TAGS: dict[Any, str] = {ttnn.bfloat16: "bf16", ttnn.bfloat8_b: "bf8b", ttnn.bfloat4_b: "bf4b"}
DENSE_MATH_FIDELITY_NAMES: dict[Any, str] = {ttnn.bfloat16: "HiFi4", ttnn.bfloat8_b: "HiFi2", ttnn.bfloat4_b: "LoFi"}
# One 32x32 tile: 1024 bf16 values; 1024 one-byte mantissas + 64 shared exponents; 512 bytes of 4-bit mantissas + 64.
DENSE_TILE_BYTES: dict[Any, int] = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576}
# Dtypes whose one- and two-reader programs were checked bitwise equal on device for every TWO_WORKER_PROJECTIONS shape
# (tools/qualify_dense_two_readers.py); any other dtype runs one reader everywhere.
TWO_READER_QUALIFIED_DTYPES: frozenset = frozenset({ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b})


def parse_dense_weight_dtype(raw: str, *, source: str = DENSE_DTYPE_ENV):
    key = raw.strip().lower()
    if key not in DENSE_DTYPE_NAMES:
        raise ValueError(f"{source} must be one of {tuple(DENSE_DTYPE_NAMES)}, got {raw!r}")
    return DENSE_DTYPE_NAMES[key]


def dense_dtype_tag(dtype) -> str:
    """``bf16`` / ``bf8b`` / ``bf4b``; any other dtype is refused."""

    if dtype not in DENSE_DTYPE_TAGS:
        raise ValueError(f"dense weight dtype must be one of {tuple(DENSE_DTYPE_TAGS)}, got {dtype!r}")
    return DENSE_DTYPE_TAGS[dtype]


def dense_math_fidelity_name(dtype) -> str:
    """The ``ttnn.MathFidelity`` member a matmul on ``dtype`` weights runs with (HiFi4 / HiFi2 / LoFi)."""

    dense_dtype_tag(dtype)
    return DENSE_MATH_FIDELITY_NAMES[dtype]


def dense_weight_name(name: str, dtype) -> str:
    """The cache file name of a converted matmul weight: ``name`` itself for BF16 (the production tensorbins), else
    ``name`` plus the dtype tag, so a bf8 / bf4 tensorbin never shadows or overwrites a bf16 one."""

    tag = dense_dtype_tag(dtype)
    return name if dtype == ttnn.bfloat16 else f"{name}.{tag}"


@dataclass(frozen=True)
class DenseWeightPlan:
    """Per module (DENSE_MODULES) the resident dense matmul weights' dtype."""

    dtypes: Mapping[str, Any]

    def __post_init__(self) -> None:
        if tuple(self.dtypes) != DENSE_MODULES:
            raise ValueError(f"dense weight plan must name {DENSE_MODULES} in order, got {tuple(self.dtypes)}")
        for dtype in self.dtypes.values():
            dense_dtype_tag(dtype)

    def dtype(self, module: str):
        return self.dtypes[module]

    def tag(self, module: str) -> str:
        return dense_dtype_tag(self.dtypes[module])

    @property
    def name(self) -> str:
        """``bf16`` / ``bf8`` / ``bf4`` when every module agrees, else ``mixed``."""

        names = {next(n for n, d in DENSE_DTYPE_NAMES.items() if d == dtype) for dtype in self.dtypes.values()}
        return names.pop() if len(names) == 1 else "mixed"

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "modules": {
                module: {"dtype": self.tag(module), "math_fidelity": dense_math_fidelity_name(dtype)}
                for module, dtype in self.dtypes.items()
            },
            "kept_bf16": [
                "embedding table",
                "router mlp.gate",
                "norms",
                "gdn conv taps / dt_bias / A_log",
                "ple",
                "gr mixers (the fused gr_read program streams BF16 tiles)",
            ],
        }


def default_dense_weight_plan(environ: Mapping[str, str] | None = None) -> DenseWeightPlan:
    """``QWEN38_DENSE_WEIGHT_DTYPE`` (bf8 when unset) per module, ``QWEN38_DENSE_WEIGHT_DTYPE_<MODULE>`` over it."""

    env = os.environ if environ is None else environ
    base = parse_dense_weight_dtype(env.get(DENSE_DTYPE_ENV, "").strip() or DEFAULT_DENSE_DTYPE_NAME)
    dtypes = {}
    for module in DENSE_MODULES:
        key = f"{DENSE_DTYPE_ENV}_{module.upper()}"
        raw = env.get(key, "").strip()
        dtypes[module] = parse_dense_weight_dtype(raw, source=key) if raw else base
    return DenseWeightPlan(dtypes)


# D36: a drafter-only copy of the LM head. ``QWEN38_MTP_DRAFT_LM_HEAD_DTYPE`` (bf16 / bf8 / bf4; unset, off, 0, none
# or shared: the drafter shares the verify head; the verify head's own dtype is the same) builds a second set of LM-head
# chunks that only the MTP drafter's head calls read; the verify head keeps the dense plan's ``lm_head`` dtype. D39: only
# the split form's sampled-draft twins read it (the passes whose next drafts are sampled draws; mtp_v2.sampled_draft_head);
# the launchers set bf4 on the validated launches (tools/qwen38_pinned_cache.sh qwen38_draft_lm_head_gate), and
# ``bf8`` (or ``off``) is the kill switch.
# ``QWEN38_MTP_DRAFT_LM_HEAD_FIDELITY`` (LoFi / HiFi2 / HiFi3 / HiFi4) overrides the dtype's DENSE_MATH_FIDELITY_NAMES
# entry.
DRAFT_LM_HEAD_DTYPE_ENV = "QWEN38_MTP_DRAFT_LM_HEAD_DTYPE"
DRAFT_LM_HEAD_FIDELITY_ENV = "QWEN38_MTP_DRAFT_LM_HEAD_FIDELITY"
MATH_FIDELITY_NAMES = ("LoFi", "HiFi2", "HiFi3", "HiFi4")
DRAFT_LM_HEAD_SHARED_VALUES = ("", "off", "0", "none", "shared")  # the drafter shares the verify head


@dataclass(frozen=True)
class DraftLMHeadPlan:
    """The drafter's head (``dtype`` None: share the verify head)."""

    dtype: Any = None
    fidelity: str | None = None


def _parse_fidelity(raw: str, *, source: str) -> str | None:
    key = raw.strip()
    if not key:
        return None
    for name in MATH_FIDELITY_NAMES:
        if key.lower() == name.lower():
            return name
    raise ValueError(f"{source} must be one of {MATH_FIDELITY_NAMES}, got {raw!r}")


def draft_lm_head_plan(environ: Mapping[str, str] | None = None) -> DraftLMHeadPlan:
    """``QWEN38_MTP_DRAFT_LM_HEAD_{DTYPE,FIDELITY}``; both unset: the drafter shares the verify head (the default)."""

    env = os.environ if environ is None else environ

    def dtype_of(key):
        raw = env.get(key, "").strip()
        if raw.lower() in DRAFT_LM_HEAD_SHARED_VALUES:
            return None
        return parse_dense_weight_dtype(raw, source=key)

    return DraftLMHeadPlan(
        dtype=dtype_of(DRAFT_LM_HEAD_DTYPE_ENV),
        fidelity=_parse_fidelity(env.get(DRAFT_LM_HEAD_FIDELITY_ENV, ""), source=DRAFT_LM_HEAD_FIDELITY_ENV),
    )


def mesh_dram_bank_worker_signatures(mesh_device) -> dict[tuple[int, int], tuple[tuple[int, int], ...]]:
    """Per mesh coordinate, the DRAM bank -> worker core order the DRAM-sharded matmul reads in1 with (NOC 0)."""

    rows, columns = (int(extent) for extent in mesh_device.shape)
    signatures: dict[tuple[int, int], tuple[tuple[int, int], ...]] = {}
    for row in range(rows):
        for column in range(columns):
            assignment = mesh_device.get_optimal_dram_bank_to_logical_worker_assignment(
                ttnn.NOC.RISCV_0_default, ttnn.MeshCoordinate(row, column)
            )
            signatures[(row, column)] = tuple(
                (int(assignment[bank].x), int(assignment[bank].y)) for bank in sorted(assignment)
            )
    return signatures


def mesh_device_geometries(mesh_device) -> tuple[tuple[int, int], ...]:
    """Per mesh coordinate (row-major): (DRAM bank count, max y + 1 of the optimal bank reader cores).

    Harvesting moves columns, not rows, so dies harvested in different columns share this geometry; tt-metal's own
    geometry check refuses differing columns at the first program build."""

    signatures = mesh_dram_bank_worker_signatures(mesh_device)
    out = []
    for coordinate in sorted(signatures):
        cores = signatures[coordinate]
        out.append((len(cores), max(y for _, y in cores) + 1))
    return tuple(out)


def decode_dram_workers_placement(mesh_device) -> str:
    """Where the two-reader programs' shared bank -> worker placement comes from: ``"identical"`` when every device
    reports the same optimal assignment, else ``"reference (r, c); other optimal readers at [...]"`` (tt-metal places
    the reference device's assignment on every device; the named devices read those banks from a further worker)."""

    signatures = mesh_dram_bank_worker_signatures(mesh_device)
    if len(set(signatures.values())) == 1:
        return "identical"
    reference_coordinate = min(signatures)
    differing = sorted(
        coordinate for coordinate, signature in signatures.items() if signature != signatures[reference_coordinate]
    )
    return f"reference {reference_coordinate}; other optimal readers at {differing}"


def qualify_decode_dram_workers(mesh_device, requested: int) -> tuple[int, str | None]:
    """The readers per DRAM bank this mesh admits: ``requested``, or 1 with the reason.

    tt-metal places the reference device's bank -> worker assignment on every device; readers address shards by bank
    id, so this is only a locality choice and stays bitwise. One reader remains when a device's bank count or worker-row
    extent differs from the reference's, or the bank count is not the eight ``TWO_WORKER_PROJECTIONS`` was qualified on.
    """

    validate_decode_dram_workers(requested)
    if requested == 1:
        return 1, None
    banks = _dram_bank_count(mesh_device)
    if banks != 8:
        return 1, (
            f"one reader per DRAM bank: the two-reader projections were qualified on 8 DRAM banks, this mesh has {banks}"
        )
    geometries = mesh_device_geometries(mesh_device)
    if len(set(geometries)) > 1:
        differing = sorted(index for index, geometry in enumerate(geometries) if geometry != geometries[0])
        return 1, (
            f"one reader per DRAM bank: the shared two-reader placement cannot be validated, the devices at mesh indices "
            f"{differing} have another DRAM bank count or worker-row extent than device 0 ({geometries[0]} vs "
            f"{[geometries[index] for index in differing]})"
        )
    return requested, None


def bank_tiles(mesh_device, k: int, n: int, num_workers_per_dram_bank: int = 1) -> int:
    """Weight tiles per DRAM bank: ``n`` over the banks, padded to whole tiles per reader. At TP1 / TP2 a shape in
    ``TP_DECODE_PROGRAMS`` takes its program's layout whatever the request."""

    num_workers_per_dram_bank = qualified_workers_per_dram_bank(k, n, num_workers_per_dram_bank)
    banks = _dram_bank_count(mesh_device)
    tp_readers = _tp_layout_readers(mesh_device, k, n)
    if tp_readers is not None:
        return math.ceil(n / (ttnn.TILE_SIZE * banks * tp_readers)) * tp_readers
    if num_workers_per_dram_bank != 1 and (banks != 8 or (k, n) not in TWO_WORKER_PROJECTIONS):
        raise ValueError(f"two readers per DRAM bank are not qualified for banks={banks}, K={k}, N={n}")
    return math.ceil(n / (ttnn.TILE_SIZE * banks * num_workers_per_dram_bank)) * num_workers_per_dram_bank


def dram_sharded_weight_memory_config(mesh_device, k: int, n: int, *, num_workers_per_dram_bank: int = 1):
    """WIDTH_SHARDED DRAM layout for one local ``[1, 1, k, n]`` linear weight."""

    banks = _dram_bank_count(mesh_device)
    bank_width = bank_tiles(mesh_device, k, n, num_workers_per_dram_bank) * ttnn.TILE_SIZE
    bank_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    shard_spec = ttnn.ShardSpec(bank_grid, (k, bank_width), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, shard_spec)


def weight_layout_tag(mesh_device, k: int, n: int, *, num_workers_per_dram_bank: int) -> str:
    """``""`` when the bank shard is the one-reader layout, else ``_bank<columns>``: the cache-file suffix of a weight
    whose padding changed, so a tensorbin of the narrower layout is never loaded into the wider allocation
    (``ttnn.as_tensor`` loads a cached tensorbin in the layout it was written in)."""

    tiles = bank_tiles(mesh_device, k, n, num_workers_per_dram_bank)
    one_reader = _one_reader_bank_tiles(n, _dram_bank_count(mesh_device))
    return "" if tiles == one_reader else f"_bank{tiles * ttnn.TILE_SIZE}"


def validate_dram_sharded_weight(tensor, mesh_device, k: int, n: int, *, num_workers_per_dram_bank: int) -> None:
    """Every device member of ``tensor`` holds the bank layout its decode linear runs on (a stale tensorbin fails)."""

    expected = dram_sharded_weight_memory_config(mesh_device, k, n, num_workers_per_dram_bank=num_workers_per_dram_bank)
    members = ttnn.get_device_tensors(tensor)
    if not members:
        raise ValueError(f"decode weight K={k}, N={n} has no device members")
    for member in members:
        if member.memory_config() != expected:
            raise ValueError(
                f"decode weight K={k}, N={n} is not in the {num_workers_per_dram_bank}-reader DRAM bank layout "
                f"(a stale tensorbin?): {member.memory_config()} != {expected}"
            )


def dram_sharded_matmul_configs(mesh_device, k: int, n: int, *, num_cores: int, num_workers_per_dram_bank: int = 1):
    """Activation memory config plus program config for one decode linear.

    ``num_cores`` is the L1 storage grid of the width-sharded activation; it only needs to split ``k`` into whole tiles
    per core. ``per_core_N`` is the activation grid's share of ``n`` with one reader, the bank's tiles with two.
    """

    tp_program = tp_decode_program(mesh_device, k, n, num_cores)
    if tp_program is not None:
        return _tp_decode_configs(mesh_device, k, n, num_cores, tp_program)
    num_workers_per_dram_bank = qualified_workers_per_dram_bank(k, n, num_workers_per_dram_bank)
    tiles = bank_tiles(mesh_device, k, n, num_workers_per_dram_bank)
    if num_workers_per_dram_bank != 1 and num_cores != TWO_WORKER_PROJECTIONS[(k, n)]:
        raise ValueError(
            f"two readers per bank for K={k}, N={n} were qualified with {TWO_WORKER_PROJECTIONS[(k, n)]} activation "
            f"storage cores, got {num_cores}"
        )
    activation_memory_config = _activation_memory_config(k, num_cores)
    k_tiles_per_core = k // (ttnn.TILE_SIZE * num_cores)
    widths = [width for width in range(8, 0, -1) if k_tiles_per_core % width == 0]
    in0_block_w = widths[0]
    if TP_SIZE != 4:
        banks = _dram_bank_count(mesh_device)
        sender_tiles = math.ceil(math.ceil(n / ttnn.TILE_SIZE) / (banks * num_workers_per_dram_bank))
        fitting = [w for w in widths if sender_tiles * w * 3 * _BF16_TILE_BYTES <= TP_WIDE_IN1_CB_BUDGET_BYTES]
        in0_block_w = fitting[0] if fitting else widths[-1]
    if (k, n, num_cores) in PIPELINE_PROJECTIONS:
        workers = {"num_workers_per_dram_bank": PIPELINE_WORKERS_PER_DRAM_BANK, "use_multicore_pipeline": True}
    else:
        # one reader leaves the field at its default (1)
        workers = {} if num_workers_per_dram_bank == 1 else {"num_workers_per_dram_bank": num_workers_per_dram_bank}
    program_config = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
        in0_block_w=in0_block_w,
        per_core_M=1,
        per_core_N=math.ceil(n / (ttnn.TILE_SIZE * num_cores)) if num_workers_per_dram_bank == 1 else tiles,
        fused_activation=None,
        **workers,
    )
    return activation_memory_config, program_config


def _activation_memory_config(k: int, num_cores: int):
    """The decode activation's L1 width shard: one 32-row tile row, ``k`` over ``num_cores`` storage cores."""

    if num_cores <= 8:
        storage_grid = ttnn.CoreGrid(x=num_cores, y=1)
    elif num_cores % 8 == 0 and num_cores <= 64:
        storage_grid = ttnn.CoreGrid(x=8, y=num_cores // 8)
    else:
        raise ValueError(f"decode matmul storage grid must be rectangular over 8 columns, got {num_cores} cores")
    if k % (ttnn.TILE_SIZE * num_cores):
        raise ValueError(f"K={k} does not split into whole tiles over {num_cores} storage cores")
    return ttnn.create_sharded_memory_config(
        (ttnn.TILE_SIZE, k // num_cores),
        storage_grid,
        ttnn.ShardStrategy.WIDTH,
        ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def _tp_decode_configs(mesh_device, k: int, n: int, num_cores: int, program: TPDecodeProgram):
    """Activation memory config plus program config of a ``TP_DECODE_PROGRAMS`` linear: the one-reader output
    layout, the table's readers / K block / program."""

    activation_memory_config = _activation_memory_config(k, num_cores)
    k_tiles = k // ttnn.TILE_SIZE
    shard_tiles = k_tiles // num_cores
    if not program.pipeline and (
        k_tiles % program.in0_block_w
        or (shard_tiles % program.in0_block_w and program.in0_block_w % shard_tiles)
        or (program.in0_block_w > shard_tiles and program.in0_block_w // shard_tiles > num_cores)
    ):
        raise ValueError(f"K block {program.in0_block_w} does not tile K={k} over {num_cores} storage cores")
    tiles = bank_tiles(mesh_device, k, n)
    if not program.pipeline and tiles % program.readers:
        raise ValueError(f"{program.readers} readers do not split the {tiles}-tile bank shard of K={k}, N={n}")
    if program.readers == 1:
        workers = {}
    elif program.pipeline:
        workers = {"num_workers_per_dram_bank": program.readers, "use_multicore_pipeline": True}
        if not program.rotate_k_blocks:
            workers["rotate_k_blocks"] = False
    else:
        workers = {"num_workers_per_dram_bank": program.readers}
    program_config = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
        in0_block_w=program.in0_block_w,
        per_core_M=1,
        per_core_N=math.ceil(n / (ttnn.TILE_SIZE * num_cores)),
        fused_activation=None,
        **workers,
    )
    return activation_memory_config, program_config


def _largest_divisor(value: int, cap: int) -> int:
    return next(divisor for divisor in range(min(value, cap), 0, -1) if value % divisor == 0)


def prefill_matmul_program_config(mesh_device, rows: int, k: int, n: int):
    """The 2D-multicast program config of a ``[rows, k] x [k, n]`` prefill-slab linear on interleaved operands.

    The grid width keeps the widest output subblock (the automatic config is slower on the K = 2560 linears);
    ``in0_block_w`` is the largest divisor of the K tiles up to 8; the output subblock is one tile high and up to four
    wide (fp32 accumulation halves the destination registers).
    """

    grid = mesh_device.compute_with_storage_grid_size()
    m_tiles, k_tiles, n_tiles = rows // ttnn.TILE_SIZE, k // ttnn.TILE_SIZE, math.ceil(n / ttnn.TILE_SIZE)
    if rows % ttnn.TILE_SIZE or k % ttnn.TILE_SIZE:
        raise ValueError(f"prefill linear needs whole row and K tiles, got rows={rows} k={k}")
    best_cols, best_key = 1, None
    for cols in range(1, min(int(grid.x), n_tiles) + 1):
        key = (_largest_divisor(math.ceil(n_tiles / cols), 4), cols)
        if best_key is None or key > best_key:
            best_key, best_cols = key, cols
    grid_rows = min(int(grid.y), m_tiles)
    per_core_n = math.ceil(n_tiles / best_cols)
    return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
        compute_with_storage_grid_size=(best_cols, grid_rows),
        in0_block_w=_largest_divisor(k_tiles, 8),
        out_subblock_h=1,
        out_subblock_w=_largest_divisor(per_core_n, 4),
        per_core_M=math.ceil(m_tiles / grid_rows),
        per_core_N=per_core_n,
        transpose_mcast=False,
        fused_activation=None,
        fuse_batch=False,
    )


def is_dram_interleaved(tensor) -> bool:
    """``tensor`` lives DRAM interleaved: its memory config equals ``ttnn.DRAM_MEMORY_CONFIG`` or has the interleaved
    layout in a DRAM buffer (the no-device fakes' configs carry neither attribute: not interleaved)."""

    config = tensor.memory_config()
    if config == ttnn.DRAM_MEMORY_CONFIG:
        return True
    layout, buffer = getattr(config, "memory_layout", None), getattr(config, "buffer_type", None)
    if layout is None or buffer is None:
        return False
    return layout == ttnn.TensorMemoryLayout.INTERLEAVED and buffer == ttnn.BufferType.DRAM


def interleaved_weight(weight):
    """``(weight in DRAM interleaved, owned)``: a resident interleaved weight itself (``owned`` False: never released;
    ``ttnn.to_memory_config`` would hand back the same tensor), else an interleaved copy the caller releases."""

    if is_dram_interleaved(weight):
        return weight, False
    return ttnn.to_memory_config(weight, ttnn.DRAM_MEMORY_CONFIG), True


def prefill_linear(activation, weight, program_config, *, compute_kernel_config, dtype=None):
    """One prefill-slab linear on an interleaved copy of the resident DRAM-width-sharded ``weight``, released after
    (a resident interleaved weight is read in place: no copy).

    The 2D-multicast program admits a sharded in1 but reads it wrong, hence the copy."""

    weight_interleaved, owned = interleaved_weight(weight)
    try:
        return ttnn.linear(
            activation,
            weight_interleaved,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            program_config=program_config,
            compute_kernel_config=compute_kernel_config,
            dtype=dtype,
        )
    finally:
        if owned:
            ttnn.deallocate(weight_interleaved)


def dram_sharded_row_tiles(rows, activation_memory_config) -> list:
    """The four 32-row tiles of an interleaved ``[1,1,128,W]`` activation, each moved into a decode linear's
    activation shard (``None``: left interleaved). The DRAM-sharded program admits one row tile per call; the slice
    bounds are literal (captured bodies carry no host-int shape op). The caller deallocates the tiles."""

    width = rows.shape[3]
    if tuple(int(value) for value in rows.shape) != (1, 1, 4 * ttnn.TILE_SIZE, width):
        raise ValueError(f"row tiles need a [1,1,128,W] activation, got {list(rows.shape)}")
    tiles = []
    for tile in (
        ttnn.slice(rows, (0, 0, 0, 0), (1, 1, ttnn.TILE_SIZE, width), memory_config=ttnn.DRAM_MEMORY_CONFIG),
        ttnn.slice(
            rows, (0, 0, ttnn.TILE_SIZE, 0), (1, 1, 2 * ttnn.TILE_SIZE, width), memory_config=ttnn.DRAM_MEMORY_CONFIG
        ),
        ttnn.slice(
            rows,
            (0, 0, 2 * ttnn.TILE_SIZE, 0),
            (1, 1, 3 * ttnn.TILE_SIZE, width),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        ),
        ttnn.slice(
            rows,
            (0, 0, 3 * ttnn.TILE_SIZE, 0),
            (1, 1, 4 * ttnn.TILE_SIZE, width),
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
        ),
    ):
        if activation_memory_config is None:
            tiles.append(tile)
            continue
        sharded = ttnn.to_memory_config(tile, activation_memory_config)
        ttnn.deallocate(tile)
        if tuple(int(value) for value in sharded.shape) != (1, 1, ttnn.TILE_SIZE, width):
            raise RuntimeError(f"row tile in the activation shard is {list(sharded.shape)}, expected [1,1,32,{width}]")
        tiles.append(sharded)
    return tiles
