#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Microbenchmark of the hybrid (TP1 / TP2) DRAM-sharded decode linears on one Blackhole chip.

For every per-device decode linear of the given widths (``--tp 1 2``; the shapes are the per-device ones, so one chip
serves both) the tool uploads one random weight in each bank layout it needs and multiplies the same 32-row activation
by it under each program variant:

- ``current``: the program the model ran before ``decode_matmul.TP_DECODE_PROGRAMS`` (``decode_matmul`` at TP != 4
  with the table off, GDN's own K-block narrowing for the GDN projections);
- ``r<R>w<W>``: the single-reader DRAM-sharded program with R readers per bank (1..3) and K block W, the output shard
  layout (``per_core_N``) left as the one-reader program writes it;
- ``p<C>k<KB>``: the multi-core pipeline (``use_multicore_pipeline``) with C cores per bank and K block KB;
  ``p<C>k<KB>r0`` the same with ``rotate_k_blocks=False`` (``--pipeline-rot 0``: every core sums K in order);
- ``model`` (``--model``): the program this checkout runs (the table on, whatever ``QWEN38_DECODE_TP_PROGRAMS`` says).

Each variant's output is compared bitwise with ``current`` and against a host fp32 product of the packed weight, and
its device time is measured by trace replay (``--reps`` linears per trace, ``--replays`` replays: the time includes the
~1 us inter-program gap of a trace). Writes one JSON record per variant (``BENCH`` lines) and a summary file.

Run on hardware (one chip, no mesh descriptor):

    TT_VISIBLE_DEVICES=0 /data/tools/tt-hw -n U7 env -u TT_MESH_GRAPH_DESC_PATH \
        python -m models.demos.blackhole.qwen38_flash_next.tools.qwen38_decode_matmul_bench --tp 2 1 --out OUT.json
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import time
import dataclasses
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("QWEN38_TP", "2")  # the TP != 4 rules (identical at TP1 and TP2); shapes come from --tp

import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn import decode_matmul as dm

TILE = 32
BANKS = 8
HIDDEN = 2560
L1_BYTES = 1536 * 1024


@dataclass(frozen=True)
class Shape:
    name: str
    k: int
    n: int
    dtype: object
    cores: int
    out_dtype: object
    per_step: int  # calls per decode step (48 layers; LM head chunks)
    gdn: bool = False  # GDN's own K-block narrowing (gdn.decode_in0_block_w) serves this linear today

    @property
    def k_tiles(self) -> int:
        return self.k // TILE

    @property
    def n_tiles(self) -> int:
        return math.ceil(self.n / TILE)


def decode_shapes(tp: int) -> list[Shape]:
    """The per-device DRAM-sharded decode linears of a TP1 / TP2 decode step (48 layers: 36 GDN, 12 QSA)."""

    bf8, bf16, fp32 = ttnn.bfloat8_b, ttnn.bfloat16, ttnn.float32
    scale = 4 // tp  # TP4-relative width factor
    gdn_proj = {2: 8256, 1: 16512}[tp]
    shapes = [
        Shape("gdn_in", HIDDEN, gdn_proj, bf8, 8, bf16, 36, gdn=True),
        Shape("gdn_out", 1536 * scale, HIDDEN, bf8, 16, bf16, 36, gdn=True),
        Shape("qsa_qg", HIDDEN, 3072 * scale, bf8, 8, bf16, 12),
        Shape("qsa_kv", HIDDEN, 256 * (2 if tp == 1 else 1), bf8, 8, bf16, 24),
        Shape("qsa_index_q", HIDDEN, 128 * (4 // tp), bf8, 8, bf16, 12),
        Shape("qsa_index_k", HIDDEN, 128, bf8, 8, bf16, 12),
        Shape("qsa_out", 1536 * scale, HIDDEN, bf8, 16, bf16, 12),
        # not built at TP2 / TP1 today: TP4's merged [index_q | index_k | qg | k | v] projection at this width
        Shape("qsa_merged", HIDDEN, (128 + 3072 + 256) * scale + 128, bf8, 8, bf16, 0),
        # the four small ones merged, q-gate apart: [index_q | index_k | k | v]
        Shape("qsa_small_merged", HIDDEN, (128 + 256) * scale + 128, bf8, 8, bf16, 0),
        Shape("gr_down", 4 * HIDDEN // tp, 384, bf16, 5, fp32, 96),
        Shape("gr_up", 384, 4 * HIDDEN // tp, bf16, 2, bf16, 96),
        Shape("router", HIDDEN, 512, bf16, 5, bf16, 48),
        Shape("shared_gate_up", HIDDEN, 640 // tp, bf8, 5, bf16, 96),
        Shape("shared_down", 640 // tp, HIDDEN, bf8, 5, bf16, 48),
        Shape("shared_scalar", HIDDEN, 1, bf8, 5, bf16, 48),
        # U4's fused shared expert: one [gate | up | scalar | 0] linear (fused/shared_expert CAT_WIDTH)
        Shape("shared_cat", HIDDEN, 2 * 640 // tp + TILE, bf8, 5, bf16, 48),
        Shape("mixer_down", 4 * HIDDEN // tp, 320, bf8, 5, bf16, 1),
        Shape("mixer_up", 320, 4 * HIDDEN // tp, bf8, 2, bf16, 1),
        Shape("lm_head_8192", HIDDEN, 8192, bf8, 40, bf16, 5 * scale),
        Shape("lm_head_7040", HIDDEN, 7040, bf8, 40, bf16, 3 * scale),
    ]
    return shapes


def shapes_from_file(path: Path) -> list[Shape]:
    """``--shape-file``: a JSON list of ``{"name", "k", "n", "cores", "dtype", "out_dtype", "per_step"[, "gdn"]}`` (dtype
    names as ttnn's: bfloat8_b / bfloat16 / float32), e.g. another model's per-device decode linears."""

    return [
        Shape(
            row["name"],
            int(row["k"]),
            int(row["n"]),
            getattr(ttnn, row["dtype"]),
            int(row["cores"]),
            getattr(ttnn, row["out_dtype"]),
            int(row["per_step"]),
            bool(row.get("gdn", False)),
        )
        for row in json.loads(path.read_text())
    ]


def weight_bytes(shape: Shape) -> int:
    return shape.k_tiles * shape.n_tiles * dm.DENSE_TILE_BYTES[shape.dtype]


def aligned_tile_bytes(dtype) -> int:
    return math.ceil(dm.DENSE_TILE_BYTES[dtype] / 64) * 64


def bank_tiles(shape: Shape, readers: int) -> int:
    return math.ceil(shape.n_tiles / (BANKS * readers)) * readers


def weight_memory_config(shape: Shape, tiles: int):
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(BANKS - 1, 0))})
    spec = ttnn.ShardSpec(grid, (shape.k, tiles * TILE), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)


def activation_memory_config(shape: Shape):
    if shape.cores <= 8:
        grid = ttnn.CoreGrid(x=shape.cores, y=1)
    else:
        grid = ttnn.CoreGrid(x=8, y=shape.cores // 8)
    return ttnn.create_sharded_memory_config(
        (TILE, shape.k // shape.cores),
        grid,
        ttnn.ShardStrategy.WIDTH,
        ttnn.ShardOrientation.ROW_MAJOR,
        use_height_and_width_as_shard_shape=True,
    )


def one_reader_per_core_n(shape: Shape) -> int:
    return math.ceil(shape.n / (TILE * shape.cores))


@contextlib.contextmanager
def tp_programs(enabled: bool):
    """``decode_matmul``'s TP1 / TP2 program table on or off for the configs built inside."""

    saved = dm.TP_DECODE_PROGRAMS_ENABLED
    dm.TP_DECODE_PROGRAMS_ENABLED = enabled
    try:
        yield
    finally:
        dm.TP_DECODE_PROGRAMS_ENABLED = saved


def current_program(device, shape: Shape):
    """(bank tiles, program config) the model ran for this linear before the TP1 / TP2 program table."""

    with tp_programs(False):
        _, program = dm.dram_sharded_matmul_configs(device, shape.k, shape.n, num_cores=shape.cores)
        tiles = dm.bank_tiles(device, shape.k, shape.n)
    if shape.gdn:
        from models.demos.blackhole.qwen38_flash_next.ttnn import gdn

        width = gdn.decode_in0_block_w(shape.k, shape.n, num_cores=shape.cores, dtype=shape.dtype, workers=1)
        program = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
            in0_block_w=width, per_core_M=program.per_core_M, per_core_N=program.per_core_N, fused_activation=None
        )
    if getattr(program, "use_multicore_pipeline", False):
        tiles = dm.bank_tiles(device, shape.k, shape.n)
    return tiles, program


def single_variants(shape: Shape, budget: int, min_w: int = 1, max_w: int = 16) -> list[tuple[str, int, object, dict]]:
    """Single-reader programs: readers 1..3, every K block in ``[min_w, max_w]`` whose in1 buffer fits ``budget``;
    output layout unchanged."""

    out = []
    shard_tiles = shape.k_tiles // shape.cores
    widths = sorted(
        {w for w in range(1, shard_tiles + 1) if shard_tiles % w == 0}
        | {shard_tiles * m for m in range(2, shape.cores + 1) if shape.cores % m == 0}
    )
    for readers in (1, 2, 3):
        tiles = bank_tiles(shape, readers)
        sender = tiles // readers
        for w in widths:
            if w > max_w or w < min_w:
                continue
            in1_cb = sender * w * 3 * aligned_tile_bytes(shape.dtype)
            if in1_cb > budget:
                continue
            program = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
                in0_block_w=w,
                per_core_M=1,
                per_core_N=one_reader_per_core_n(shape),
                fused_activation=None,
                **({} if readers == 1 else {"num_workers_per_dram_bank": readers}),
            )
            out.append((f"r{readers}w{w}", tiles, program, {"readers": readers, "w": w, "in1_cb": in1_cb}))
    return out


def pipeline_variants(shape: Shape, budget: int, kbs=(4, 8, 16), rots=(1,)) -> list[tuple[str, int, object, dict]]:
    out = []
    tiles = bank_tiles(shape, 1)
    for cores in (2, 3):
        cn = min(cores, tiles)
        ck = cores // cn  # cores per bank beyond the shard width split K (the factory rounds cores down)
        ncmax = math.ceil(tiles / cn)
        passes = math.ceil(ncmax / 8)
        ncp = math.ceil(ncmax / passes)
        for kb in kbs:
            if kb > shape.k_tiles or shape.k_tiles % kb:
                continue
            w_cb = 2 * 3 * kb * ncp * aligned_tile_bytes(shape.dtype)
            x_cb = math.ceil(shape.k_tiles / kb) * kb * 2048
            if w_cb + x_cb > budget:
                continue
            for rot in rots:
                program = ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
                    in0_block_w=kb,
                    per_core_M=1,
                    per_core_N=one_reader_per_core_n(shape),
                    fused_activation=None,
                    num_workers_per_dram_bank=cores,
                    use_multicore_pipeline=True,
                    **({} if rot else {"rotate_k_blocks": False}),
                )
                extra = {"pipeline_cores": cores, "kb": kb, "rot": rot, "ck": ck, "l1": w_cb + x_cb}
                out.append((f"p{cores}k{kb}" + ("" if rot else "r0"), tiles, program, extra))
    return out


def bitwise_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    if a.dtype != b.dtype or a.shape != b.shape:
        return False
    bits = {torch.bfloat16: torch.int16, torch.float32: torch.int32}[a.dtype]
    return bool(torch.equal(a.view(bits), b.view(bits)))


def time_trace(device, run, reps: int, replays: int) -> float:
    output = run()
    ttnn.deallocate(output)
    ttnn.synchronize_device(device)
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    for _ in range(reps):
        ttnn.deallocate(run())
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
    started = time.perf_counter()
    for _ in range(replays):
        ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
    ttnn.synchronize_device(device)
    elapsed = time.perf_counter() - started
    ttnn.release_trace(device, trace_id)
    return elapsed / (reps * replays) * 1e6


def bench_shape(device, shape: Shape, args, log, tp: int) -> list[dict]:
    torch.manual_seed(hash(shape.name) % (1 << 31))
    host_weight = (torch.randn(1, 1, shape.k, shape.n) * 0.02).to(torch.bfloat16)
    activation = (torch.randn(1, 1, TILE, shape.k) * 0.5).to(torch.bfloat16)
    compute = ttnn.init_device_compute_kernel_config(
        device.arch(),
        math_fidelity=getattr(ttnn.MathFidelity, dm.dense_math_fidelity_name(shape.dtype)),
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=False,
    )
    act_dram = ttnn.from_torch(activation, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    act = ttnn.to_memory_config(act_dram, activation_memory_config(shape))
    ttnn.deallocate(act_dram)
    weights: dict[int, object] = {}
    reference = None

    def weight_for(tiles: int):
        nonlocal reference
        if tiles not in weights:
            weights[tiles] = ttnn.as_tensor(
                host_weight,
                dtype=shape.dtype,
                layout=ttnn.TILE_LAYOUT,
                device=device,
                memory_config=weight_memory_config(shape, tiles),
            )
            if reference is None:
                packed = ttnn.to_torch(weights[tiles]).float().reshape(shape.k, shape.n)
                reference = activation.float().reshape(TILE, shape.k) @ packed
                del packed
        return weights[tiles]

    current_tiles, current = current_program(device, shape)
    variants = [("current", current_tiles, current, {})]
    if not args.current_only:
        if shape.cores != 40:
            min_w = int(current.in0_block_w) if args.wider else 1
            variants += single_variants(shape, args.l1_budget, min_w=min_w, max_w=args.max_w)
        variants += pipeline_variants(shape, args.l1_budget, tuple(args.pipeline_kb), tuple(args.pipeline_rot))
    if args.model:
        with tp_programs(True):
            if dm.tp_decode_program(device, shape.k, shape.n, shape.cores) is not None:
                _, model_program = dm.dram_sharded_matmul_configs(device, shape.k, shape.n, num_cores=shape.cores)
                variants.append(("model", dm.bank_tiles(device, shape.k, shape.n), model_program, {}))

    if args.only:
        pattern = re.compile(args.only)
        variants = [v for v in variants if v[0] == "current" or pattern.fullmatch(v[0])]
    baseline = None
    records = []
    for name, tiles, program, extra in variants:
        record = {
            "tp": tp,
            "shape": shape.name,
            "k": shape.k,
            "n": shape.n,
            "dtype": dm.dense_dtype_tag(shape.dtype),
            "out_dtype": "fp32" if shape.out_dtype == ttnn.float32 else "bf16",
            "cores": shape.cores,
            "per_step": shape.per_step,
            "variant": name,
            "bank_tiles": tiles,
            "in0_block_w": int(program.in0_block_w),
            "readers": int(getattr(program, "num_workers_per_dram_bank", 1)),
            "pipeline": bool(getattr(program, "use_multicore_pipeline", False)),
            "per_core_N": int(program.per_core_N),
            **extra,
        }
        try:
            weight = weight_for(tiles)

            def run():
                return ttnn.linear(
                    act,
                    weight,
                    memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                    program_config=program,
                    compute_kernel_config=compute,
                    dtype=shape.out_dtype,
                )

            out_ws = run()
            out = ttnn.to_torch(ttnn.to_memory_config(out_ws, ttnn.DRAM_MEMORY_CONFIG)).reshape(TILE, -1)[:, : shape.n]
            record["out_shard"] = list(out_ws.memory_config().shard_spec.shape)
            record["out_cores"] = out_ws.memory_config().shard_spec.grid.num_cores()
            ttnn.deallocate(out_ws)
            if baseline is None:
                baseline = out
            record["bitwise_vs_current"] = bitwise_equal(out, baseline)
            diff = (out.float() - baseline.float()).abs()
            record["differing_vs_current"] = int((diff != 0).sum())
            record["max_abs_vs_current"] = float(diff.max())
            record["max_abs_vs_fp32"] = float((out.float() - reference).abs().max())
            record["mean_abs_vs_fp32"] = float((out.float() - reference).abs().mean())
            if not args.no_timing:
                record["us"] = round(time_trace(device, run, args.reps, args.replays), 2)
                record["gbps"] = round(weight_bytes(shape) / record["us"] / 1e3, 1)
        except Exception as error:  # noqa: BLE001 - a program the factory refuses is a result, not a failure
            record["error"] = str(error).splitlines()[0][:300]
        records.append(record)
        log(record)
    for weight in weights.values():
        ttnn.deallocate(weight)
    ttnn.deallocate(act)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tp", type=int, nargs="+", default=[2, 1], choices=[1, 2])
    parser.add_argument("--shapes", nargs="*", default=None, help="shape names (default: all)")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shape-file", type=Path, default=None, help="JSON shape list instead of the built-in ones")
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--reps", type=int, default=20)
    parser.add_argument("--replays", type=int, default=10)
    parser.add_argument("--l1-budget", type=int, default=900 * 1024, help="per-core L1 bytes a variant's buffers may use")
    parser.add_argument("--current-only", action="store_true")
    parser.add_argument("--wider", action="store_true", help="single-reader K blocks no narrower than current's")
    parser.add_argument("--max-w", type=int, default=16, help="widest single-reader K block (tiles)")
    parser.add_argument("--model", action="store_true", help="also run the TP1 / TP2 program table's choice")
    parser.add_argument("--no-timing", action="store_true")
    parser.add_argument(
        "--pipeline-kb", type=int, nargs="+", default=[4, 8, 16], help="pipeline K blocks (tiles) to try (must divide K)"
    )
    parser.add_argument(
        "--pipeline-rot",
        type=int,
        nargs="+",
        choices=[0, 1],
        default=[1],
        help="pipeline K-block rotation(s) to try: 1 the factory default, 0 rotate_k_blocks=False (variant suffix r0)",
    )
    parser.add_argument(
        "--out-dtype",
        choices=["model", "fp32"],
        default="model",
        help="fp32: every linear writes fp32 (the summation-order check: fp32 outputs show any re-association)",
    )
    parser.add_argument("--only", default=None, help="regex (full match) of the variant names to run besides current")
    parser.add_argument(
        "--weight-dtype",
        choices=["model", "bf16"],
        default="model",
        help="bf16: the BF8 linears with BF16 weights instead (what wider dense weights would cost)",
    )
    args = parser.parse_args()

    device = ttnn.open_device(device_id=args.device_id, trace_region_size=64 << 20)
    record = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "load": os.getloadavg(), "results": []}

    def log(row):
        print("BENCH", json.dumps(row), flush=True)

    try:
        if int(device.dram_grid_size().x) != BANKS:
            raise SystemExit(f"expects {BANKS} DRAM banks")
        for tp in args.tp:
            for shape in shapes_from_file(args.shape_file) if args.shape_file else decode_shapes(tp):
                if args.shapes and shape.name not in args.shapes:
                    continue
                if args.weight_dtype == "bf16" and shape.dtype == ttnn.bfloat8_b:
                    shape = dataclasses.replace(shape, dtype=ttnn.bfloat16)
                if args.out_dtype == "fp32":
                    shape = dataclasses.replace(shape, out_dtype=ttnn.float32)
                record["results"] += bench_shape(device, shape, args, log, tp)
                args.out.write_text(json.dumps(record, indent=1) + "\n")
    finally:
        ttnn.close_device(device)
        record["load_end"] = os.getloadavg()
        args.out.write_text(json.dumps(record, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
