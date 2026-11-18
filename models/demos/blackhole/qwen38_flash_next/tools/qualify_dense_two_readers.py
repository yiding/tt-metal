#!/usr/bin/env python
# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Qualify the two-reader DRAM-sharded decode matmul for bf8 / bf4 weights on one Blackhole chip.

For every (K, N) of ``decode_matmul.TWO_WORKER_PROJECTIONS`` and dense dtype, the same packed weight is uploaded in the
one-reader and the two-reader bank layouts and multiplied by the same 32-row activation; the two outputs must be
bitwise equal, and a host fp32 reference on the packed weight bounds the absolute error. Writes a JSON record.

``--tp-programs`` (run with ``QWEN38_TP=1`` or ``2``) qualifies the TP1 / TP2 program table the process runs
(``decode_matmul.active_tp_decode_programs``: ``TP_DECODE_PROGRAMS``, and with ``QWEN38_DECODE_TP_PROGRAMS=pipeline``
the pipeline programs over it) the same way: each (K, N, storage cores) runs its table program (the layout
``bank_tiles`` gives it) and the one-reader program of the TP1 / TP2 rules (the one-reader layout, ``in0_block_w`` 1),
for bf16 / bf8 / bf4 weights and BF16 and fp32 outputs (fp32 shows any change of the K-sum order); every single-reader
table program must be bitwise equal to it; a pipeline program records how far it is.

    python tools/qualify_dense_two_readers.py --out qualification.json [--device-id 0] [--tp-programs]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn import decode_matmul as dm


def _one_reader_program(k: int, n: int, cores: int):
    """The TP1 / TP2 one-reader reference: the one-reader output layout, K block 1 (the order of the K sum is the
    same at every K block; 1 needs the least L1)."""

    return ttnn.MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig(
        in0_block_w=1, per_core_M=1, per_core_N=math.ceil(n / (ttnn.TILE_SIZE * cores)), fused_activation=None
    )


def _one_reader_weight_config(device, k: int, n: int):
    banks = int(device.dram_grid_size().x)
    width = math.ceil(n / (ttnn.TILE_SIZE * banks)) * ttnn.TILE_SIZE
    grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(banks - 1, 0))})
    spec = ttnn.ShardSpec(grid, (k, width), ttnn.ShardOrientation.ROW_MAJOR)
    return ttnn.MemoryConfig(ttnn.TensorMemoryLayout.WIDTH_SHARDED, ttnn.BufferType.DRAM, spec)


def qualify_tp_programs(device, args, record) -> None:
    if dm.TP_SIZE == 4:
        raise SystemExit("--tp-programs qualifies the TP1 / TP2 table: set QWEN38_TP=1 or 2")
    for (k, n, cores), table_program in sorted(dm.active_tp_decode_programs().items()):
        host_weight = (torch.randn(1, 1, k, n) * 0.02).to(torch.bfloat16)
        activation = (torch.randn(1, 1, args.rows, k) * 0.5).to(torch.bfloat16)
        act_config, program_config = dm.dram_sharded_matmul_configs(device, k, n, num_cores=cores)
        if dm.tp_decode_program(device, k, n, cores) != table_program:
            raise SystemExit(f"K={k} N={n} cores={cores}: the table program does not serve on this device")
        for dtype, out_dtype in (
            (dtype, out_dtype)
            for dtype in (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b)
            for out_dtype in (ttnn.bfloat16, ttnn.float32)
        ):
            compute = ttnn.init_device_compute_kernel_config(
                device.arch(),
                math_fidelity=getattr(ttnn.MathFidelity, dm.dense_math_fidelity_name(dtype)),
                math_approx_mode=False,
                fp32_dest_acc_en=True,
                packer_l1_acc=False,
            )
            outputs = {}
            packed_reference = None
            for label, memory_config, program in (
                ("one_reader", _one_reader_weight_config(device, k, n), _one_reader_program(k, n, cores)),
                ("table", dm.dram_sharded_weight_memory_config(device, k, n), program_config),
            ):
                weight = ttnn.as_tensor(
                    host_weight, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=memory_config
                )
                if packed_reference is None:
                    packed_reference = ttnn.to_torch(weight).float().reshape(k, n)
                act = ttnn.from_torch(activation, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
                act_ws = ttnn.to_memory_config(act, act_config)
                out_ws = ttnn.linear(
                    act_ws,
                    weight,
                    memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                    program_config=program,
                    compute_kernel_config=compute,
                    dtype=out_dtype,
                )
                outputs[label] = ttnn.to_torch(ttnn.to_memory_config(out_ws, ttnn.DRAM_MEMORY_CONFIG)).reshape(
                    args.rows, -1
                )[:, :n]
                for tensor in (out_ws, act_ws, act, weight):
                    ttnn.deallocate(tensor)
            reference = activation.float().reshape(args.rows, k) @ packed_reference
            bits = torch.int32 if out_dtype == ttnn.float32 else torch.int16
            bitwise = bool(torch.equal(outputs["one_reader"].view(bits), outputs["table"].view(bits)))
            row = {
                "k": k,
                "n": n,
                "cores": cores,
                "readers": table_program.readers,
                "in0_block_w": table_program.in0_block_w,
                "pipeline": table_program.pipeline,
                "dtype": dm.dense_dtype_tag(dtype),
                "out_dtype": "fp32" if out_dtype == ttnn.float32 else "bf16",
                "bitwise_equal_table_vs_one_reader": bitwise,
                "differing": int((outputs["one_reader"] != outputs["table"]).sum()),
                "max_abs_err_vs_host_fp32_of_packed_weight": {
                    label: float((out.float() - reference).abs().max()) for label, out in outputs.items()
                },
                "reference_abs_max": float(reference.abs().max()),
            }
            record["shapes"].append(row)
            print("QUALIFY", json.dumps(row), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device-id", type=int, default=0)
    parser.add_argument("--rows", type=int, default=32)
    parser.add_argument("--tp-programs", action="store_true", help="qualify the TP1 / TP2 program table this process runs")
    args = parser.parse_args()
    torch.manual_seed(20260924)
    device = ttnn.open_device(device_id=args.device_id)
    if args.tp_programs:
        record = {
            "device_id": args.device_id,
            "rows": args.rows,
            "tp": dm.TP_SIZE,
            "mode": dm.TP_DECODE_PROGRAMS_MODE,
            "shapes": [],
        }
        record["utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        try:
            qualify_tp_programs(device, args, record)
        finally:
            ttnn.close_device(device)
        failed = [
            row for row in record["shapes"] if not row["pipeline"] and not row["bitwise_equal_table_vs_one_reader"]
        ]
        record["unqualified"] = [(row["k"], row["n"], row["cores"], row["dtype"], row["out_dtype"]) for row in failed]
        args.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        print("UNQUALIFIED", record["unqualified"], flush=True)
        return 0 if not failed else 1
    record = {
        "device_id": args.device_id,
        "rows": args.rows,
        "banks": None,
        "shapes": [],
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        record["banks"] = int(device.dram_grid_size().x)
        for (k, n), cores in dm.TWO_WORKER_PROJECTIONS.items():
            host_weight = (torch.randn(1, 1, k, n) * 0.02).to(torch.bfloat16)
            activation = (torch.randn(1, 1, args.rows, k) * 0.5).to(torch.bfloat16)
            for dtype in (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b):
                tag = dm.dense_dtype_tag(dtype)
                compute = ttnn.init_device_compute_kernel_config(
                    device.arch(),
                    math_fidelity=getattr(ttnn.MathFidelity, dm.dense_math_fidelity_name(dtype)),
                    math_approx_mode=False,
                    fp32_dest_acc_en=True,
                    packer_l1_acc=False,
                )
                outputs = {}
                packed_reference = None
                timings = {}
                for workers in (1, 2):
                    weight = ttnn.as_tensor(
                        host_weight,
                        dtype=dtype,
                        layout=ttnn.TILE_LAYOUT,
                        device=device,
                        memory_config=dm.dram_sharded_weight_memory_config(
                            device, k, n, num_workers_per_dram_bank=workers
                        ),
                    )
                    if packed_reference is None:
                        packed_reference = ttnn.to_torch(weight).float().reshape(k, n)
                    act_config, program_config = dm.dram_sharded_matmul_configs(
                        device, k, n, num_cores=cores, num_workers_per_dram_bank=workers
                    )
                    act = ttnn.from_torch(activation, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
                    act_ws = ttnn.to_memory_config(act, act_config)
                    out_ws = ttnn.linear(
                        act_ws,
                        weight,
                        memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                        program_config=program_config,
                        compute_kernel_config=compute,
                    )
                    ttnn.synchronize_device(device)
                    started = time.perf_counter()
                    for _ in range(5):
                        rep = ttnn.linear(
                            act_ws,
                            weight,
                            memory_config=ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG,
                            program_config=program_config,
                            compute_kernel_config=compute,
                        )
                        ttnn.deallocate(rep)
                    ttnn.synchronize_device(device)
                    timings[workers] = round((time.perf_counter() - started) / 5 * 1e6, 1)
                    out = ttnn.to_torch(ttnn.to_memory_config(out_ws, ttnn.DRAM_MEMORY_CONFIG)).reshape(args.rows, n)
                    outputs[workers] = out
                    for tensor in (out_ws, act_ws, act, weight):
                        ttnn.deallocate(tensor)
                reference = activation.float().reshape(args.rows, k) @ packed_reference
                err = {w: float((outputs[w].float() - reference).abs().max()) for w in (1, 2)}
                bitwise = bool(torch.equal(outputs[1].view(torch.int16), outputs[2].view(torch.int16)))
                row = {
                    "k": k,
                    "n": n,
                    "cores": cores,
                    "dtype": tag,
                    "fidelity": dm.dense_math_fidelity_name(dtype),
                    "bitwise_equal_1_vs_2_readers": bitwise,
                    "max_abs_err_vs_host_fp32_of_packed_weight": err,
                    "reference_abs_max": float(reference.abs().max()),
                    "eager_us_per_call_incl_dispatch": timings,
                }
                record["shapes"].append(row)
                print("QUALIFY", json.dumps(row), flush=True)
    finally:
        ttnn.close_device(device)
    by_dtype = {}
    for row in record["shapes"]:
        by_dtype.setdefault(row["dtype"], []).append(row["bitwise_equal_1_vs_2_readers"])
    record["qualified_dtypes"] = sorted(tag for tag, flags in by_dtype.items() if all(flags))
    record["unqualified_dtypes"] = sorted(tag for tag, flags in by_dtype.items() if not all(flags))
    args.out.write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
    print("QUALIFIED", record["qualified_dtypes"], "UNQUALIFIED", record["unqualified_dtypes"], flush=True)
    return 0 if not record["unqualified_dtypes"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
