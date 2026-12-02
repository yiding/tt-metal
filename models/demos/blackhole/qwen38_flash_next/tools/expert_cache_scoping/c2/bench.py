"""M5 C2 item 1 micro bench (hardware, TP2): the remap's cost per call in a trace (rows 1/5/10 drain-core L1, 128
DRAM) and the upload path's parts per pass (host stage, write cq0/cq1, slot copy on device) for n experts per card.
Prints one JSON per measurement."""
import json, os, sys, time

import numpy as np
import torch

import ttnn
from models.demos.blackhole.qwen38_flash_next.ttnn import expert_cache as ec
from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import FABRIC_CONFIG, MESH_SHAPE, TP_SIZE, replicate_tensor_2d_mesh_mapper
from models.demos.blackhole.qwen38_flash_next.ttnn.fused import expert_cache as kernels

CALLS = 200


def up(mesh, host, memcfg):
    return ttnn.from_torch(host, dtype=ttnn.uint16, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=memcfg,
                           mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh))


def bench_remap(mesh):
    rng = np.random.default_rng(0)
    table = np.stack([ec.table_row({int(e): i for i, e in enumerate(rng.choice(256, 100, replace=False))}, TP_SIZE)
                      for _ in range(48)])
    table_dev = up(mesh, torch.from_numpy(table.astype(np.int32)), ttnn.DRAM_MEMORY_CONFIG)
    drain = ttnn.CoreCoord(1, 1)  # the cost does not depend on which core
    for rows, where in ((1, "l1"), (5, "l1"), (10, "l1"), (32, "l1"), (128, "dram")):
        if where == "l1":
            core = ttnn.CoreRangeSet({ttnn.CoreRange(drain, drain)})
            cfg = ttnn.MemoryConfig(ttnn.TensorMemoryLayout.HEIGHT_SHARDED, ttnn.BufferType.L1,
                                    ttnn.ShardSpec(core, [rows, 10], ttnn.ShardOrientation.ROW_MAJOR))
        else:
            cfg = ttnn.DRAM_MEMORY_CONFIG
        idx = torch.from_numpy(np.stack([rng.choice(512, 10, replace=False) for _ in range(rows)]).astype(np.int32))
        indices = up(mesh, idx.reshape(1, rows, 10), cfg)
        out = kernels.remap(indices, table_dev, 3)
        res = {}
        for label, n in (("remap", CALLS), ("empty", 0)):
            tid = ttnn.begin_trace_capture(mesh, cq_id=0)
            for i in range(n):
                kernels.remap(indices, table_dev, i % 48, out=out)
            if n == 0:
                kernels.remap(indices, table_dev, 0, out=out)
            ttnn.end_trace_capture(mesh, tid, cq_id=0)
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
            ts = []
            for _ in range(20):
                t0 = time.perf_counter(); ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True); ts.append(time.perf_counter() - t0)
            ttnn.release_trace(mesh, tid)
            res[label] = float(np.median(ts))
        per = (res["remap"] - res["empty"]) / (CALLS - 1) * 1e6
        print(json.dumps({"what": "remap", "rows": rows, "where": where, "us_per_call": round(per, 3),
                          "trace_ms": round(res["remap"] * 1e3, 3)}), flush=True)
        ttnn.deallocate(indices); ttnn.deallocate(out)
    ttnn.deallocate(table_dev)


def bench_upload(mesh):
    from models.demos.blackhole.qwen38_flash_next.tests.test_moe_ep_device import CACHE_ROOT
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import (
        _stamp_expert_sharded, expert_slot_shapes, expert_weight_memory_configs, live_ring_size, routed_expert_cache)

    ring = live_ring_size(mesh)
    cache = routed_expert_cache(CACHE_ROOT / "caches", TP_SIZE, ring)
    stager_threads = int(os.environ.get("Q38_STAGE_THREADS", "4"))
    stager = ec.ExpertStager(mesh, cache, staged=8, threads=stager_threads)
    width = 128
    shapes = expert_slot_shapes(ring_size=ring, experts=width)
    configs = expert_weight_memory_configs(mesh, width)
    LAYERS = 4  # target slot tensors for 4 layers (uploads spread over them)
    slots = {}
    for layer in range(LAYERS):
        pair = []
        for name in ("w0_w1", "w2"):
            t = ttnn.allocate_tensor_on_device(ttnn.Shape(list(shapes[name])), ttnn.bfloat4_b, ttnn.TILE_LAYOUT, mesh, getattr(configs, name))
            _stamp_expert_sharded(t, mesh); pair.append(t)
        slots[layer] = tuple(pair)
    rng = np.random.default_rng(1)
    per = ec.experts_per_card(TP_SIZE)
    for cq in (0, 1):
        for n in (1, 2, 4, 6, 8):
            rec = {k: [] for k in ("stage", "write", "copy_enq", "sync_after_write", "sync_after_copy")}
            for rep in range(14):
                items, used = [], set()
                for d in range(TP_SIZE):
                    for e in rng.choice(per, n, replace=False):
                        layer = int(rng.integers(0, LAYERS))
                        s = int(rng.integers(0, width))
                        while (d, layer, s) in used:
                            s = int(rng.integers(0, width))
                        used.add((d, layer, s))
                        items.append((layer + int(rng.integers(0, 12)) * LAYERS, int(e) + d * per, s))
                ttnn.synchronize_device(mesh)
                t0 = time.perf_counter()
                pairs = stager.stage(items)
                pairs = [[(j, l % LAYERS, s) for j, l, s in p] for p in pairs]
                t1 = time.perf_counter()
                stager.write(max(len(p) for p in pairs), cq_id=cq)
                t2 = time.perf_counter()
                ttnn.synchronize_device(mesh)
                t3 = time.perf_counter()
                stager.copy(slots, pairs)
                t4 = time.perf_counter()
                ttnn.synchronize_device(mesh)
                t5 = time.perf_counter()
                if rep >= 4:
                    rec["stage"].append(t1 - t0); rec["write"].append(t2 - t1); rec["sync_after_write"].append(t3 - t1)
                    rec["copy_enq"].append(t4 - t3); rec["sync_after_copy"].append(t5 - t3)
            print(json.dumps({"what": "upload", "cq": cq, "n_per_card": n, "threads": stager_threads,
                              **{k: round(float(np.median(v)) * 1e3, 4) for k, v in rec.items()}}), flush=True)
    stager.close()
    for pair in slots.values():
        for t in pair:
            ttnn.deallocate(t)


def main():
    ttnn.set_fabric_config(FABRIC_CONFIG["config"], FABRIC_CONFIG["reliability_mode"], None, FABRIC_CONFIG["fabric_tensix_config"])
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*MESH_SHAPE), l1_small_size=24576, num_command_queues=2, trace_region_size=4_000_000)
    try:
        if "remap" in sys.argv[1:]:
            bench_remap(mesh)
        if "upload" in sys.argv[1:]:
            bench_upload(mesh)
    finally:
        ttnn.close_mesh_device(mesh)


if __name__ == "__main__":
    main()
