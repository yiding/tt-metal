"""M5 C2 MoE-level equivalence on hardware (TP2, eager, one process): the dynamic cache (virtual ids, the remap, slots
in rank order) against the C1 static slot of the same cached set (id order, original ids) -- expected bitwise -- and
both against the CPU-only form and the BF4 oracle; then admissions (LRU victims replaced by experts the rows route)
applied through the real upload path, and the next forward against a C1 slot built with the new set (bitwise), and
the routing the host reads (the original ids).

Usage (hardware): tt-hw ... python equiv.py  -> $C2_OUT (default validation/m5-c2/equiv.json)"""
import json, os, sys, time
from dataclasses import replace

import numpy as np
import torch

os.environ.setdefault("QWEN38_FUSED_DEVICE_TEST", "1")
os.environ.setdefault("QWEN38_TP", "2")
LAYERS = [int(x) for x in os.environ.get("C2_LAYERS", "29,40").split(",")]
ROWS = [int(x) for x in os.environ.get("C2_ROWS", "1,5,10").split(",")]
WIDTH = int(os.environ.get("C2_WIDTH", "128"))
SETS = os.environ.get("C2_SETS", "/data/q38fn-ws/validation/m5-c1/hotsets.json")
OUT = os.environ.get("C2_OUT", "/data/q38fn-ws/validation/m5-c2/equiv.json")

from models.demos.blackhole.qwen38_flash_next.tests import test_moe_ep_device as T  # noqa: E402


def seed(layer, rows):
    return 7000 + 100 * layer + rows


def stats(got, ref):
    got, ref = got.float(), ref.float()
    d = got - ref
    return {"rel": float(d.norm() / ref.norm()), "pcc": T.pcc(got, ref), "maxabs": float(d.abs().max()),
            "bitwise": bool(torch.equal(got, ref))}


def run():
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.cpu import Qwen38CpuMoE
    from models.demos.blackhole.qwen38_flash_next.ttnn import expert_cache as ec
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import moe_layer_number
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import FABRIC_CONFIG, MESH_SHAPE, TP_SIZE
    from models.demos.blackhole.qwen38_flash_next.ttnn.hybrid import build_expert_cache_slot
    from models.demos.blackhole.qwen38_flash_next.ttnn.moe import Qwen38HostRoutedExperts

    ttnn.set_fabric_config(
        FABRIC_CONFIG["config"], FABRIC_CONFIG["reliability_mode"], None, FABRIC_CONFIG["fabric_tensix_config"]
    )
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*MESH_SHAPE), l1_small_size=24576, num_command_queues=2, trace_region_size=0)
    results = []
    ok = True
    try:
        import tempfile

        env = T._Env(mesh, __import__("pathlib").Path(tempfile.mkdtemp()))
        flat = {layer: moe_layer_number("backbone", layer) for layer in LAYERS}
        cpu_all = Qwen38CpuMoE(env.cache.root, layers=tuple(flat.values()))
        cpu_c1 = Qwen38CpuMoE(env.cache.root, layers=tuple(flat.values()))
        cpu_c2 = Qwen38CpuMoE(env.cache.root, layers=tuple(flat.values()))
        config = ec.ExpertCacheConfig(slots=WIDTH, mode="lru", budget_mb=16.0, window=0, warm=SETS, assert_mode=True)
        cache = ec.Qwen38ExpertCache(mesh, env.contract, env.cache, cpu_c2, list(flat.values()), config)

        def forward(layer, rows, case, form, c1_slot=None):
            moe = env.moe(layer, rows)
            dev = env.upload(case["hidden"])
            if form == "c1":
                engine = cpu_c1
            elif form == "c2":
                engine = cpu_c2
            else:
                engine = cpu_all
            experts = Qwen38HostRoutedExperts(flat[layer], lambda l, h, i, s, out=None, e=engine: e.routed(l, h, i, s, out=out))
            if form == "c1":
                experts = replace(experts, cache=c1_slot)
            elif form == "c2":
                experts = replace(experts, cache=cache.slot(flat[layer]))
            result = moe.forward(dev, experts, return_routing=True)
            ttnn.synchronize_device(mesh)
            out = env.download(result.hidden_sharded)
            idx = ttnn.to_torch(ttnn.get_device_tensors(result.routing.indices)[0]).to(torch.int64).reshape(rows, -1) & 0xFFFF
            for t in (result.hidden_sharded, result.routing.scores, result.routing.indices, dev):
                ttnn.deallocate(t)
            moe.release_owned_buffers()
            return out, idx

        for layer in LAYERS:
            L = flat[layer]
            for rows in ROWS:
                case = T.oracle_case(layer, rows, seed(layer, rows))
                # phase 1: the warm contents
                cached = cache.policy.cached(L)
                c1 = build_expert_cache_slot(mesh, env.contract, env.cache, L, sorted(cached), WIDTH)
                cpu_c1.set_layer_mask(L, cached)
                out_cpu, idx_cpu = forward(layer, rows, case, "cpu")
                out_c1, idx_c1 = forward(layer, rows, case, "c1", c1)
                out_c2, idx_c2 = forward(layer, rows, case, "c2")
                for t in (c1.w0_w1, c1.w2, c1.mapping, c1.owner):
                    ttnn.deallocate(t)
                # the device's remap of this forward (assert-mode debug copy) vs the host table
                cache._pass_rows = {L: idx_c2.numpy()}
                cache._check_device_view()
                hits = sum(int(e) in set(cached) for e in idx_c2.flatten().tolist())
                rec = {"layer": layer, "rows": rows, "phase": "warm", "hit_frac": hits / idx_c2.numel(),
                       "host_ids_original": bool(torch.equal(idx_c2, idx_cpu) and torch.equal(idx_c1, idx_cpu)),
                       "c2_vs_c1": stats(out_c2, out_c1), "c2_vs_cpu": stats(out_c2, out_cpu),
                       "c2_vs_oracle": stats(out_c2, case["expected"]), "cpu_vs_oracle": stats(out_cpu, case["expected"])}
                ok &= rec["c2_vs_c1"]["bitwise"] and rec["host_ids_original"]
                results.append(rec)
                print(json.dumps(rec), flush=True)
                # phase 2: admit up to 6 routed misses per card (LRU victims), through the real upload path
                state = cache.policy.layers[L]
                misses = [int(e) for e in np.unique(idx_c2.numpy()) if int(e) not in state.slot_of]
                admissions = []
                for d in range(TP_SIZE):
                    for e in [m for m in misses if ec.home_card(m, TP_SIZE) == d][:6]:
                        admissions.append(state.admit(e, cache.policy.k))
                cache.policy.k += 1
                t0 = time.perf_counter()
                cache._apply(admissions)
                ttnn.synchronize_device(mesh)
                upload_ms = (time.perf_counter() - t0) * 1e3
                cached = cache.policy.cached(L)
                c1 = build_expert_cache_slot(mesh, env.contract, env.cache, L, sorted(cached), WIDTH)
                cpu_c1.set_layer_mask(L, cached)
                out_c1, idx_c1 = forward(layer, rows, case, "c1", c1)
                out_c2, idx_c2 = forward(layer, rows, case, "c2")
                for t in (c1.w0_w1, c1.w2, c1.mapping, c1.owner):
                    ttnn.deallocate(t)
                cache._pass_rows = {L: idx_c2.numpy()}
                cache._check_device_view()
                hits = sum(int(e) in set(cached) for e in idx_c2.flatten().tolist())
                rec = {"layer": layer, "rows": rows, "phase": "admitted", "admitted": len(admissions),
                       "evicted": sum(a.victim is not None for a in admissions), "upload_ms": upload_ms,
                       "hit_frac": hits / idx_c2.numel(), "host_ids_original": bool(torch.equal(idx_c2, idx_cpu)),
                       "c2_vs_c1": stats(out_c2, out_c1), "c2_vs_cpu": stats(out_c2, out_cpu),
                       "c2_vs_oracle": stats(out_c2, case["expected"])}
                ok &= rec["c2_vs_c1"]["bitwise"] and rec["host_ids_original"]
                results.append(rec)
                print(json.dumps(rec), flush=True)
        print(json.dumps({"summary": cache.summary(), "all_bitwise_and_ids_ok": bool(ok)}), flush=True)
        cache.close()
    finally:
        json.dump(results, open(OUT, "w"), indent=1)
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    run()
