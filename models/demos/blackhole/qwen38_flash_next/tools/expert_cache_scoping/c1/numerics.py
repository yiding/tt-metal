"""M5 C1 light numerics: one offloaded MoE layer, eager (one process, both cards), three forms on the same inputs:
resident (the pair cache's full weight slots), cpu (host-routed, the CPU kernel computes all 10 experts), cached
(K-slot per card of the layer's hot experts on device + CPU kernel on the misses), each against the BF4 fp32 oracle
(tests/test_moe_ep_device.py's oracle_case). Inputs: random rows (seeded; hit rate reported) and, optionally, captured
serve rows (none yet).

Usage (oracles first, no lock):  python numerics.py oracles
       (hardware):               tt-hw ... python numerics.py run  -> numerics.json"""
import json, os, sys, time
from dataclasses import replace

import torch

os.environ.setdefault("QWEN38_FUSED_DEVICE_TEST", "1")
os.environ.setdefault("QWEN38_TP", "2")
LAYERS = [int(x) for x in os.environ.get("C1_LAYERS", "29,40").split(",")]
ROWS = [int(x) for x in os.environ.get("C1_ROWS", "1,5,10").split(",")]
WIDTH = int(os.environ.get("C1_WIDTH", "128"))
SETS = os.environ.get("C1_SETS", "/data/q38fn-ws/validation/m5-c1/hotsets.json")
OUT = os.environ.get("C1_OUT", "/data/q38fn-ws/validation/m5-c1/numerics.json")

from models.demos.blackhole.qwen38_flash_next.tests import test_moe_ep_device as T  # noqa: E402


def seed(layer, rows):
    return 7000 + 100 * layer + rows


def oracles():
    for layer in LAYERS:
        for rows in ROWS:
            t = time.time()
            T.oracle_case(layer, rows, seed(layer, rows))
            print(f"oracle L{layer} R{rows} {time.time() - t:.1f}s", flush=True)


def stats(got, ref):
    got, ref = got.float(), ref.float()
    d = got - ref
    return {"rel": float(d.norm() / ref.norm()), "pcc": T.pcc(got, ref), "maxabs": float(d.abs().max())}


def run():
    import ttnn
    from models.demos.blackhole.qwen38_flash_next.cpu import Qwen38CpuMoE
    from models.demos.blackhole.qwen38_flash_next.ttnn.bf4 import load_layer_groups, moe_layer_number
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import FABRIC_CONFIG, MESH_SHAPE, TP_SIZE
    from models.demos.blackhole.qwen38_flash_next.ttnn.hybrid import build_expert_cache_slot, expert_cache_hot_sets
    from models.demos.blackhole.qwen38_flash_next.ttnn.moe import Qwen38HostRoutedExperts

    ttnn.set_fabric_config(
        FABRIC_CONFIG["config"], FABRIC_CONFIG["reliability_mode"], None, FABRIC_CONFIG["fabric_tensix_config"]
    )
    mesh = ttnn.open_mesh_device(ttnn.MeshShape(*MESH_SHAPE), l1_small_size=24576, num_command_queues=2, trace_region_size=0)
    results = []
    try:
        import tempfile

        env = T._Env(mesh, __import__("pathlib").Path(tempfile.mkdtemp()))
        flat = {layer: moe_layer_number("backbone", layer) for layer in LAYERS}
        cpu = Qwen38CpuMoE(env.cache.root, layers=tuple(flat.values()))
        cpu_masked = Qwen38CpuMoE(env.cache.root, layers=tuple(flat.values()))
        for layer in LAYERS:
            cached = expert_cache_hot_sets(SETS, flat[layer], WIDTH, TP_SIZE)
            slot = build_expert_cache_slot(mesh, env.contract, env.cache, flat[layer], cached, WIDTH)
            cpu_masked.set_layer_mask(flat[layer], cached)
            groups = load_layer_groups(env.cache, mesh, env.contract, "backbone", layer)
            hot = set(cached)
            for rows in ROWS:
                case = T.oracle_case(layer, rows, seed(layer, rows))
                outs = {}
                for form in ("resident", "cpu", "cached"):
                    moe = env.moe(layer, rows)
                    dev = env.upload(case["hidden"])
                    if form == "resident":
                        result = moe.forward(dev, *groups, return_routing=True)
                    else:
                        engine = cpu if form == "cpu" else cpu_masked
                        experts = Qwen38HostRoutedExperts(
                            flat[layer], lambda l, h, i, s, out=None, e=engine: e.routed(l, h, i, s, out=out)
                        )
                        if form == "cached":
                            experts = replace(experts, cache=slot)
                        result = moe.forward(dev, experts, return_routing=True)
                    ttnn.synchronize_device(mesh)
                    outs[form] = env.download(result.hidden_sharded)
                    idx = ttnn.to_torch(ttnn.get_device_tensors(result.routing.indices)[0]).to(torch.int64).reshape(rows, -1)
                    for t in (result.hidden_sharded, result.routing.scores, result.routing.indices, dev):
                        ttnn.deallocate(t)
                    moe.release_owned_buffers()
                hits = sum(int(e) in hot for e in idx.flatten().tolist())
                rec = {"layer": layer, "rows": rows, "hit_frac": hits / idx.numel(),
                       **{f"{f}_vs_oracle": stats(outs[f], case["expected"]) for f in outs},
                       "cached_vs_cpu": stats(outs["cached"], outs["cpu"]),
                       "cached_vs_resident": stats(outs["cached"], outs["resident"]),
                       "cpu_vs_resident": stats(outs["cpu"], outs["resident"])}
                results.append(rec)
                print(json.dumps(rec), flush=True)
            for t in groups[0] + groups[1]:
                ttnn.deallocate(t)
            for t in (slot.w0_w1, slot.w2, slot.mapping, slot.owner):
                ttnn.deallocate(t)
    finally:
        json.dump(results, open(OUT, "w"), indent=1)
        ttnn.close_mesh_device(mesh)
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    {"oracles": oracles, "run": run}[sys.argv[1]]()
