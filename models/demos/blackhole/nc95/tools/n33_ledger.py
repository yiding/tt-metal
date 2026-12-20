# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N33: per-card DRAM ledger of a served config (one lane at max_ctx, or two lanes at 131072), by item.

Stages (allocator view per card at each): empty, weights (model load), state (per lane), decoders (SpecDecoder +
Decoder, or the LaneDriver's), prefill + a few decode steps. At each stage the live device tensors reachable from the
model, states and decoders are enumerated (bytes per card from each tensor's per-device buffer) and grouped. The
allocated bytes not covered by them are "other": mostly kernel binaries of cached programs (one DRAM buffer per program
and device, tt_metal program.cpp allocate_kernel_bin_buf_on_device). The program cache entry count is read at each
stage, and the first prefill segment + one decode step are graph-captured to size the program binaries
(persistent high-address allocations).

    /data/tools/tt-hw -n nc95-n33-ledger .../paged/hwguard.sh 2400 python models/demos/blackhole/nc95/tools/n33_ledger.py \
        --ctx 262144 --prompts .../nc95-dp11/prompts.json --id ctx262k --prompt-len 261632 --out l262.json
"""

import argparse
import json
import re
import time
from collections import defaultdict

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R


def tensor_bytes(t):
    """bytes per card of a device tensor (its first device's buffer), or 0 (host / not a tensor)"""
    import ttnn

    try:
        if t.storage_type() != ttnn.StorageType.DEVICE or not t.is_allocated():
            return 0
        d = ttnn.get_device_tensors(t)[0]
        mc = d.memory_config()
        if mc.buffer_type != ttnn.BufferType.DRAM:
            return 0
        pages, page = int(d.buffer_num_pages()), int(d.buffer_aligned_page_size())
        return -(-pages // 8) * page * 8  # interleaved round robin over the 8 banks (allocator per-bank size x banks)
    except Exception:  # noqa: BLE001
        return 0


def walk(obj, path, out, seen, depth=0):
    """(path, tensor) for every ttnn.Tensor reachable through dicts / lists / tuples / nc95 objects"""
    import ttnn

    if id(obj) in seen or depth > 8:
        return
    seen.add(id(obj))
    if isinstance(obj, ttnn.Tensor):
        out.append((path, obj))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            walk(v, f"{path}.{k}", out, seen, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            walk(v, f"{path}[{i}]", out, seen, depth + 1)
    elif type(obj).__module__.startswith("models.demos.blackhole.nc95") and hasattr(obj, "__dict__"):
        for k, v in vars(obj).items():
            if k in ("m", "model", "mesh"):
                continue
            walk(v, f"{path}.{k}", out, seen, depth + 1)


def group(path):
    """ledger item of a tensor path"""
    m = re.match(r"W\.(L\d+|mtp)\.(\w+)\.(\w+)", path)
    if m:
        kind, w = m.group(2), m.group(3)
        if m.group(1) == "mtp":
            return f"weights mtp {kind}"
        if kind == "moe":
            return "weights moe routed experts" if w in ("w1", "w2") else f"weights moe {'shared' if w.startswith('sw') else 'router/latent'}"
        return f"weights {kind}"
    if path.startswith("W.head"):
        return "weights head"
    if path.startswith("W."):
        return "weights other"
    if ".emb_dev" in path:
        return "device embedding"
    if path.startswith("state"):
        if ".mtp." in path or path.endswith(".mtp"):
            return "state mtp kv"
        m = re.search(r"\.(k|v|ik)$", path)
        if m:
            return f"state dsa {m.group(1)}"
        if re.search(r"\.(snap|hist)$", path):
            return "state gdp verify snapshots"
        return "state gdp S/conv"
    if path.startswith("dec"):
        return "decoder buffers"
    if path.startswith("m."):
        return "model other (" + path.split(".")[1] + ")"
    return "other tensors"


def ledger(roots):
    seen, ts = set(), []
    for name, obj in roots:
        walk(obj, name, ts, seen)
    by, done = defaultdict(int), set()
    for path, t in ts:
        b = tensor_bytes(t)
        try:
            key = (int(ttnn_addr(t)), b)
        except Exception:  # noqa: BLE001
            key = (id(t), b)
        if b == 0 or key in done:
            continue
        done.add(key)
        by[group(path)] += b
    return {k: round(v / 1e6, 1) for k, v in sorted(by.items(), key=lambda kv: -kv[1])}


def ttnn_addr(t):
    import ttnn

    return ttnn.get_device_tensors(t)[0].buffer_address()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ctx", type=int, default=262144)
    ap.add_argument("--lanes", type=int, default=1)
    ap.add_argument("--prompts", default="/data/q38fn-ws/validation/nc95-dp11/prompts.json")
    ap.add_argument("--id", default="ctx262k")
    ap.add_argument("--prompt-len", type=int, default=261632)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--trace-mb", type=int, default=R.TRACE_MB)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import ttnn
    from ttnn._ttnn import graph as G

    from models.demos.blackhole.nc95.tools.n26_seg_peak import peak_of

    out = {"args": vars(a), "load_start": load_avg(), "stages": {}}
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.model import NC95Device

    def entries():
        try:
            return int(mesh.num_program_cache_entries())
        except Exception:  # noqa: BLE001
            return None

    def stage(name, roots):
        v = R.dram_view(mesh)
        led = ledger(roots)
        tot = sum(led.values())
        rec = {"dram": v, "items_mb": led, "tensors_mb": round(tot, 1),
               "untracked_mb": round(v["allocated_gb"] * 1e3 - tot, 1), "program_cache_entries": entries(),
               "t": round(time.time() - t0, 1)}
        out["stages"][name] = rec
        print(name, json.dumps(rec), flush=True)

    t0 = time.time()
    try:
        stage("empty", [])
        m = NC95Device(mesh, max_ctx=a.ctx, load_mtp=True, lanes=a.lanes)
        stage("weights", [("W", m.W), ("m", {k: v for k, v in vars(m).items() if k != "W"})])
        states = [m.new_state(mtp=True) for _ in range(a.lanes)]
        roots = [("W", m.W), ("m", {k: v for k, v in vars(m).items() if k != "W"}), ("state", states)]
        stage("state", roots)
        if a.lanes == 1:
            spec, dec = SpecDecoder(m, states[0]), Decoder(m, states[0])
            decs = [spec, dec]
        else:
            from models.demos.blackhole.nc95.tt.lanes import LaneDriver

            on = LaneDriver(m, spec=True, states=states)
            decs = [on]
        roots += [("dec", decs)]
        stage("decoders", roots)
        out["prefill_seg_info"] = {"seg": m.prefill_seg(), **(getattr(m, "prefill_seg_info", None) or {})}
        src = next(c for c in json.load(open(a.prompts)) if c["id"] == a.id)["tokens"]
        # program binaries: graph-capture the first prefill segment (fresh programs) and size the persistent
        # high-address allocations (allocated, never freed in the capture)
        G.begin_graph_capture(G.RunMode.NORMAL)
        try:
            m2 = m.prefill_seg()
            m.reset_state(states[0])
            m.forward(src[:m2], states[0])
        finally:
            g = G.end_graph_capture()
        live = {}
        for n in g:
            p = n.get("params") or {}
            if n["node_type"] == "buffer_allocate" and p.get("type") == "DRAM":
                live[(p["device_id"], p["address"])] = int(p["max_size_per_bank"]) * 8
            elif n["node_type"] == "buffer_deallocate" and p.get("type") == "DRAM":
                live.pop((p["device_id"], p["address"]), None)
        devs = sorted({k[0] for k in live})
        per = [v for k, v in live.items() if k[0] == devs[0]] if devs else []
        per.sort()
        out["seg0_persistent"] = {"n": len(per), "total_mb": round(sum(per) / 1e6, 2),
                                  "median_kb": round(per[len(per) // 2] / 1e3, 1) if per else None,
                                  "max_kb": round(per[-1] / 1e3, 1) if per else None,
                                  "p90_kb": round(per[int(len(per) * 0.9)] / 1e3, 1) if per else None,
                                  "peak_mb": round(peak_of(g, 8)[0] / 1e6, 1)}
        print("seg0_persistent", out["seg0_persistent"], flush=True)
        del g
        stage("after_seg0", roots)
        m.reset_state(states[0])
        if a.lanes == 1:
            toks = src[: a.prompt_len]
            tb = time.time()
            t0_, g_last = m.prefill(toks, states[0], mtp=True)
            out["prefill_s"] = round(time.time() - tb, 1)
            stage("prefill", roots)
            gen, drafts = [t0_], spec.start(g_last, len(toks))
            for _ in range(a.steps):
                em, drafts = spec.step(gen[-1], drafts, len(toks) + len(gen) - 1)
                gen += em
            out["gen"] = gen
            stage("decode", roots)
            spec.release()
        else:
            L = a.prompt_len
            res = on.run([{"id": "l0", "tokens": src[:L], "max_new": 1 + 4 * a.steps},
                          {"id": "l1", "tokens": src[L: 2 * L], "max_new": 1 + 4 * a.steps}])
            out["prefill_s"] = {s["id"]: round(s["prefill_s"], 1) for s in res}
            out["gen"] = {s["id"]: s["gen"] for s in res}
            stage("decode", roots)
        m.release_traces()
        stage("released", roots)
    finally:
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
