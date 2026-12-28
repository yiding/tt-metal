# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 cut host work, host-only microbenchmark (no cards): the expert cache's per-cut host parts in the old order
(NC95_EXPERT_CACHE_CUT_HOST=old, S4) and the new one (every part), as q38fn D43's table: pre (record unpack, observe,
misses), kernel (the real CPU MoE on the banked host images), post (routed_done or its deferral), image (host_lat's host
image), deferred (the bookkeeping run under the next segment). The write itself needs the cards (stubbed here: 0).

The cuts are real: a CachePath with the K128 LRU manager of the first ``--layers`` cached ordinals (warm sets, masks,
uploads decided; the uploads themselves stubbed), the routed ids and weights of the N14 decode dumps (one row = one
verify row of a dump step), random bf16 latents. Each cut's read is a spin of ``--gap-us`` after the replayer's wake (the
device time the CPU workers spin through, as q38fn's kbench). Arms alternate (ABAB); each arm starts from a fresh
manager, so both see the same cuts, misses and uploads; the written images are compared bitwise across arms.

The old arm's image is ttnn.from_torch of a [2, 1, T, L] tensor without a mapper (one shard of both parts: a proxy of
the two-card sharded image, same bytes); the new arm writes the same layout in place.

    nice -n 10 python tools/n38_cut_bench.py --rows 1 3 --passes 300 --out x.json
"""

import argparse
import hashlib
import json
import os
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch


def loadavg() -> str:
    return " ".join(open("/proc/loadavg").read().split()[:3])


def spin(ns):
    end = time.perf_counter_ns() + ns
    while time.perf_counter_ns() < end:
        pass


class _Stager:  # the uploads are device work: decided, not done
    staged, room = 8, 16

    def stage(self, items):
        return []

    def write(self, count, cq_id=0):
        pass

    def copy(self, slots, pairs):
        pass


class _Inline:
    def submit(self, job, *args):
        return SimpleNamespace(result=lambda: job(*args))


def make_manager(CM, EC, cfg, cpu):
    """A CacheManager without the device parts (slots, stager, table tensor): real policy, masks, decisions."""
    policy = EC.policy_from_config(cfg)
    m = CM.CacheManager.__new__(CM.CacheManager)
    m.config, m.policy, m.tp, m.cpu, m.images = cfg, policy, 2, cpu, None
    m.layers = tuple(sorted(policy.order))
    m.stage, m.tail_cq, m.mesh = cfg.stage, None, None
    m.row = {o: i for i, o in enumerate(policy.order)}
    m._last_layer = max(m.layers)
    m.closed, m.passes, m.policy_ms = False, 0, 0.0
    m._pass_rows, m._pending_reset, m._prefilling, m._observed, m._plan = {}, False, False, set(), None
    m._parts_ms = dict.fromkeys(("stage", "write", "copy", "table", "masks", "tail"), 0.0)
    m._table_np = policy.table()
    m._masks = {o: frozenset(policy.cached(o)) for o in policy.order}
    m._miss = {o: CM._miss_array(m._masks[o]) for o in policy.order}
    m.stager, m.slots, m._background = _Stager(), {o: {"w1": None, "w2": None} for o in m.layers}, _Inline()
    m._write_table = lambda blocking=True: None
    m._log = lambda stats: None
    m.dropped_misses = m.assert_checks = m.upload_checks = 0
    m.used = {o: np.zeros(EC.ROUTED_EXPERTS, dtype=np.int64) for o in policy.order}
    m._log_window, m._log_passes = EC.PassStats(), 0
    for o in m.layers:
        m._set_mask(o)
    return m


def run_arm(args, parts, T, records, cpu, mods):
    CP, CM, EC, SG, ttnn = mods
    cfg = EC.config_from_env({"NC95_EXPERT_CACHE": str(args.slots), "NC95_EXPERT_CACHE_LAYERS": str(args.layers)})
    mgr = make_manager(CM, EC, cfg, cpu)
    path = CP.CachePath.__new__(CP.CachePath)
    path.recorder = SG.SegmentRecorder(object())
    rp = path.replayer = SG.SegmentReplayer(object())
    rp.wake = cpu.wake
    enq = int(args.enqueue_us * 1e3)
    rp._enqueue = lambda tid: spin(enq)
    path.eager_cuts, path._last, path._eager_open, path.observing = 0, max(mgr.layers), False, True
    path.k, path.latent, path.config, path.policy = 10, 768, cfg, mgr.policy
    path.manager, path.cpu, path._counting, path.used = mgr, cpu, False, None
    path.cpu_calls = path.cpu_pairs = path.cpu_ns = path.part_cuts = 0
    path.part_ns = dict.fromkeys(("pre", "kernel", "post", "image", "write"), 0)
    layout = ttnn.ROW_MAJOR_LAYOUT if T <= 8 else ttnn.TILE_LAYOUT

    def build(img):
        return ttnn.from_torch(img, dtype=ttnn.float32, layout=layout)

    def image(r):
        img = torch.zeros(2, 1, T, 768)
        if r is not None:
            img[0, 0] = r
        return build(img)

    b = SimpleNamespace(out=torch.empty(T, 768), staged=CP.StagedLat(build, 2, T, 768, T <= 8), zero_image=image(None),
                        image=image, host_lat="host_lat")
    assert b.staged.ok
    path.rows = {T: b}
    path.set_cut_host(parts)
    rp.pass_hooks.append(path._replay_boundary)
    digest = hashlib.sha256()
    ttnn.copy_host_to_device_tensor = lambda img, target, cq_id=None, blocking=True: None
    gap = int(args.gap_us * 1e3)
    current = {}

    def read(cut, cq):
        spin(gap)  # the device time before the cut's record lands (the workers spin)
        return current[cut.layer]

    path.read = read
    real_write = path.write

    def write(cut, routed, cq_id):
        real_write(cut, routed, cq_id)
        digest.update(b"-" if routed is None else routed.numpy().tobytes())

    path.write = write
    layers = mgr.layers
    cuts = [SG.SegmentCut(SG.EXPERT, f"l{o}", layer=o, rows=T, port=path) for o in layers]
    trace = SimpleNamespace(trace_ids=list(range(len(layers) + 1)), cuts=cuts, label="b", released=False, cq_id=0,
                            expert_cuts=cuts)
    warm = args.warm_passes
    load0 = loadavg()
    for k, rec in enumerate(records):
        if k == warm:
            path.reset_parts()
            rp.counters.reset()
            c0 = (path.cpu_calls, path.cpu_pairs)
            t0 = time.perf_counter_ns()
        current.update(rec)
        rp.run(trace)
    wall = (time.perf_counter_ns() - t0) / 1e3
    n = path.part_cuts
    out = path.cut_parts()
    c = rp.counters
    out.update({"routed": round(c.routed_ns / 1e3 / n, 2), "service_wo_read": round((c.routed_ns + c.write_ns) / 1e3 / n, 2),
                "cpu_calls": path.cpu_calls - c0[0], "cpu_pairs": path.cpu_pairs - c0[1],
                "hit_rate": round(mgr.policy.total.hits / max(1, mgr.policy.total.hits + mgr.policy.total.misses), 4),
                "wall_us_per_cut": round(wall / n, 2), "load": [load0, loadavg()], "digest": digest.hexdigest()[:16]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 3])
    ap.add_argument("--passes", type=int, default=300)
    ap.add_argument("--warm-passes", type=int, default=20)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--slots", type=int, default=128)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--gap-us", type=float, default=200.0)
    ap.add_argument("--enqueue-us", type=float, default=10.0)
    ap.add_argument("--reps", type=int, default=2, help="ABAB repetitions")
    ap.add_argument("--items", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import ttnn

    from models.demos.blackhole.nc95 import config as C
    from models.demos.blackhole.nc95.cpu.bench import DUMPS, NC95_CACHE, load_routing
    from models.demos.blackhole.nc95.tt import banked_host as BH
    from models.demos.blackhole.nc95.tt import cache_manager as CM
    from models.demos.blackhole.nc95.tt import cache_path as CP
    from models.demos.blackhole.nc95.tt import expert_cache as EC
    from models.demos.blackhole.nc95.tt import segments as SG

    os.environ[CP.CPU_THREADS_ENV] = str(a.threads)
    cfg = EC.config_from_env({"NC95_EXPERT_CACHE": str(a.slots), "NC95_EXPERT_CACHE_LAYERS": str(a.layers)})
    order = EC.policy_from_config(cfg).order
    d = C.load_dims()
    blocks = EC.moe_blocks(d.blocks)
    names = {o: f"L{d.blocks[blocks[o]]['mixer_idx']}.moe" for o in order}
    cpu = CP.open_cpu(BH.default_dir(NC95_CACHE), names)
    pool = load_routing(a.items, 1)
    g = torch.Generator().manual_seed(0)
    out = {"args": vars(a), "dumps": DUMPS, "cached": list(order), "threads": cpu.threads, "load_start": loadavg(),
           "arms": {}}
    mods = (CP, CM, EC, SG, ttnn)
    copy = ttnn.copy_host_to_device_tensor
    try:
        for T in a.rows:
            records, it, s = [], 0, 0
            for _ in range(a.passes):
                ids, ws = pool[it]
                rec = {}
                for o in order:
                    r_ids = ids[s, :T, o].to(torch.int64) if T <= 3 else ids[s, :, o].repeat(-(-T // 3), 1)[:T]
                    r_ws = ws[s, :T, o] if T <= 3 else ws[s, :, o].repeat(-(-T // 3), 1)[:T]
                    lat = torch.randn(T, 768, generator=g).to(torch.bfloat16)
                    w = torch.zeros(SG_words(T), dtype=torch.int32)
                    w[: T * 10] = r_ids.reshape(-1).to(torch.int32)
                    w[T * 10 : 2 * T * 10] = r_ws.reshape(-1).float().contiguous().view(torch.int32)
                    w[2 * T * 10 : 2 * T * 10 + T * 384] = lat.reshape(-1).view(torch.int32)
                    rec[o] = w
                records.append(rec)
                s += 1
                if s >= len(ids):
                    it, s = (it + 1) % len(pool), 0
            for rep in range(a.reps):
                for arm, parts in (("old", ()), ("new", CP.CUT_HOST_PARTS)):
                    r = run_arm(a, parts, T, records, cpu, mods)
                    out["arms"].setdefault(f"rows{T}", {}).setdefault(arm, []).append(r)
                    print(f"rows {T} {arm} rep {rep}", json.dumps(r), flush=True)
            arms = out["arms"][f"rows{T}"]
            digests = {r["digest"] for v in arms.values() for r in v}
            out.setdefault("bitwise", {})[f"rows{T}"] = len(digests) == 1
    finally:
        ttnn.copy_host_to_device_tensor = copy
        cpu.close()
    out["load_end"] = loadavg()
    json.dump(out, open(a.out, "w"), indent=1)
    print("bitwise", out["bitwise"], "load", out["load_start"], "->", out["load_end"], flush=True)
    return 0 if all(out["bitwise"].values()) else 1


def SG_words(T):
    from models.demos.blackhole.nc95.tt.fused import moe_route

    return moe_route.record_words(T, 10, 768)


if __name__ == "__main__":
    sys.exit(main())
