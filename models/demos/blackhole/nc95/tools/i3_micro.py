# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""I3 stage A micro (TP2, cards or the two-chip simulator): wall time per call of the token selection programs, arms
off / list / loop / both (tt/fused/head_sample LIST, LOOP; head_argmax LOOP) / rust (NC95_SAMPLER_RUST), on real logits rows and on flat rows.

Families, per (rows T, lanes B) of --shapes:
    argmax    head_argmax.run
    rows      head_sample.rows as the plain step (T = B) or the verify (T > B, with probes) calls it
    draft     head_sample.rows draft + qcache copy (T = B)
    residual  head_sample.residual, every lane rejecting a draft (T > B)
    chain     argmax -> all_gather -> rows -> all_gather [-> residual], as one head call [and its verify residual]
--n calls run back to back in one captured trace, cycling --inputs logits sets with a new position (new draws) per call;
time = wall of execute_trace / n (profiler off), --reps repetitions with the arms interleaved. Every call's output tile
must be bit identical to the off arm's, and the off arm's maxima must be the host's.
Kinds: real (LG1 assistant-row logits, every fourth set the N23 rows), flat (a constant row: every column is kept; as drafts have the
same row, no weight is left for the residual), t1.5m0 (the rows of real with temperature 1.5 and min_p 0: many columns are kept).

    python models/demos/blackhole/nc95/tools/i3_micro.py --out micro.json
"""

import argparse
import json
import os
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.i3_check import ARMS, LG1, N23
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S

V, Vc = 262144, 131072


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="*", default=["1x1", "3x1", "6x1", "2x2", "6x2"], help="TxB: rows x lanes")
    ap.add_argument("--kinds", nargs="*", default=["real", "flat"])
    ap.add_argument("--arms", nargs="*", default=[n for n in ARMS if n != "rust"], help="NAME@N: head_argmax on N cores instead of the kernel's own number")
    ap.add_argument("--rust", default="1", help="arm rust: the parts of the sampler that run in Rust, as in NC95_SAMPLER_RUST")
    ap.add_argument("--families", nargs="*", default=["argmax", "rows", "draft", "residual", "chain"])
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--n-flat", type=int, default=16)
    ap.add_argument("--inputs", type=int, default=8)
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--out")
    a = ap.parse_args()
    assert a.arms[0] == "off", a.arms
    res = {"args": vars(a), "load_start": load_avg(), "us": {}, "bitwise": {}}
    real = torch.load(LG1, weights_only=False, mmap=True)["decode"]
    n23 = torch.stack([r["dec"] for r in torch.load(N23, weights_only=False)["rows"]])
    mesh = R.open_mesh(2, trace_region_size=R.TRACE_MB << 20)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import head_argmax as HA
    from models.demos.blackhole.nc95.tt.fused import head_sample as HS
    from models.demos.blackhole.nc95.tt.fused import sampler_rust

    D = ttnn.DRAM_MEMORY_CONFIG
    g = torch.Generator().manual_seed(a.seed)
    cc = R.collectives()
    rep, shard = ttnn.ReplicateTensorToMesh(mesh), ttnn.ShardTensorToMesh(mesh, dim=0)
    recommended = S.RECOMMENDED
    P = recommended

    def dev(x, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, mapper=rep):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=layout, device=mesh, memory_config=D, mesh_mapper=mapper)

    def u32(words, n):
        v = [((int(x) & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000 for x in words] + [0] * (n - len(words))
        return dev(torch.tensor(v, dtype=torch.int32).view(1, 1, 1, n), ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)

    def cards(x, T):  # [n, V] rows -> per card fp32 [1, 1, T, Vc] with NaN padding rows
        full = torch.full((2, 1, 32, Vc), float("nan"))
        for c in range(2):
            full[c, 0, : x.shape[0]] = x[:, c * Vc : (c + 1) * Vc]
        return ttnn.reshape(dev(full, mapper=shard), ttnn.Shape([1, 1, T, Vc]), ttnn.Shape([1, 1, 32, Vc]))

    def host(t):
        return [ttnn.to_torch(d).float().contiguous().view(torch.int32) for d in ttnn.get_device_tensors(t)]

    def arm(name):
        name, _, cores = name.partition("@")
        HA.CORES = int(cores or 0) or None
        os.environ["NC95_SAMPLER_RUST"] = a.rust if name == "rust" else "0"
        HS.LIST, HS.LOOP = map(bool, ARMS[name])
        HA.LOOP = HS.LOOP

    ar = dev(torch.arange(V, dtype=torch.float32).view(2, 1, 1, Vc), mapper=shard)
    ok_all = True
    try:
        for shape in a.shapes:
            T, B = map(int, shape.split("x"))
            Rr = T // B
            K = Rr - 1 if Rr > 1 else 2
            fams = [f for f in a.families if f != ("residual" if Rr == 1 else "draft")]
            for kind in a.kinds:
                P = recommended if kind in ("real", "flat") else S.SamplingParams(temperature=float(kind.split("m")[0][1:]), min_p=float(kind.split("m")[1]))
                n = a.n if kind == "real" else a.n_flat
                arm("off")
                sets = []
                for s in range(1 if kind == "flat" else a.inputs):
                    src = n23 if s % 4 == 3 else real
                    x = src[torch.randint(0, src.shape[0], (T,), generator=g)].float() if kind != "flat" else torch.full((T, V), 1.25)
                    lg = cards(x, T)
                    p = HA.run(lg, ar)
                    pair = cc.all_gather(p, dim=0, memory_config=D)
                    hp = host(p)
                    for c in range(2):
                        sl = x[:, c * Vc : (c + 1) * Vc]
                        ok_all &= torch.equal(hp[c].view(torch.float32).reshape(T, 2)[:, 0], sl.max(-1).values)
                    sp = u32(sum((S.SamplingParams(P.temperature, P.top_p, P.min_p, P.top_k, 1000 * s + l).words() for l in range(B)), []), 64)
                    top = x.topk(3, -1).indices  # drafts: a likely column of the row
                    dr = [int(top[l * Rr + min(j, Rr - 1), int(torch.randint(0, 3, (1,), generator=g))]) for l in range(B) for j in range(K)]
                    drafts = u32(dr + [0] * (32 - len(dr)), 32)
                    e = {"lg": lg, "pair": pair, "sp": sp, "drafts": drafts}
                    if Rr > 1:
                        acc = [int(torch.randint(0, K, (1,), generator=g)) for _ in range(B)]
                        q = x[[l * Rr + j for l in range(B) for j in range(K)]]
                        q = q + torch.randn(q.shape, generator=g) * 0.7 * (kind != "flat")
                        qw = [0] * 64
                        for i in range(q.shape[0]):
                            qb = S.f32_bits(q[i].numpy())
                            mb = int(qb[int(q[i].argmax())])
                            sq = int(S.weights(qb, mb, P).sum())
                            qw[8 * i : 8 * i + 5] = [1, sq & 0xFFFFFFFF, sq >> 32, 0, mb]
                        e.update(qc=cards(q, 32), qbuf=u32(qw, 64), abuf=u32(acc, 32))
                    sets.append(e)
                qo = dev(torch.zeros(1, 1, 32, Vc)) if Rr == 1 else None
                pos = [[dev(torch.randint(0, 1 << 20, (1,), generator=g).to(torch.int32), ttnn.int32, ttnn.ROW_MAJOR_LAYOUT)
                        for _ in range(B)] for _ in range(n)]
                if Rr > 1:  # the verify stats the residual reads (from the off arm), per call
                    stats = []
                    for i in range(n):
                        e = sets[i % len(sets)]
                        st = HS.rows(e["lg"], e["pair"], e["sp"], e["drafts"], ar, pos[i], B=B, R=Rr, K=K, probe=True)
                        stats.append(cc.all_gather(st, dim=0, memory_config=D))
                        ttnn.deallocate(st)

                def call(fam, i):
                    e = sets[i % len(sets)]
                    kw = dict(B=B, R=Rr, K=K)
                    com = (e["sp"], e["drafts"], ar, pos[i])
                    if fam == "argmax":
                        return [HA.run(e["lg"], ar)]
                    if fam == "rows":
                        return [HS.rows(e["lg"], e["pair"], *com, probe=Rr > 1, **kw)]
                    if fam == "draft":
                        return [HS.rows(e["lg"], e["pair"], *com, draft=True, qc=qo, **kw)]
                    if fam == "residual":
                        return [HS.residual(e["lg"], e["pair"], *com, qc=e["qc"], abuf=e["abuf"], qbuf=e["qbuf"], stats=stats[i], **kw)]
                    p = HA.run(e["lg"], ar)
                    pg = cc.all_gather(p, dim=0, memory_config=D)
                    st = HS.rows(e["lg"], pg, *com, probe=Rr > 1, **kw)
                    sg = cc.all_gather(st, dim=0, memory_config=D)
                    # p and st stay allocated: a buffer freed during the capture may be handed to a later arm's kept
                    # output, which this trace's replay would then overwrite
                    out = [p, st, pg, sg]
                    if Rr > 1:
                        out.append(HS.residual(e["lg"], pg, *com, qc=e["qc"], abuf=e["abuf"], qbuf=e["qbuf"], stats=sg, **kw))
                    return out

                for fam in fams:
                    tr = {}
                    for an in a.arms:
                        arm(an)
                        for t in call(fam, 0):  # warm the program cache before the capture
                            ttnn.deallocate(t)
                        ttnn.synchronize_device(mesh)
                        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
                        kept = [call(fam, i) for i in range(n)]
                        ttnn.end_trace_capture(mesh, tid, cq_id=0)
                        tr[an] = {"tid": tid, "kept": kept, "ts": []}
                    for r in range(a.reps):  # interleaved: drift and load hit every arm alike
                        for an in a.arms if r % 2 == 0 else a.arms[::-1]:
                            t0 = time.perf_counter()
                            ttnn.execute_trace(mesh, tr[an]["tid"], cq_id=0, blocking=True)
                            tr[an]["ts"].append((time.perf_counter() - t0) / n * 1e6)
                    key = f"T{T}B{B}_{kind}_{fam}"
                    ref = [[host(t) for t in k] for k in tr["off"]["kept"]]
                    bad, us = {}, {}
                    for an in a.arms:
                        if an != "off":
                            new = [[host(t) for t in k] for k in tr[an]["kept"]]
                            bad[an] = sum(not all(torch.equal(p, q) for t, u in zip(x, y) for p, q in zip(t, u)) for x, y in zip(ref, new))
                            for i, (x, y) in enumerate(zip(ref, new)):
                                for j, (t, u) in enumerate(zip(x, y)):
                                    if not all(torch.equal(p, q) for p, q in zip(t, u)):
                                        print(f"MISMATCH {key} {an}: call {i} tensor {j}", flush=True)
                        ts = sorted(tr[an]["ts"])
                        us[an] = {"median": ts[len(ts) // 2], "min": ts[0], "max": ts[-1], "all": tr[an]["ts"]}
                    distinct = len({str([c.tolist() for t in x for c in t]) for x in ref})
                    ok_all &= not any(bad.values())
                    res["us"][key], res["bitwise"][key] = us, {"calls": n, "distinct": distinct, "mismatched": bad}
                    off = us["off"]["median"]
                    print(f"{key:24s} off {off:8.2f}" + "".join(f" | {an} {us[an]['median']:8.2f} ({us[an]['median'] - off:+7.2f}; "
                          f"{us[an]['min']:.2f}..{us[an]['max']:.2f})" for an in a.arms[1:]) + f" us/call; mismatched {bad} of {n}, {distinct} distinct", flush=True)
                    for v in tr.values():
                        ttnn.release_trace(mesh, v["tid"])
                        for k in v["kept"]:
                            for t in k:
                                ttnn.deallocate(t)
                for e in sets:
                    for t in e.values():
                        ttnn.deallocate(t)
                for t in ([qo] if qo is not None else stats) + [t for q in pos for t in q]:
                    ttnn.deallocate(t)
    finally:
        arm("off")
        R.close_mesh(mesh)
    res["ran"] = sampler_rust.RAN
    res["ok"], res["load_end"] = bool(ok_all), load_avg()
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "ALL OK" if ok_all else "MISMATCH", flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
