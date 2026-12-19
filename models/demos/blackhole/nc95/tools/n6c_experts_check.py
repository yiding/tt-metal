# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N6c check: tt/fused/experts_idx (one program, valid on-card slots only) against the composed indexed experts
(MoELayer.experts_slots: sparse_matmul pair + relu2 + slot_sum) and an fp64 host reference, on random lat / routing
with E random bfp4 experts (one device; simulator or card), with optional traced timings.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n6c_experts_check.py
"""

import argparse
import json
import time
import types

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 4, 8])
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--valid", nargs="*", default=["half", "all", "none"],
                    help="slot validity patterns; N20: route<P> = each row k distinct experts of a pool of P (rows share "
                         "experts, as verify rows do), about half of them on this card")
    ap.add_argument("--dedup", type=int, default=0, help="N20: also the per-slot program (dedup 0), bitwise vs dedup 1")
    ap.add_argument("--save", help="N20: save every case's fused output (torch.save) for a bitwise check vs another tree")
    ap.add_argument("--time", type=int, default=0)
    ap.add_argument("--banked", type=int, default=0, help="N16: also the banked expert layout (bitwise vs interleaved)")
    ap.add_argument("--no-composed", action="store_true", help="skip the composed chain (card timing of the fused arms)")
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1, trace_region_size=(64 << 20) if a.time else 0)
    import ttnn

    from models.demos.blackhole.nc95.tt import moe as M
    from models.demos.blackhole.nc95.tt.fused import experts_idx
    from models.demos.blackhole.nc95.tt.ops import Ops

    ops = Ops(mesh)
    g = torch.Generator().manual_seed(3)
    k, H, L, clamp = 10, 4096, 768, 16.0
    E = max(a.experts, k * max(a.rows))  # sparse_matmul indexed mode needs slots <= experts
    w1h = torch.randn(1, E, L, H, generator=g) * 0.05
    w2h = torch.randn(1, E, H, L, generator=g) * 0.02
    kw = dict(layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w1 = ttnn.from_torch(w1h, dtype=ttnn.bfloat4_b, **kw)
    w2 = ttnn.from_torch(w2h, dtype=ttnn.bfloat4_b, **kw)
    w1q, w2q = ttnn.to_torch(w1).double(), ttnn.to_torch(w2).double()
    d = types.SimpleNamespace(expert_hidden=H, latent=L, relu2_clamp=clamp)
    fake = types.SimpleNamespace(ops=ops, d=d, k=k, cfg={}, w1=w1, w2=w2, eck=ops.ck["hifi4"], banked=False,
                                 _spd=ttnn.from_torch(torch.ones(1, 1, 1, E, dtype=torch.bfloat16), dtype=ttnn.bfloat16,
                                                      layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh))
    res, saved = [], {}
    import inspect

    has_dedup = "dedup" in inspect.signature(experts_idx.run).parameters
    if a.banked:
        from models.demos.blackhole.nc95.tt.fused import xlayout as XL

        w1b = XL.Banked(*XL.relayout(w1, 1, 1, 0))
        w2b = XL.Banked(*XL.relayout(w2, 1, experts_idx.Q, 0))
        fake_b = types.SimpleNamespace(**{**vars(fake), "w1": w1b, "w2": w2b, "banked": True, "cfg": {}})

    def dirty_l1():
        """fill the free L1 with NaN and free it again: CB space a kernel does not write then holds NaN (N12)"""
        held, rows_ = [], 2048
        while rows_ >= 32:
            try:
                held.append(ttnn.full([1, 1, rows_, 1024], float("nan"), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                      device=mesh, memory_config=ttnn.L1_MEMORY_CONFIG))
            except Exception:
                rows_ //= 2
        ttnn.synchronize_device(mesh)
        for t in held:
            ttnn.deallocate(t)

    def timed(fn):
        fn()
        ttnn.synchronize_device(mesh)
        tid = ttnn.begin_trace_capture(mesh, cq_id=0)
        for _ in range(a.time):
            fn()
        ttnn.end_trace_capture(mesh, tid, cq_id=0)
        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
        t0 = time.perf_counter()
        for _ in range(5):
            ttnn.execute_trace(mesh, tid, cq_id=0, blocking=False)
        ttnn.synchronize_device(mesh)
        ttnn.release_trace(mesh, tid)
        return round((time.perf_counter() - t0) / (5 * a.time) * 1e6, 1)

    try:
        for T in a.rows:
            S = k * T
            for pat in a.valid:
                lat_h = torch.randn(1, 1, T, L, generator=g)
                ids_h = torch.randint(0, E, (S,), generator=g)
                ws_h = torch.rand(S, generator=g) + 0.05
                if pat.startswith("route"):
                    pool = int(pat[5:])
                    ids_h = torch.stack([torch.randperm(pool, generator=g)[:k] for _ in range(T)]).reshape(S)
                    oncard = torch.rand(pool, generator=g) < 0.5
                    off = ~oncard[ids_h]
                    ids_h = ids_h % E
                elif pat == "half":
                    off = torch.rand(S, generator=g) < 0.5
                elif pat == "none":
                    off = torch.ones(S, dtype=torch.bool)
                else:
                    off = torch.zeros(S, dtype=torch.bool)
                ids_h[off] = 0
                ws_h[off] = 0
                lat = ttnn.from_torch(lat_h, dtype=ttnn.bfloat16, **kw)
                ids = ttnn.from_torch(ids_h.view(1, 1, 1, S).to(torch.int32), dtype=ttnn.uint16,
                                      layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
                ws = ttnn.from_torch(ws_h.view(1, 1, S, 1), dtype=ttnn.float32, **kw)
                if T > experts_idx.MAX_ROWS:  # N16: rows > 8 only through the banked layer path (8-row pieces)
                    f = lambda: M.MoELayer.experts_slots(fake_b, lat, ids, ws)  # noqa: E731
                else:
                    f = lambda: experts_idx.run(lat, ids, ws, w1, w2, k, clamp)  # noqa: E731

                def c():
                    M.EXPERTS_FUSED = False  # the composed chain
                    try:
                        return M.MoELayer.experts_slots(fake, lat, ids, ws)
                    finally:
                        M.EXPERTS_FUSED = True
                dirty_l1()
                fo = f()
                xf = ttnn.to_torch(fo).double().reshape(T, L)
                fpad = ttnn.get_device_tensors(fo)[0].cpu().to_torch_with_padded_shape().float()[..., T:, :]
                xc = xf if a.no_composed else ttnn.to_torch(c()).double().reshape(T, L)
                # fp64 reference on the bf16 h the device chain rounds to
                latq = ttnn.to_torch(lat).double().reshape(T, L)
                ref = torch.zeros(T, L, dtype=torch.float64)
                for s in range(S):
                    if off[s]:
                        continue
                    t, e = s // k, int(ids_h[s])
                    h = (latq[t] @ w1q[0, e]).float().bfloat16().double()
                    h = (torch.relu(clamp * torch.tanh(h / clamp)) ** 2).float().bfloat16().double()
                    ref[t] += float(ws_h[s]) * (h @ w2q[0, e])
                scale = float(ref.abs().max()) or 1.0
                saved[f"{T}_{pat}"] = xf.clone()
                r_ = {"rows": T, "valid": pat, "nv": int((~off).sum()), "nu": len(set(ids_h[~off].tolist())),
                      "equal_frac": float((xf == xc).double().mean()),
                      "maxdiff_vs_composed": float((xf - xc).abs().max()),
                      "err_fused_rel": float((xf - ref).abs().max()) / scale,
                      "err_composed_rel": float((xc - ref).abs().max()) / scale,
                      "ref_max": scale, "out_pad_zero": bool((fpad == 0).all())}
                if a.banked:
                    fb = lambda: M.MoELayer.experts_slots(fake_b, lat, ids, ws)  # noqa: E731
                    dirty_l1()
                    xb = ttnn.to_torch(fb()).double().reshape(T, L)
                    r_["banked_bitwise"] = bool(torch.equal(xb, xf))
                if a.dedup and has_dedup:
                    f0 = lambda: experts_idx.run(lat, ids, ws, w1, w2, k, clamp, dedup=0)  # noqa: E731
                    dirty_l1()
                    x0 = ttnn.to_torch(f0()).double().reshape(T, L)
                    r_["dedup_bitwise"] = bool(torch.equal(x0, xf))
                    if a.banked:
                        f0b = lambda: experts_idx.run(lat, ids, ws, w1b, w2b, k, clamp, dedup=0)  # noqa: E731
                        dirty_l1()
                        r_["banked_dedup_bitwise"] = bool(torch.equal(ttnn.to_torch(f0b()).double().reshape(T, L), xb))
                if a.time:
                    r_["fused_us"] = timed(f)
                    if a.dedup and has_dedup:
                        r_["fused_nodedup_us"] = timed(f0)
                        if a.banked:
                            r_["banked_nodedup_us"] = timed(f0b)
                    if a.banked:
                        r_["banked_us"] = timed(fb)
                    if not a.no_composed:
                        r_["composed_us"] = timed(c)
                print(json.dumps(r_), flush=True)
                res.append(r_)
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    if a.save:
        torch.save(saved, a.save)


if __name__ == "__main__":
    main()
