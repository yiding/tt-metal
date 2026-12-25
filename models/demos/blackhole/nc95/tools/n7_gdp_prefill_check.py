# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N7 #3 check (simulator or card): the fused GDP prefill (tt/fused/gdp_prefill, NC95_GDP_PREFILL_FUSED=1) against
the composed fused-state prefill (GDPLayer.mix, chunk op on the rank-4 path) and a float64 recurrence
(n5a_step_check.reference), on a stub GDP layer with random weights and a random starting state / window. Also checks
the pre program's flat outputs against torch-built interleaved tensors from the fp64 conv output.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n7_gdp_prefill_check.py \
        --tokens 40 --span 2048
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tools.n5a_step_check import pcc, reference
from models.demos.blackhole.nc95.tt import runtime as R


def flat_reference(P, db, win, taps, dt, negA, H, n):
    """fp64 conv / gates -> the pre program's flat q, k, v (bf16-rounded y), g, beta over 3 * ceil32(n) rows."""
    f = lambda x: x.double()  # noqa: E731
    dk, dv, nh = 128, 64, 3
    nq, nk = H * dk, H * nh * dk
    C = nq + nk + H * nh * dv
    xc = torch.cat([f(win), f(P[:n, :C])])
    y = sum(f(taps[j]) * xc[j : j + n] for j in range(4))
    y = (y * torch.sigmoid(y)).float().bfloat16().float()
    R3 = 3 * (-(-n // 32) * 32)
    q = torch.zeros(R3, H * dk)
    k = torch.zeros(R3, H * dk)
    v = torch.zeros(R3, H * dv)
    g = torch.zeros(R3, H)
    beta = torch.zeros(R3, H)
    a = f(db[:n, :H]) + f(dt)
    sp = torch.where(a > 20, a, torch.log1p(torch.exp(a)))
    lg = (f(negA) * sp).float()
    bl = torch.sigmoid(f(db[:n, H : H + nh * H])).float().reshape(n, H, nh)
    yk = y[:, nq : nq + nk].reshape(n, H, nh, dk)
    yv = y[:, nq + nk : C].reshape(n, H, nh, dv)
    for t in range(n):
        q[3 * t + 2] = y[t, :nq]
        g[3 * t] = lg[t]
        for i in range(nh):
            k[3 * t + i] = yk[t, :, i].reshape(-1)
            v[3 * t + i] = yv[t, :, i].reshape(-1)
            beta[3 * t + i] = bl[t, :, i]
    return q, k, v, g, beta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, nargs="*", default=[40])
    ap.add_argument("--span", type=int, default=2048, help="tokens per chunk-op call (a multiple of 32)")
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-composed", action="store_true")
    ap.add_argument("--v2", action="store_true", help="pre rows v2 (N9 #3): check pre2, compare it to pre, fused arm on v2")
    ap.add_argument("--time", type=int, default=0, help="with --v2: warm per-call ms of pre v1 and v2 (N calls)")
    ap.add_argument("--pad-garbage", action="store_true",
                    help="P / db tile padding rows (tokens >= T) filled with nan / inf / 3e38 (must not be read; N12)")
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt import gdp as G
    from models.demos.blackhole.nc95.tt.fused import gdp_prefill
    from models.demos.blackhole.nc95.tt.gdp import GDPLayer
    from models.demos.blackhole.nc95.tt.ops import Ops

    H, dk, dv, nh = a.heads, 128, 64, 3
    C = H * (dk + nh * dk + nh * dv)
    g = torch.Generator().manual_seed(a.seed)
    rnd = lambda *s, scale=1.0: torch.randn(*s, generator=g) * scale  # noqa: E731

    def dev(x, dtype):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def host(x):
        return ttnn.to_torch(x).float()

    def dev_rows(x, dtype):
        """x [T, w] as [1, 1, T, w]; with --pad-garbage its tile padding rows hold non-finite / huge values"""
        T_, w = x.shape
        Tp = -(-T_ // 32) * 32
        if not a.pad_garbage or Tp == T_:
            return dev(x.reshape(1, 1, T_, w), dtype)
        junk = torch.tensor([float("nan"), float("inf"), float("-inf"), 3.0e38, -3.0e38])
        full = junk[torch.arange(Tp * w) % len(junk)].reshape(Tp, w)
        full[:T_] = x.float()
        t = dev(full.to(x.dtype).reshape(1, 1, Tp, w), dtype)
        return ttnn.reshape(t, ttnn.Shape([1, 1, T_, w]), ttnn.Shape([1, 1, Tp, w]))

    taps_h = rnd(4, C, scale=0.4).bfloat16()
    dt = rnd(H, scale=0.5).bfloat16().float()
    negA = -torch.exp(rnd(H, scale=0.5))
    onw = (1 + rnd(H * dv, scale=0.1)).bfloat16().float()
    gc = torch.zeros(1, 1, 32, 64)
    gc[0, 0, :, :H] = dt
    gc[0, 0, :, 32 : 32 + H] = negA
    taps = [dev(taps_h[j].reshape(1, 1, 1, C), ttnn.bfloat16) for j in range(4)]
    gc_d = dev(gc, ttnn.float32)
    onw_d = dev(onw.reshape(1, 1, 1, H * dv), ttnn.float32)

    L = GDPLayer.__new__(GDPLayer)
    L.ops, L.H, L.dk, L.dv, L.nh = Ops(mesh), H, dk, dv, nh
    L.nq, L.nk, L.nv, L.C = H * dk, H * nh * dk, H * nh * dv, C
    L.taps = [dev(taps_h[j].float().reshape(1, 1, 1, C), ttnn.float32) for j in range(4)]
    L.negA = dev(negA.reshape(1, 1, 1, H), ttnn.float32)
    L.dt_bias = dev(dt.reshape(1, 1, 1, H), ttnn.float32)
    L.o_norm = onw_d
    L.fused, L._fused_consts = True, (taps, gc_d)
    G.PREFILL_SPAN = a.span
    res = {"heads": H, "span": a.span, "runs": []}
    try:
        for T in a.tokens:
            S_h = rnd(H, dk, dv, scale=0.05)
            win_h = rnd(3, C).bfloat16()
            P_h = rnd(T, C + H * dv).bfloat16()
            db_h = torch.zeros(T, 64)
            db_h[:, : H + nh * H] = rnd(T, H + nh * H)
            db_h = db_h.bfloat16()
            r = {"tokens": T}

            # pre program alone (first span), against the fp64 conv / gates
            n0 = min(T, a.span)
            q_d, k_d, v_d, g_d, b_d = gdp_prefill.flat_inputs(mesh, H, n0)
            wo_d = dev(torch.zeros(1, 1, 3, C), ttnn.bfloat16)
            pre_ins = (dev_rows(P_h, ttnn.bfloat16), dev_rows(db_h, ttnn.bfloat16),
                       dev(win_h.reshape(1, 1, 3, C), ttnn.bfloat16), taps, gc_d)
            t0 = time.time()
            (gdp_prefill.pre2 if a.v2 else gdp_prefill.pre)(*pre_ins, wo_d, q_d, k_d, v_d, g_d, b_d, heads=H, tb0=0, n=n0)
            ttnn.synchronize_device(mesh)
            r["pre_s"] = round(time.time() - t0, 2)
            if a.v2:  # v2 against v1 on the same inputs (bitwise expected)
                v1 = gdp_prefill.flat_inputs(mesh, H, n0)
                wo1 = dev(torch.zeros(1, 1, 3, C), ttnn.bfloat16)
                gdp_prefill.pre(*pre_ins, wo1, *v1, heads=H, tb0=0, n=n0)
                for name, x2, x1 in zip(("q", "k", "v", "g", "beta", "win"), (q_d, k_d, v_d, g_d, b_d, wo_d), (*v1, wo1)):
                    r[f"v2_{name}_bitwise"] = bool(torch.equal(host(x2), host(x1)))
                if a.time:  # warm per-call wall (device sync each call), v1 then v2
                    for nm, fn, outs in (("v1", gdp_prefill.pre, (wo1, *v1)),
                                         ("v2", gdp_prefill.pre2, (wo_d, q_d, k_d, v_d, g_d, b_d))):
                        ts = []
                        for _ in range(a.time):
                            tb = time.perf_counter()
                            fn(*pre_ins, *outs, heads=H, tb0=0, n=n0)
                            ttnn.synchronize_device(mesh)
                            ts.append(round((time.perf_counter() - tb) * 1e3, 3))
                        r[f"pre_{nm}_ms"] = sorted(ts)
            fr = flat_reference(P_h, db_h, win_h, taps_h, dt, negA, H, n0)
            R3 = fr[0].shape[0]
            for name, got_d, ref in zip(("q", "k", "v", "g", "beta"), (q_d, k_d, v_d, g_d, b_d), fr):
                got = host(got_d).reshape(R3, -1)[:, : ref.shape[1]]
                d = (got - ref).abs()
                r[f"pre_{name}_eq"] = round(float((d == 0).float().mean()), 5)
                r[f"pre_{name}_max"] = float(d.max())
            xc = torch.cat([win_h.float(), P_h[:n0, :C].float()])
            r["pre_win_exact"] = bool(torch.equal(host(wo_d).reshape(3, C), xc[n0 : n0 + 3]))
            print(json.dumps(r), flush=True)

            ref_out, ref_S, _, xc = reference(P_h, db_h, win_h, taps_h, dt, negA, onw, S_h, H, T)

            def arm(fused):
                G.PREFILL_FUSED = fused
                gdp_prefill.PRE_V2 = a.v2
                st = {"fused": True, "S": dev(S_h.reshape(1, H, dk, dv), ttnn.float32),
                      "win": dev(win_h.reshape(1, 1, 3, C), ttnn.bfloat16)}
                t0 = time.time()
                on = L.mix(dev_rows(P_h, ttnn.bfloat16), dev_rows(db_h, ttnn.bfloat16),
                           st, verify=False, chunked=True)
                ttnn.synchronize_device(mesh)
                s = time.time() - t0
                out = host(ttnn.typecast(on, ttnn.bfloat16) if on.dtype != ttnn.bfloat16 else on).reshape(T, H * dv)
                return out, host(st["S"]).reshape(H, dk, dv), host(st["win"]).reshape(3, C), s

            f_out, f_S, f_win, f_s = arm(True)
            r.update({"f_s": round(f_s, 2), "f_out_pcc": pcc(f_out, ref_out),
                      "f_out_rel": float((f_out - ref_out).norm() / ref_out.norm()),
                      "f_S_rel": float((f_S - ref_S).norm() / ref_S.norm()),
                      "f_win_exact": bool(torch.equal(f_win, xc[T : T + 3]))})
            if not a.no_composed:
                c_out, c_S, c_win, c_s = arm(False)
                r.update({"c_s": round(c_s, 2), "c_out_pcc": pcc(c_out, ref_out),
                          "c_out_rel": float((c_out - ref_out).norm() / ref_out.norm()),
                          "c_S_rel": float((c_S - ref_S).norm() / ref_S.norm()),
                          "c_win_exact": bool(torch.equal(c_win, xc[T : T + 3])),
                          "fc_out_rel": float((f_out - c_out).norm() / ref_out.norm()),
                          "fc_S_rel": float((f_S - c_S).norm() / ref_S.norm())})
            G.PREFILL_FUSED = False
            print(json.dumps(r), flush=True)
            res["runs"].append(r)
    finally:
        R.close_mesh(mesh)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
