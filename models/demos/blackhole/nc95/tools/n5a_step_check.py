# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N5a kernel check: tt/fused/gdp_step on random inputs vs a float64 torch reference of the same math (one device;
simulator or card). Reports PCC / max error of out, state, snapshots, history and the new window.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n5a_step_check.py --rows 1
"""

import argparse
import json
import time

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def reference(P, db, win, taps, dt, negA, onw, S, H, rows):
    """float64 reference; S: [H, 128, 64] (S^T). Returns out [rows, 64H], S, snaps [rows, H, 128, 64], xc."""
    f = lambda x: x.double()  # noqa: E731
    dk, dv, nh = 128, 64, 3
    nq, nk, nv = H * dk, H * nh * dk, H * nh * dv
    C = nq + nk + nv
    xc = torch.cat([f(win), f(P[:, :C])])  # [3 + rows, C]
    y = sum(f(taps[j]) * xc[j : j + rows] for j in range(4))
    y = y * torch.sigmoid(y)
    l2 = lambda x: x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)  # noqa: E731
    q = l2(y[:, :nq].reshape(rows, H, dk))
    k = l2(y[:, nq : nq + nk].reshape(rows, H, nh, dk))
    v = y[:, nq + nk : C].reshape(rows, H, nh, dv)
    z = f(P[:, C : C + H * dv]).reshape(rows, H, dv)
    a = f(db[:, :H]) + f(dt)
    sp = torch.where(a > 20, a, torch.log1p(torch.exp(a)))
    eg = torch.exp(f(negA) * sp)  # [rows, H]
    beta = torch.sigmoid(f(db[:, H : H + nh * H])).reshape(rows, H, nh)
    St = f(S).clone()
    o = torch.zeros(rows, H, dv, dtype=torch.float64)
    snaps = []
    for t in range(rows):
        St = St * eg[t][:, None, None]
        for i in range(nh):
            vr = torch.einsum("hk,hkv->hv", k[t, :, i], St)
            d = (v[t, :, i] - vr) * beta[t, :, i][:, None]
            St = St + torch.einsum("hk,hv->hkv", k[t, :, i], d)
        o[t] = torch.einsum("hk,hkv->hv", q[t], St) * dk**-0.5
        snaps.append(St.clone())
    g = o * (z * torch.sigmoid(z))
    n = g / torch.sqrt((g * g).mean(-1, keepdim=True) + 1e-5)
    out = (n.reshape(rows, H * dv) * f(onw)).float()
    return out, St.float(), torch.stack(snaps).float(), xc.float()


def pcc(a, b):
    a, b = a.flatten().double(), b.flatten().double()
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 4])
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--steps", type=int, default=2, help="chained calls per rows value (state carried)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    ap.add_argument("--dump", help="torch.save inputs and outputs of every call (diagnostics)")
    ap.add_argument("--beta-shift", type=float, default=0.0, help="added to the beta logits (diagnostics)")
    ap.add_argument("--decay-shift", type=float, default=0.0, help="added to the decay logits (diagnostics)")
    ap.add_argument("--pad-garbage", action="store_true",
                    help="P / db tile padding rows filled with nan / inf / 3e38 (the kernel must not read them; N12)")
    a = ap.parse_args()
    mesh = R.open_mesh(1)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import gdp_step

    H, dk, dv, nh = a.heads, 128, 64, 3
    C = H * (dk + nh * dk + nh * dv)
    g = torch.Generator().manual_seed(a.seed)
    rnd = lambda *s, scale=1.0: torch.randn(*s, generator=g) * scale  # noqa: E731

    def dev(x, dtype):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def host(x):
        return ttnn.to_torch(x).float()

    def dev_rows(x, dtype):
        """x [rows, w] as [1, 1, rows, w]; with --pad-garbage its tile padding rows hold non-finite / huge values"""
        rows_, w = x.shape
        if not a.pad_garbage:
            return dev(x.reshape(1, 1, rows_, w), dtype)
        junk = torch.tensor([float("nan"), float("inf"), float("-inf"), 3.0e38, -3.0e38])
        full = junk[torch.arange(32 * w) % len(junk)].reshape(32, w)
        full[:rows_] = x.float()
        t = dev(full.to(x.dtype).reshape(1, 1, 32, w), dtype)
        return ttnn.reshape(t, ttnn.Shape([1, 1, rows_, w]), ttnn.Shape([1, 1, 32, w]))

    def pad_rows(x, rows_):
        """the tile padding rows of x (device) as host fp32"""
        return ttnn.get_device_tensors(x)[0].cpu().to_torch_with_padded_shape().float()[..., rows_:, :]

    taps_h = rnd(4, C, scale=0.4).bfloat16()
    dt = rnd(H, scale=0.5).bfloat16().float()
    negA = -torch.exp(rnd(H, scale=0.5))
    onw = (1 + rnd(H * dv, scale=0.1)).bfloat16().float()
    gc = torch.zeros(1, 1, 32, 64)
    gc[0, 0, :, :H] = dt
    gc[0, 0, :, 32 : 32 + H] = negA
    taps = [dev(taps_h[j].reshape(1, 1, 1, C), ttnn.bfloat16) for j in range(4)]
    own = dev(gdp_step.own_taps(taps_h, H).reshape(1, 1, 32, -1), ttnn.bfloat16)
    gc_d = dev(gc, ttnn.float32)
    onw_d = dev(onw.reshape(1, 1, 1, H * dv), ttnn.float32)

    # the composed chain (GDPLayer.mix on the composed layout) on the same inputs
    from models.demos.blackhole.nc95.tt.gdp import GDPLayer
    from models.demos.blackhole.nc95.tt.ops import Ops

    L = GDPLayer.__new__(GDPLayer)
    L.ops, L.H, L.dk, L.dv, L.nh = Ops(mesh), H, dk, dv, nh
    L.nq, L.nk, L.nv, L.C = H * dk, H * nh * dk, H * nh * dv, C
    L.taps = [dev(taps_h[j].float().reshape(1, 1, 1, C), ttnn.float32) for j in range(4)]
    L.negA = dev(negA.reshape(1, 1, 1, H), ttnn.float32)
    L.dt_bias = dev(dt.reshape(1, 1, 1, H), ttnn.float32)
    L.o_norm = onw_d
    L.fused, L._fused_consts = False, (taps, gc_d)
    res = {"heads": H, "runs": []}
    dumps = []
    try:
        for rows in a.rows:
            S_h = rnd(H, dk, dv, scale=0.05)
            win_h = rnd(3, C).bfloat16()
            S_d = dev(S_h.reshape(1, H, dk, dv), ttnn.float32)
            win_d = dev(win_h.reshape(1, 1, 3, C), ttnn.bfloat16)
            verify = rows > 1
            snap_d = dev(torch.zeros(rows, H, dk, dv), ttnn.float32) if verify else None
            hist_d = dev(torch.zeros(1, 1, rows + 3, C), ttnn.bfloat16) if verify else None
            for step in range(a.steps):
                P_h = rnd(rows, C + H * dv).bfloat16()
                db_h = torch.zeros(rows, 64)
                db_h[:, : H + nh * H] = rnd(rows, H + nh * H)
                db_h[:, :H] += a.decay_shift
                db_h[:, H : H + nh * H] += a.beta_shift
                db_h = db_h.bfloat16()
                P_d = dev_rows(P_h, ttnn.bfloat16)
                db_d = dev_rows(db_h, ttnn.bfloat16)
                # composed arm first (from the same state)
                cst = {"S": dev(S_h.transpose(1, 2).reshape(1, H, dv, dk), ttnn.float32),
                       "conv": [dev(win_h[j].float().reshape(1, 1, 1, C), ttnn.float32) for j in range(3)]}
                if verify:
                    L.alloc_verify(cst, rows)
                tc = time.time()
                con = L.mix(dev(P_h.reshape(1, 1, rows, -1), ttnn.bfloat16), dev(db_h.reshape(1, 1, rows, 64), ttnn.bfloat16),
                            cst, verify=verify, chunked=False)
                ttnn.synchronize_device(mesh)
                tc = time.time() - tc
                c_out = host(ttnn.typecast(con, ttnn.bfloat16)).reshape(rows, H * dv)
                c_S = host(cst["S"]).reshape(H, dv, dk).transpose(1, 2)
                t0 = time.time()
                out_d = gdp_step.run(P_d, db_d, win_d, own, gc_d, onw_d, S_d, heads=H, rows=rows, snap=snap_d, hist=hist_d)
                ttnn.synchronize_device(mesh)
                dt_s = time.time() - t0
                ref_out, ref_S, ref_snaps, xc = reference(P_h, db_h, win_h, taps_h, dt, negA, onw, S_h, H, rows)
                got_out = host(out_d).reshape(rows, H * dv)
                got_S = host(S_d).reshape(H, dk, dv)
                got_win = host(win_d).reshape(3, C)
                r = {"rows": rows, "step": step, "s": round(dt_s, 2),
                     "out_pcc": pcc(got_out, ref_out), "out_max": float((got_out - ref_out).abs().max()),
                     "S_pcc": pcc(got_S, ref_S), "S_max": float((got_S - ref_S).abs().max()),
                     "S_rel": float((got_S - ref_S).norm() / ref_S.norm()),
                     "win_exact": bool(torch.equal(got_win, xc[rows : rows + 3])),
                     "c_s": round(tc, 2), "c_out_pcc": pcc(c_out, ref_out), "c_out_max": float((c_out - ref_out).abs().max()),
                     "c_S_rel": float((c_S - ref_S).norm() / ref_S.norm()), "fc_out_pcc": pcc(got_out, c_out),
                     "fc_S_rel": float((got_S - c_S).norm() / ref_S.norm()),
                     "out_pad_zero": bool((pad_rows(out_d, rows) == 0).all())}
                if verify:
                    got_snap = host(snap_d).reshape(rows, H, dk, dv)
                    got_hist = host(hist_d).reshape(rows + 3, C)
                    r["snap_pcc"] = pcc(got_snap, ref_snaps)
                    r["snap_last_equal_S"] = bool(torch.equal(got_snap[-1], got_S))
                    r["hist_exact"] = bool(torch.equal(got_hist, xc))
                print(json.dumps(r), flush=True)
                if a.dump:
                    dumps.append({"P": P_h, "db": db_h, "win": win_h, "taps": taps_h, "dt": dt, "negA": negA, "onw": onw,
                                  "S": S_h.clone(), "got_S": got_S, "c_S": c_S, "got_out": got_out, "H": H, "rows": rows})
                res["runs"].append(r)
                # carry the device state (the reference restarts from it: errors do not compound in the check)
                S_h, win_h = got_S, got_win.bfloat16()
    finally:
        R.close_mesh(mesh)
    if a.dump:
        torch.save(dumps, a.dump)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
