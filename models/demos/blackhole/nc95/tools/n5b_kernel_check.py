# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N5b kernel check (simulator or card): dsa_select.score and .gather against torch, and (card only) the top-k.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/n5b_kernel_check.py \
        --smax 2048 --sp 2048 --rows 1 4 --out x.json
"""

import argparse
import json
import sys

import torch

from models.demos.blackhole.nc95.tt import runtime as R


def ref_scores(qi, wts, ik, pos, Sp):
    """fp32 reference: sum_h relu(q_h . k) w_h; -inf past the row position (bf16-rounded inputs as on device)."""
    Rr = qi.shape[0]
    q = qi.float().view(Rr, 4, 128)
    k = ik.float()[:Sp]
    raw = torch.einsum("rhd,sd->rhs", q, k)
    s = (raw.relu() * wts.float().view(Rr, 4, 1)).sum(1)  # fp32, heads in order
    kp = torch.arange(Sp).view(1, Sp)
    return torch.where(kp <= torch.tensor(pos).view(Rr, 1), s, torch.tensor(float("-inf")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smax", type=int, default=2048)
    ap.add_argument("--sp", type=int, nargs="+", default=[2048])
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--topk", action="store_true", help="also run topk_large_indices (card only)")
    ap.add_argument("--cores", type=int, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mesh = R.open_mesh(a.tp)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import dsa_select as DS

    g = torch.Generator().manual_seed(0)
    res = []
    try:
        ik = (torch.randn(a.smax, 128, generator=g)).bfloat16()
        Kc = torch.randn(a.smax, 256, generator=g).bfloat16()
        Vc = torch.randn(a.smax, 256, generator=g).bfloat16()
        up = lambda x, dt, lay=ttnn.TILE_LAYOUT: R.upload(mesh, x, dtype=dt, layout=lay)  # noqa: E731
        ik_d, k_d, v_d = (up(x.view(1, 1, a.smax, -1), ttnn.bfloat16) for x in (ik, Kc, Vc))
        for Sp in a.sp:
            for Rr in a.rows:
                qi = (torch.randn(Rr, 512, generator=g) * 0.2).bfloat16()
                wts = torch.randn(Rr, 4, generator=g) * 0.05
                pos = [min(Sp - 1, Sp - 40 + 7 * r) for r in range(Rr)]
                if Rr > 1:
                    pos[0] = 1500  # a row with fewer than 2048 causal keys
                pos_f = torch.tensor(pos, dtype=torch.float32).view(1, 1, Rr, 1)
                sc_d, bnd_d = DS.score(up(qi.view(1, 1, Rr, 512), ttnn.bfloat16), up(wts.view(1, 1, Rr, 4), ttnn.float32),
                                       ik_d, up(pos_f, ttnn.float32), Sp, cores=a.cores)
                scw = ttnn.to_torch(ttnn.get_device_tensors(sc_d)[0]).float().view(Rr, -1)
                Wd = scw.shape[-1]
                sc = scw[:, :Sp]
                bnd = int(ttnn.to_torch(ttnn.get_device_tensors(bnd_d)[0]).view(-1)[0])
                ref = ref_scores(qi, wts, ik, pos, Sp)
                # the composed device chain (dsa.py attend's indexer ops) on the same inputs
                ck = R.compute_configs(mesh)["hifi4"]
                qih = up(qi.view(1, Rr, 4, 128).permute(0, 2, 1, 3).contiguous(), ttnn.bfloat16)
                isc = ttnn.matmul(qih, ttnn.slice(ik_d, [0, 0, 0, 0], [1, 1, Sp, 128]), transpose_b=True,
                                  dtype=ttnn.float32, compute_kernel_config=ck)
                wh = up(wts.view(1, Rr, 4, 1).permute(0, 2, 1, 3).contiguous(), ttnn.float32)
                isc = ttnn.sum(ttnn.multiply(ttnn.relu(isc), wh), dim=1, keepdim=True, compute_kernel_config=ck)
                comp = ttnn.to_torch(ttnn.get_device_tensors(isc)[0]).float().view(Rr, Sp)
                comp = torch.where(torch.isinf(ref), ref, comp)
                q = DS.BOUND_Q
                live_b = min(Sp, max(2048, (max(pos) + q) // q * q))
                bound = Wd if DS.FIXED_W else live_b
                ref_b = ref.bfloat16().float()
                live = (torch.arange(Sp).view(1, Sp) < live_b).expand(Rr, Sp)
                fill_ok = bool(torch.isneginf(scw[:, live_b:]).all()) if Wd > live_b else True
                eq = (sc[live] == ref_b[live]) | (torch.isinf(sc[live]) & torch.isinf(ref_b[live]))
                fin = torch.isfinite(ref[live])
                err = (sc[live][fin] - ref[live][fin]).abs().max().item()
                item = {"Sp": Sp, "rows": Rr, "pos": pos, "bound": bnd, "bound_ref": bound, "width": Wd, "fill_ok": fill_ok,
                        "bf16_equal_frac": eq.float().mean().item(), "max_abs_vs_fp32": err,
                        "ninf_ok": bool(torch.equal(torch.isinf(sc[live]), torch.isinf(ref[live]))),
                        "bf16_equal_composed_frac": ((sc[live] == comp.bfloat16().float()[live]) | torch.isinf(sc[live])).float().mean().item(),
                        "composed_bf16_equal_fp32_frac": ((comp.bfloat16().float()[live] == ref_b[live]) | torch.isinf(ref_b[live])).float().mean().item()}
                # gather with a synthetic selection (top-k by the reference, or the device top-k on the card)
                if a.topk:
                    idx_d = DS.topk(sc_d, bnd_d)
                    idx = ttnn.to_torch(ttnn.get_device_tensors(idx_d)[0]).view(Rr, -1).long()
                else:
                    idx = torch.full((Rr, 2048), -1, dtype=torch.long)
                    for r in range(Rr):
                        s = ref[r, : pos[r] + 1]
                        o = sorted(range(s.numel()), key=lambda i: (-float(s[i]), i))[:2048]
                        idx[r, : len(o)] = torch.tensor(o)
                    idx_d = up(idx.to(torch.int64).view(1, 1, Rr, 2048) & 0xFFFFFFFF, ttnn.uint32, ttnn.ROW_MAJOR_LAYOUT)
                kg_d, vg_d, m_d = DS.gather(idx_d, k_d, v_d, cores=a.cores)
                kg = ttnn.to_torch(ttnn.get_device_tensors(kg_d)[0]).view(Rr, 2048, 256)
                vg = ttnn.to_torch(ttnn.get_device_tensors(vg_d)[0]).view(Rr, 2048, 256)
                mk = ttnn.to_torch(ttnn.get_device_tensors(m_d)[0]).float().view(Rr, 2048)
                sent = (idx == 0xFFFFFFFF) | (idx < 0)
                src = torch.where(sent, 0, idx)
                kg_ok = all(torch.equal(kg[r], Kc[src[r]]) for r in range(Rr))
                vg_ok = all(torch.equal(vg[r], Vc[src[r]]) for r in range(Rr))
                m_ok = torch.equal(mk, torch.where(sent, float("-inf"), 0.0))
                item.update({"gather_k_ok": kg_ok, "gather_v_ok": vg_ok, "mask_ok": bool(m_ok), "sentinels": int(sent.sum())})
                if a.topk:
                    sets = []
                    for r in range(Rr):
                        s = ref[r, : pos[r] + 1]
                        o = set(sorted(range(s.numel()), key=lambda i: (-float(s[i]), i))[:2048])
                        dev = set(int(x) for x in idx[r] if int(x) != 0xFFFFFFFF)
                        sets.append(len(o - dev))
                    item["topk_missing_vs_fp32_exact"] = sets
                print(json.dumps(item), flush=True)
                res.append(item)
    finally:
        json.dump(res, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
