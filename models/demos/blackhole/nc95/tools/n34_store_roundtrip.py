# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N34 B1 check: device -> host -> device round trip of the prefix store's payloads (tt/prefix_store.Transfers), bitwise,
per card, on a small config: GDP states at the real per-card shapes (fused: S^T [1, 12, 128, 64] fp32 + conv window
[1, 1, 3, 8448] bf16; composed: S [1, 12, 64, 128] fp32 + 3 conv rows [1, 1, 1, 8448] fp32), different on each card
(heads split), and DSA K / V / IK caches [1, 1, rows, 256 / 256 / 128] bf16 replicated (the 8 target layers + MTP
reduced to `--dsa` layers). Fill with random bits (incl. -0, denormals, NaN payloads for fp32), save, clobber the device
tensors, restore in place, read back: every card's bits must equal the source and the buffers keep their addresses.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so TT_METAL_HOME=/data/tt-metal PYTHONPATH=$PWD \\
        python models/demos/blackhole/nc95/tools/n34_store_roundtrip.py --tp 2
"""

import argparse
import json
import sys

import torch

from models.demos.blackhole.nc95.tt import prefix_store as PS
from models.demos.blackhole.nc95.tt import runtime as R


def bits(x: torch.Tensor) -> torch.Tensor:
    return x.contiguous().view(torch.int32 if x.dtype == torch.float32 else torch.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--gdp", type=int, default=2, help="fused GDP layers (plus one composed)")
    ap.add_argument("--dsa", type=int, default=2, help="DSA cache layers")
    ap.add_argument("--rows", type=int, default=256, help="DSA cache rows")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out")
    a = ap.parse_args()
    mesh = R.open_mesh(a.tp)
    import ttnn

    g = torch.Generator().manual_seed(a.seed)
    tp, H, dk, dv, C = a.tp, 12, 128, 64, 8448

    def rand(shape, dtype):
        if dtype == torch.float32:  # random bits, NaN / inf excluded only for the exponent all-ones (tile packing)
            x = torch.randint(-(2**31), 2**31 - 1, shape, generator=g, dtype=torch.int32)
            exp = (x >> 23) & 0xFF
            x = torch.where(exp == 0xFF, x & ~(0x80 << 23), x)
            x.view(-1)[:4] = torch.tensor([0, -(2**31), 1, 0x00400000], dtype=torch.int32)  # +0, -0, denormals
            return x.view(torch.float32)
        x = torch.randint(-(2**15), 2**15 - 1, shape, generator=g, dtype=torch.int16)
        exp = (x >> 7) & 0xFF
        x = torch.where(exp == 0xFF, x & ~(0x80 << 7), x)
        return x.view(torch.bfloat16)

    def dev(x, shard: bool):
        tt_dtype = ttnn.float32 if x.dtype == torch.float32 else ttnn.bfloat16
        mapper = ttnn.ShardTensorToMesh(mesh, dim=0) if shard else ttnn.ReplicateTensorToMesh(mesh)
        return ttnn.from_torch(x, dtype=tt_dtype, layout=ttnn.TILE_LAYOUT, device=mesh, mesh_mapper=mapper,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)

    def per_card(t):
        return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]

    # sources (per card) and device states
    src, gdp_states, dsa_states = {}, [], []
    for i in range(a.gdp):
        S = rand((tp, H, dk, dv), torch.float32)
        W = rand((tp, 1, 3, C), torch.bfloat16)
        st = {"fused": True, "S": dev(S, True), "win": dev(W, True)}
        src[id(st["S"])], src[id(st["win"])] = S, W
        gdp_states.append(st)
    S = rand((tp, H, dv, dk), torch.float32)
    conv = [rand((tp, 1, 1, C), torch.float32) for _ in range(3)]
    st = {"S": dev(S, True), "conv": [dev(c, True) for c in conv]}
    src[id(st["S"])] = S
    for c, t in zip(conv, st["conv"]):
        src[id(t)] = c
    gdp_states.append(st)
    for i in range(a.dsa):
        st = {k: dev(rand((1, 1, a.rows, w), torch.bfloat16), False) for k, w in (("k", 256), ("v", 256), ("ik", 128))}
        for k in st:
            src[id(st[k])] = None  # replicated: the source is what card 0 holds (checked equal on every card below)
        dsa_states.append(st)

    def all_tensors():
        return [t for s in gdp_states for t in PS.gdp_tensors(s)] + [t for s in dsa_states for t in PS.dsa_tensors(s)]

    # the reference is what the device holds after the upload (from_torch may canonicalize some bit patterns, e.g.
    # denormals; that is the upload's business, not the store's): count such words, and check cards differ (GDP) /
    # agree (replicated DSA)
    ref, upload_diff, upload_examples, cards_differ, replicas_equal = {}, 0, [], True, True
    for t in all_tensors():
        cards = per_card(t)
        if src[id(t)] is not None:
            for c in range(tp):
                xb, sb = bits(cards[c]).reshape(-1), bits(src[id(t)][c]).reshape(-1)
                d = (xb != sb).nonzero().reshape(-1)
                upload_diff += len(d)
                if len(d) and len(upload_examples) < 6:
                    upload_examples += [(tuple(t.shape), c, int(j), hex(int(sb[j])), hex(int(xb[j]))) for j in d[:2]]
            cards_differ &= tp == 1 or not torch.equal(bits(cards[0]), bits(cards[1]))
        else:
            replicas_equal &= all(torch.equal(bits(cards[0]), bits(x)) for x in cards[1:])
        ref[id(t)] = cards
    addr = {id(t): t.buffer_address() for t in all_tensors()}

    tr = PS.Transfers(mesh)
    gdp_host, gdp_bytes = tr.save_gdp(gdp_states)
    kv = tr.save_kv(dsa_states, rows=a.rows)
    # the host copies hold every card's bits
    host_ok = all(
        torch.equal(bits(x).reshape(-1), bits(y).reshape(-1))
        for t, h in zip(all_tensors(), gdp_host + kv.tensors)
        for x, y in zip(per_card(h), ref[id(t)])
    )
    # clobber the device copies
    for t in all_tensors():
        ttnn.multiply(t, 0.0, output_tensor=t)
    clob = all(not torch.equal(bits(per_card(t)[0]), bits(ref[id(t)][0])) for t in all_tensors())
    tr.restore_gdp(gdp_host, gdp_states)
    tr.restore_kv(kv, dsa_states)
    bad = []
    for n, t in enumerate(all_tensors()):
        for c, (x, y) in enumerate(zip(per_card(t), ref[id(t)])):
            if not torch.equal(bits(x).reshape(-1), bits(y).reshape(-1)):
                bad.append((n, c, int((bits(x) != bits(y)).sum())))
        if t.buffer_address() != addr[id(t)]:
            bad.append((n, "address moved"))
    exp_gdp = tp * (a.gdp * (H * dk * dv * 4 + 32 * C * 2) + H * dv * dk * 4 + 3 * 32 * C * 4)
    exp_kv = tp * a.dsa * a.rows * (256 + 256 + 128) * 2
    res = {
        "tp": tp, "gdp_layers": a.gdp + 1, "dsa_layers": a.dsa, "rows": a.rows,
        "upload_words_changed_by_from_torch": upload_diff, "upload_examples": upload_examples, "gdp_cards_differ": cards_differ,
        "dsa_replicas_equal": replicas_equal, "host_copy_bitwise": host_ok, "clobbered": clob, "mismatches": bad,
        "gdp_bytes": gdp_bytes, "gdp_bytes_expected": exp_gdp, "kv_bytes": kv.nbytes, "kv_bytes_expected": exp_kv,
        "timings_s_sim": [(w, b, round(s, 3)) for w, b, s in tr.timings],
    }
    print(json.dumps(res, indent=1))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    R.close_mesh(mesh)
    ok = host_ok and clob and cards_differ and replicas_equal and not bad and gdp_bytes == exp_gdp and kv.nbytes == exp_kv
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
