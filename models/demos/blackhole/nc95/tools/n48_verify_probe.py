# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N48 NC95_PREFIX_VERIFY probe (simulator x2): the row-path checks compare live rows only, and catch real faults.

Two lanes of DSA states (packed kvp ROW_MAJOR + ik TILE + small k / v), cache rows past the image differing per card
(random bits, NaN patterns included), the staging pair filled with different garbage per card before every case:

  save          a 700-row save passes (slack and tile padding rows 700..703 differ per card and are ignored)
  lanes         lane 1 holds other data: lane 0's save equals lane 0's rows on both cards, not lane 1's
  kv_mid        one live kvp row (state 1, row 300) changed on card 1 only -> fails, names kv / state 1 / row 300 / card 1
  ik_last       the last live ik row (state 0, row 699) changed on card 1 only -> fails, names ik / state 0 / 699 / 1
  small         a small K row (state 0, row 50) on card 1 only -> fails (small)
  shared        a save with base (image, 672): the shared chunks are checked (save_shared) and pass
  shared_card   row 400 (a shared chunk) changed on card 1 only -> save_shared fails, names row 400 / card 1
  shared_host   row 100 changed on both cards (the shared host chunk is stale) -> host check fails, names row 100
  restore       the 700-row image into lane 1 (garbage-filled caches and staging): rows [0, 700) equal the saved rows
                on both cards, small rows too; the restore check passes

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so TT_METAL_DISABLE_SFPLOADMACRO=1 python .../n48_verify_probe.py --out p.json
"""

import argparse
import json
import time
import traceback

import torch

from models.demos.blackhole.nc95.tt import prefix_store as PS
from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-ctx", type=int, default=1024)
    ap.add_argument("--chunk", type=int, default=256)
    ap.add_argument("--rows", type=int, default=700)
    a = ap.parse_args()
    PS.VERIFY = True
    out = {"args": vars(a), "checks": {}}
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import kv_rows as K

    S, C, ROWS, NS, W, SW = a.max_ctx, a.chunk, a.rows, 2, 512, 64
    ND = mesh.get_num_devices()
    DRAM = ttnn.DRAM_MEMORY_CONFIG
    g = torch.Generator().manual_seed(4848)
    nan_bits = torch.tensor([0x7FC0, 0x7FC1, 0xFFC0, 0x7F81, 0xFFFF, 0x7FFF], dtype=torch.int32).to(torch.int16)

    def garbage(*shape):
        """random bf16 bits, NaN patterns sprinkled in"""
        x = torch.randint(-(2**15), 2**15, shape, generator=g, dtype=torch.int32).to(torch.int16)
        m = torch.rand(shape, generator=g) < 0.05
        x[m] = nan_bits[torch.randint(0, len(nan_bits), (int(m.sum()),), generator=g)]
        return x.view(torch.bfloat16)

    def per_card(xs, layout):
        """a mesh tensor whose card c holds xs[c] ([1, 1, R, W] each)"""
        return ttnn.from_torch(torch.cat(xs, 0), dtype=ttnn.bfloat16, layout=layout, device=mesh, memory_config=DRAM,
                               mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0))

    def cards(t):
        return [ttnn.to_torch(d) for d in ttnn.get_device_tensors(t)]

    def bits(x):
        return x.contiguous().view(torch.int16)

    LAYOUT = {"kvp": ttnn.ROW_MAJOR_LAYOUT, "ik": ttnn.TILE_LAYOUT, "k": ttnn.TILE_LAYOUT, "v": ttnn.TILE_LAYOUT}
    WIDTH = {"kvp": W, "ik": 128, "k": SW, "v": SW}
    SROWS = {"kvp": S, "ik": S, "k": min(S, 2048), "v": min(S, 2048)}

    def make_lane():
        """host data per card: rows below ROWS32 equal on every card (the live rows + tile pad are made equal too,
        except the pad rows ROWS..ROWS32, which differ: they are not live), rows past them differ per card"""
        st, data = [], []
        for _ in range(NS):
            d = {}
            for nm in LAYOUT:
                live = garbage(1, 1, ROWS, WIDTH[nm])
                d[nm] = [torch.cat([live, garbage(1, 1, SROWS[nm] - ROWS, WIDTH[nm])], -2) for _ in range(ND)]
            data.append(d)
            st.append({})
            for nm in LAYOUT:
                set_cards(st, data, len(st) - 1, nm, fresh=True)
        return st, data

    def set_cards(st, data, j, nm, fresh=False):
        """upload data[j][nm] (card c: data[j][nm][c]); the reference becomes the bits read back (the host tilize of
        from_torch flushes denormals and turns NaN payloads into inf: the cards hold what the readback shows)"""
        if not fresh:
            ttnn.deallocate(st[j][nm])
        st[j][nm] = per_card(data[j][nm], LAYOUT[nm])
        data[j][nm] = [x.contiguous() for x in cards(st[j][nm])]

    sg = PS.RowStaging.__new__(PS.RowStaging)
    sg.n, sg.chunk, sg.width = NS, C, W
    sg.pairs = []

    def regarbage_staging():
        for p in sg.pairs:
            ttnn.deallocate(p.kv)
            ttnn.deallocate(p.ik)
        sg.pairs = [K.Pair(per_card([garbage(1, 1, NS * C, W) for _ in range(ND)], ttnn.ROW_MAJOR_LAYOUT),
                           per_card([garbage(1, 1, NS * C, 128) for _ in range(ND)], ttnn.TILE_LAYOUT)) for _ in range(2)]

    T = PS.Transfers(mesh, staging=sg)

    def check(name, fn):
        t0 = time.time()
        try:
            r = fn()
            ok = bool(r.pop("ok"))
            out["checks"][name] = {"ok": ok, **r, "s": round(time.time() - t0, 2)}
        except Exception as e:  # noqa: BLE001 (a probe: record and go on)
            out["checks"][name] = {"ok": False, "error": repr(e)[:600], "tb": traceback.format_exc()[-1500:]}
        print(name, json.dumps(out["checks"][name])[:900], flush=True)

    def expect_fail(fn, want):
        """fn must raise the VERIFY error; the last record must hold every key: value of `want`"""
        n0 = len(T.verify)
        try:
            fn()
        except RuntimeError as e:
            if "NC95_PREFIX_VERIFY failed" not in str(e):
                raise
            rec = T.verify[-1]
            miss = {k: v for k, v in want.items() if rec.get(k) != v}
            return {"ok": len(T.verify) > n0 and not miss, "record": rec, "mismatch": miss}
        return {"ok": False, "why": "no VERIFY failure", "records": T.verify[n0:]}

    lanes = [make_lane() for _ in range(2)]
    st0, d0 = lanes[0]
    st1, d1 = lanes[1]
    # the premise: the live rows are equal on every card, rows past them differ, NaN patterns among them (kvp keeps
    # NaN payloads: ROW_MAJOR upload; TILE upload turns them into inf)
    up = all(torch.equal(bits(d[j][nm][c][0, 0, :ROWS]), bits(d[j][nm][0][0, 0, :ROWS]))
             and not torch.equal(bits(d[j][nm][c][0, 0, ROWS:]), bits(d[j][nm][0][0, 0, ROWS:]))
             for d in (d0, d1) for j in range(NS) for nm in LAYOUT for c in range(1, ND))
    nans = int(torch.isnan(d0[0]["kvp"][0][0, 0, ROWS:].float()).sum())
    out["checks"]["premise"] = {"ok": up and nans > 0, "kvp_nan_rows_past_live": nans}
    print("premise", out["checks"]["premise"], flush=True)
    up = out["checks"]["premise"]["ok"]
    img = {}

    def save():
        regarbage_staging()
        img["a"] = T.save_kv(st0, ROWS)
        recs = [r for r in T.verify if r["what"] in ("save", "small")]
        return {"ok": all(r["ok"] for r in recs) and len(recs) == len(PS.chunk_spans(ROWS, C)) + 1,
                "records": len(recs), "chunks": len(img["a"].tensors.chunks)}

    def lanes_check():
        # lane 0's saved rows: equal lane 0's live rows, and differ from lane 1's (other data)
        why = []
        for i, (hk, hi, lo, n) in enumerate(img["a"].tensors.chunks):
            v = min(n, ROWS - lo)
            for j in range(NS):
                for nm, h in (("kvp", hk), ("ik", hi)):
                    got = bits(ttnn.to_torch(h)[0, 0, j * C : j * C + v])
                    if not torch.equal(got, bits(d0[j][nm][0][0, 0, lo : lo + v])):
                        why.append(f"{nm} s{j} chunk{i} != lane 0")
                    if torch.equal(got, bits(d1[j][nm][0][0, 0, lo : lo + v])):
                        why.append(f"{nm} s{j} chunk{i} == lane 1")
        src_ok = all(r.get("kv_source_equal") and r.get("ik_source_equal") for r in T.verify if r["what"] == "save")
        return {"ok": not why and src_ok, "why": why[:6], "source_equal_all_saves": src_ok}

    def flip(j, nm, row, cs):
        """change one live row of state j's `nm` on cards `cs` (host data + device)"""
        new = garbage(WIDTH[nm])  # the same new row on every card in cs
        for c in cs:
            x = d0[j][nm][c].clone()
            x[0, 0, row] = new
            d0[j][nm][c] = x
        set_cards(st0, d0, j, nm)

    def restore_cards(j, nm, keep):
        d0[j][nm] = keep
        set_cards(st0, d0, j, nm)

    def control(j, nm, row, want):
        keep = list(d0[j][nm])
        flip(j, nm, row, [1])
        regarbage_staging()
        try:
            return expect_fail(lambda: T.save_kv(st0, ROWS), want)
        finally:
            restore_cards(j, nm, keep)

    def shared():
        regarbage_staging()
        n0 = len(T.verify)
        im = T.save_kv(st0, ROWS, base=(img["a"], ROWS // 32 * 32))
        recs = T.verify[n0:]
        sh = [r for r in recs if r["what"] == "save_shared"]
        nsh = T.shared[-1][0]
        return {"ok": all(r["ok"] for r in recs) and nsh >= 1 and len(sh) == nsh, "shared_chunks": nsh,
                "save_shared_records": len(sh), "chunks": len(im.tensors.chunks)}

    def shared_card():
        keep = list(d0[1]["kvp"])
        flip(1, "kvp", 400, [1])
        regarbage_staging()
        try:
            return expect_fail(lambda: T.save_kv(st0, ROWS, base=(img["a"], ROWS // 32 * 32)),
                               {"what": "save_shared", "kv_first_diff": {"state": 1, "row": 400, "card": 1, "vs_card": 0}})
        finally:
            restore_cards(1, "kvp", keep)

    def shared_host():
        keep = list(d0[0]["ik"])
        flip(0, "ik", 100, list(range(ND)))
        regarbage_staging()
        try:
            return expect_fail(lambda: T.save_kv(st0, ROWS, base=(img["a"], ROWS // 32 * 32)),
                               {"what": "save_shared", "ik_replicas_equal": True,
                                "ik_host_first_diff": {"state": 0, "row": 100, "card": 0}})
        finally:
            restore_cards(0, "ik", keep)

    def restore():
        regarbage_staging()
        n0 = len(T.verify)
        T.restore_kv(img["a"], st1)
        recs = T.verify[n0:]
        why = []
        for j in range(NS):
            for nm in LAYOUT:
                for c, x in enumerate(cards(st1[j][nm])):
                    if not torch.equal(bits(x[0, 0, :ROWS]), bits(d0[j][nm][0][0, 0, :ROWS])):
                        r = (bits(x[0, 0, :ROWS]) != bits(d0[j][nm][0][0, 0, :ROWS])).any(-1).nonzero().flatten()
                        why.append(f"{nm} s{j} card{c} rows {r[:4].tolist()} n={len(r)}")
        return {"ok": not why and recs and all(r["ok"] for r in recs), "why": why[:8],
                "restore_records": len(recs)}

    try:
        if up:
            check("save", save)
            if out["checks"]["save"]["ok"]:
                check("lanes", lanes_check)
                check("kv_mid", lambda: control(1, "kvp", 300, {"what": "save", "kv_first_diff": {"state": 1, "row": 300, "card": 1, "vs_card": 0}}))
                check("ik_last", lambda: control(0, "ik", ROWS - 1, {"what": "save", "ik_first_diff": {"state": 0, "row": ROWS - 1, "card": 1, "vs_card": 0}}))
                check("small", lambda: control(0, "k", 50, {"what": "small", "k0": False, "v0": True}))
                check("shared", shared)
                check("shared_card", shared_card)
                check("shared_host", shared_host)
                check("restore", restore)
    finally:
        out["ok"] = all(c["ok"] for c in out["checks"].values())
        out["timings"] = [list(t) for t in T.timings]
        json.dump(out, open(a.out, "w"), indent=1, default=str)
        R.close_mesh(mesh)
    print("ALL OK" if out["ok"] else "FAIL", flush=True)
    raise SystemExit(0 if out["ok"] else 1)


if __name__ == "__main__":
    main()
