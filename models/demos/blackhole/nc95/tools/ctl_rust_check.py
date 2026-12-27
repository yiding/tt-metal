# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""spec_ctl and samp_ctl in Rust (tt/fused/{spec_ctl,samp_ctl}/kernels/ctl.rs) against the C++ kernels, one device, simulator or card.

Two sets of a decoder's tensors with the same numbers, one for each path. The calls of a speculative step in the server's order, with
made up heads and draws: accept, final, the picks and one pick too many, advance. After each call all tensors have to be the same bits,
also the unused numbers of the tiles. n22_ctl_check and n23_ctl_check with NC95_SAMPLER_RUST=ctl compare with the host's law.

Among the logits are equal ones on both cards, both zeros, infinities and NaN; among the draws rows without any weight, drafts without a
law and tokens that no row can have (grammar's NO_TOKEN); greedy lanes beside sampled ones and alone; the laws at a lane's own place.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so python models/demos/blackhole/nc95/tools/ctl_rust_check.py --cases 4 --out x.json

With TT_METAL_RUST_FLAGS=--wrong the last draft is never accepted, and random numbers and positions are those of the next token: then this has to fail.
"""

import argparse
import json
import os
import time

import numpy as np

LOGITS = np.array([0, 1 << 31, 0x3FC00000, 0x3FC00000, 0xC0000000, 0x40500000, 0xFF800000, 0x7FC00000, 0xFFC00000], np.uint32)
NO_TOKEN = 0xFFFFFFFF
MIXES = (("rec", "t07", "mp0", "rec"), ("greedy", "rec", "greedy", "t07"), ("greedy",) * 4, ("t07", "greedy", "rec", "greedy"))


def halves(x):
    return [float(x & 0xFFFFFF), float(x >> 24)]


def made_pairs(g, cards, rows):
    """what the heads' gathered argmax gives: [cards, 1, rows, 2] fp32"""
    x = np.zeros((cards, 1, rows, 2), np.float32)
    x.view(np.uint32)[..., 0] = g.choice(LOGITS, (cards, 1, rows))
    x[..., 1] = g.integers(0, 1 << 18, (cards, 1, rows))
    return x


def made_rows(g, cards, rows):
    """what head_sample gives: [cards, 1, rows, 16] fp32. A row without any weight now and then, or on one card"""
    x = np.zeros((cards, 1, rows, 16), np.float32)
    for row in range(rows):
        nothing, has = g.random() < 0.15, int(g.integers(cards))  # which card has the draft
        for card in range(cards):
            s = 0 if nothing or g.random() < 0.2 else int(g.integers(1, 1 << int(g.integers(20, 47))))
            w = int(g.integers(0, min(s, 1 << 29) + 1))
            probe = int(g.integers(0, min(s, 1 << 29) + 1)) if card == has else 0
            x[card, 0, row, 1:8] = [float(g.integers(0, 1 << 18)), *halves(s), *halves(w), *halves(probe)]
    return x


def made_laws(g):
    """8 slots of 8 words, some without a law"""
    w = []
    for _ in range(8):
        s = int(g.integers(1, 1 << 40)) if g.random() < 0.9 else 0
        w += [int(g.random() < 0.7), s & 0xFFFFFFFF, s >> 32, int(g.integers(0, min(s, 1 << 29) + 1)), int(g.choice(LOGITS)), 0, 0, 0]
    return w


def made_drafts(g, tokens, k):
    """for each lane (its rows' tokens) k drafts: some of the first are the rows' tokens"""
    out = []
    for lane in tokens:
        n = int(g.integers(0, k + 1))
        out.append([int(lane[i]) if i < n else int(g.choice([NO_TOKEN, int(g.integers(1 << 18))])) for i in range(k)])
    return out


def differ(a, b):
    """names of the tensors that aren't the same bits"""
    return [n for n in a if a[n].shape != b[n].shape or not np.array_equal(a[n], b[n])] + [n for n in b if n not in a]


def forms(lanes, depths):
    """(lanes, drafts, with embeddings, cards, the lane whose place the laws have, or None: of its own)"""
    from models.demos.blackhole.nc95.tt.fused.spec_ctl import fits

    for B in lanes:
        for k in depths:
            if fits(B, k + 1, k) and B * k <= 8:
                yield from ((B, k, True, 2, None), (B, k, False, 2, None), (B, k, True, 1, None))
    if 1 in lanes:
        yield 1, 2, True, 2, 3


class Decoders:
    """decoders' tensors as tt/lanes.py makes them, on all cards of a mesh"""

    def __init__(self, mesh):
        import ttnn

        self.mesh, self.rep = mesh, ttnn.ReplicateTensorToMesh(mesh)

    def _host(self, x, dtype):
        import torch
        import ttnn

        return ttnn.from_torch(torch.tensor(x, dtype=torch.int32), dtype=dtype, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self.rep)

    def dev(self, x):
        """a numpy array as fp32 tiles"""
        import torch
        import ttnn

        return ttnn.from_torch(torch.from_numpy(np.ascontiguousarray(x)), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG, mesh_mapper=self.rep)

    def new(self, B, k, emb, cards, place=None):
        import torch
        import ttnn

        from models.demos.blackhole.nc95.tt.fused.samp_ctl import SampCtl, SharedLaws
        from models.demos.blackhole.nc95.tt.fused.spec_ctl import Ctl

        tile, rows = (lambda n: self.dev(np.zeros((1, 1, n, 1), np.float32))), k + 1
        pos = lambda: ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.int32, device=self.mesh, mesh_mapper=self.rep)  # noqa: E731
        first = [[pos() for _ in range(rows)] for _ in range(B)]
        vp = dict(vpos_f=[tile(rows) for _ in range(B)], vpos_i=first) if emb else {}
        c = Ctl(self.mesh, B, rows, k, [p[0] for p in first], [tile(B * rows) for _ in range(B)], [tile(1) for _ in range(B)], [pos() for _ in range(B)], **vp)
        laws = {} if place is None else dict(laws=SharedLaws(self.mesh, 64, cards, 4, k), lane=place)
        return c, SampCtl(c, 64, cards, **laws)

    def set(self, c, s, positions, drafts, params, laws):
        import ttnn

        from models.demos.blackhole.nc95.tt.fused.samp_ctl import words_tensor

        for l, at in enumerate(positions):
            ttnn.copy_host_to_device_tensor(self._host([at], ttnn.int32), c.p_i[l])
        c.set_drafts(drafts)
        s.set_params(params)
        ttnn.copy_host_to_device_tensor(self._host(words_tensor(laws, 64).tolist(), ttnn.uint32), s.qbuf)

    def seen(self, c, s):
        """all numbers of all tensors as bits, one card's after the other's"""
        import torch
        import ttnn

        t = {"drafts": c.drafts, "accepted": c.abuf, "record": c.rec, "laws": s.qbuf, "params": s.sp}
        t |= {f"{n} {l}": x[l] for l in range(c.B) for n, x in (("position", c.p_i), ("chosen", c.onehot), ("chain", c.cpos_i), ("chain tile", c.cpos_f))}
        if c.emb:
            t |= {"draft ids": c.idx_d, "chain ids": c.idx_c, "verify ids": c.idx_v} | {f"next tile {l}": x for l, x in enumerate(c.vpos_f)}
            t |= {f"next {l} {r}": x for l, v in enumerate(c.vpos_i) for r, x in enumerate(v)}
        whole = ttnn.Shape([1, 1, 32, 32])
        out = {}
        for n, x in t.items():
            x = torch.stack([ttnn.to_torch(d) for d in ttnn.get_device_tensors(ttnn.reshape(x, whole, whole) if x.layout == ttnn.TILE_LAYOUT else x)]).contiguous()
            out[n] = (x.view(torch.int32) if x.dtype == torch.float32 else x).long().numpy() & 0xFFFFFFFF
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lanes", type=int, nargs="*", default=[1, 2, 3, 4])
    ap.add_argument("--depths", type=int, nargs="*", default=[2, 3])
    ap.add_argument("--cases", type=int, default=8, help="speculative steps for each form")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import torch

    from models.demos.blackhole.nc95.tools.i3_check import PARAMS
    from models.demos.blackhole.nc95.tt import runtime as R
    from models.demos.blackhole.nc95.tt.fused import sampler_rust
    from models.demos.blackhole.nc95.tt.model import NC95Device

    mesh = R.open_mesh(1)
    res, t0 = {"args": vars(a), "ok": False, "calls": 0, "accepted": [0] * 4, "bad": []}, time.time()
    of = Decoders(mesh)

    try:
        for B, k, emb, cards, place in forms(a.lanes, a.depths):
            g = np.random.default_rng([a.seed, B, k, emb, cards, place or 0])
            both, rows, before = {n: of.new(B, k, emb, cards, place) for n in ("cpp", "rust")}, k + 1, len(res["bad"])
            for case in range(a.cases):
                mix = MIXES[case % len(MIXES)][:B]
                head = made_pairs(g, cards, B * rows)
                tokens = NC95Device.pick_top1(torch.from_numpy(np.nan_to_num(head, nan=0.0))).view(B, rows).tolist()
                drafts, laws, at = made_drafts(g, tokens, k), made_laws(g), [int(g.integers(0, 1 << 20)) for _ in range(B)]
                for c, s in both.values():
                    of.set(c, s, at, drafts, [PARAMS[n] for n in mix], laws)
                head, drawn, rest = of.dev(head), of.dev(made_rows(g, cards, B * rows)), of.dev(made_rows(g, cards, B))
                calls = [("accept", lambda c, s: c.accept(head)), ("sampled accept", lambda c, s: s.accept(drawn)), ("final", lambda c, s: s.final(drawn, rest))]
                for n in range(k + 1):
                    pair, row = of.dev(made_pairs(g, cards, B)), of.dev(made_rows(g, cards, B))
                    calls += [(f"pick {n}", lambda c, s, x=pair, n=n: c.pick(x, bump=n > 0)), (f"sampled pick {n}", lambda c, s, x=pair, y=row: s.pick(y, x))]
                if emb:
                    calls.append(("advance", lambda c, s: c.advance(head)))
                for name, call in calls:
                    got = {}
                    for who, switch in (("cpp", "0"), ("rust", "ctl")):
                        os.environ[sampler_rust.SWITCH] = switch
                        call(*both[who])
                        got[who] = of.seen(*both[who])
                    res["calls"] += 1
                    if name == "sampled accept":
                        for l in range(B):
                            res["accepted"][int(got["cpp"]["accepted"].reshape(-1)[l])] += 1
                    if bad := differ(got["cpp"], got["rust"]):
                        res["bad"].append({"form": [B, k, emb, cards, place], "case": case, "mix": mix, "call": name, "tensors": bad})
                        print("BAD", res["bad"][-1], flush=True)
                        break  # what comes after it starts from other numbers
                else:
                    continue
                break
            print("form", [B, k, emb, cards, place], res["calls"], "calls", len(res["bad"]) - before, "bad", f"{time.time() - t0:.0f}s", flush=True)
        ran = sampler_rust.RAN["ctl"]
        res["ok"] = not res["bad"] and res["calls"] > 0 and ran == {"rust": res["calls"], "cpp": res["calls"], "cpp_because": {}}
    finally:
        R.close_mesh(mesh)
        res["ran"] = sampler_rust.RAN
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "OK" if res["ok"] else "FAIL", res["calls"], "calls", len(res["bad"]), "bad, accepted", res["accepted"], flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
