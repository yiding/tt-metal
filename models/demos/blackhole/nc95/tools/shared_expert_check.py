# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The MoE layer's shared expert as one program (tt/fused/shared_expert) against float64, on one card.

    python models/demos/blackhole/nc95/tools/rs_run.py models/demos/blackhole/nc95/tools/shared_expert_check.py --out x.json [--real captured.pt]

right   1 to 16 rows: each row's error (`judge`). The rows are x of the model with its own weights, if --real has them, and always made-up ones, some of them so large that the tanh is flat
alone   a row's bits are the same with any number of other rows, in any order of them, and beside rows 100 times as large
again   the same bits from 10 calls and from replays of a recording
In each call x's unused rows and all free L1 are NaN, and the output's unused rows have to be 0 in all bits.

--real: torch.save of dict(x=[layers, 2 cards, rows, 3072], w={layer: [[2, 3072, 2048], [2, 2048, 3072]]}), x in bf16, the weights as the cards have them."""

import argparse
import json
import sys

import torch

K, H, N = 3072, 2048, 3072
ROWS = 16
# A row's relative error (norm), and how far its size is off. On the cards: 0.0017 to 0.0027, and 2e-4. ttnn's matmuls with relu2 in between: 0.0036
LIMIT, SCALE = 0.004, 1e-3


def exact(x, w1, w2):
    return torch.relu(16 * torch.tanh(x.double() @ w1.double() / 16)).square() @ w2.double()


def judge(y, want):
    """(the largest relative error of a row, how far the size of all rows is off, good)"""
    d, e = y.double() - want, want.norm(dim=-1)
    worst, scale = float((d.norm(dim=-1) / e).max()), float((y.double() * want).sum() / want.square().sum() - 1)
    return worst, scale, bool(torch.isfinite(y).all()) and worst <= LIMIT and abs(scale) <= SCALE


def made_up(seed=0):
    """x [ROWS, K] and both weights. Row r's first product has a deviation of about 1 to 16"""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(ROWS, K, generator=g) * torch.logspace(0, 4, ROWS, base=2)[torch.randperm(ROWS, generator=g)][:, None]
    return x.bfloat16(), torch.randn(K, H, generator=g) / K**0.5, torch.randn(H, N, generator=g) * 0.02


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--real")
    a = ap.parse_args()
    import ttnn

    from models.demos.blackhole.nc95.tools.capture import capture
    from models.demos.blackhole.nc95.tt import dsmm
    from models.demos.blackhole.nc95.tt import runtime as R
    from models.demos.blackhole.nc95.tt.fused import shared_expert

    nan, plans = float("nan"), [dsmm.PLANS[K, H, "bf8"], dsmm.PLANS[H, N, "bf8"]]
    mesh, bad, res = R.open_mesh(1, trace_region_size=16 << 20), [], dict(args=vars(a), right=[])
    size = mesh.compute_with_storage_grid_size()
    bits = lambda v: v.contiguous().view(torch.int32)  # noqa: E731

    def say(name, ok, more=""):
        print("ok   " if ok else "WRONG", name, more, flush=True)
        if not ok:
            bad.append(name)

    def up(x, dtype, **more):
        return ttnn.from_torch(x.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=mesh, **{"memory_config": ttnn.DRAM_MEMORY_CONFIG, **more})

    def dirty():
        """NaN in the L1 that no tensor has"""
        ts = [up(torch.full((1, 1, 32 * int(size.x) * int(size.y) * 8, 256), nan), ttnn.float32, memory_config=ttnn.L1_MEMORY_CONFIG) for _ in range(5)]
        for t in ts:
            ttnn.deallocate(t)

    def weights(w1, w2):
        """on the card, and the numbers that it has"""
        interleaved = [up(w[None, None].float(), ttnn.bfloat8_b) for w in (w1, w2)]
        there = [ttnn.to_torch(t.cpu())[0, 0] for t in interleaved]
        out = [ttnn.to_memory_config(t, p.weight_memory_config()) for t, p in zip(interleaved, plans)]
        for t in interleaved:
            ttnn.deallocate(t)
        return out, there

    def shard(x):
        full = torch.full((1, 1, 32, K), nan, dtype=torch.bfloat16)
        full[0, 0, : len(x)] = x
        t = up(full, ttnn.bfloat16)
        out = dsmm.shard_x(ttnn.reshape(t, ttnn.Shape([1, 1, len(x), K]), ttnn.Shape([1, 1, 32, K])), plans[0])
        ttnn.deallocate(t)
        return out

    def rows_of(y, rows, name):
        y = ttnn.to_torch(ttnn.reshape(y, y.padded_shape).cpu())[0, 0]
        if bits(y[rows:]).any():
            say(f"{name}: unused rows are 0", False)
        return y[:rows].clone()

    def run(x, w, name):
        t = shard(x)
        dirty()
        y = shared_expert.run(t, w, plans, 16.0)
        out = rows_of(y, len(x), name)
        ttnn.deallocate(y)
        ttnn.deallocate(t)
        return out

    try:
        cases = [("made up", *made_up())]
        if a.real:
            d = torch.load(a.real)
            for layer, (w1, w2) in d["w"].items():
                for card in range(2):
                    x = d["x"][layer, card]
                    cases.append((f"layer {layer} card {card}", torch.cat([x, x])[:ROWS], w1[card], w2[card]))
        for n, (name, x, w1, w2) in enumerate(cases):
            w, there = weights(w1, w2)
            want, all_rows = exact(x, *there), run(x, w, name)
            first, same = [all_rows], True
            for rows in range(1, ROWS):
                first.append(run(x[:rows], w, name))
                same &= torch.equal(bits(first[-1]), bits(all_rows[:rows]))
            found = [judge(y, want[: len(y)]) for y in first]
            res["right"].append(dict(case=name, worst=max(f[0] for f in found), scale=max((f[1] for f in found), key=abs), largest_x=float(x.abs().max())))
            say(f"{name}: right with 1 to 16 rows", all(f[2] for f in found), json.dumps(res["right"][-1]))
            say(f"{name}: the same bits with 1 to 16 rows", same)
            order = torch.randperm(ROWS, generator=torch.Generator().manual_seed(n))
            say(f"{name}: in another order", torch.equal(bits(run(x[order], w, name)), bits(all_rows[order])))
            large = x.clone()
            large[1::2] *= 100
            say(f"{name}: beside large rows", torch.equal(bits(run(large, w, name)[::2]), bits(all_rows[::2])))
            say(f"{name}: 10 times", all(torch.equal(bits(run(x, w, name)), bits(all_rows)) for _ in range(10)))
            if n == 0:
                for rows in (1, 3, ROWS):
                    t = shard(x[:rows])
                    with capture(mesh) as tid:
                        y = shared_expert.run(t, w, plans, 16.0)
                    again = []
                    for _ in range(20):
                        ttnn.execute_trace(mesh, tid, cq_id=0, blocking=True)
                        again.append(rows_of(y, rows, f"replay, {rows} rows"))
                    say(f"replays, {rows} rows", all(torch.equal(bits(v), bits(all_rows[:rows])) for v in again))
                    ttnn.release_trace(mesh, tid)
                    ttnn.deallocate(y)
                    ttnn.deallocate(t)
            for t in w:
                ttnn.deallocate(t)
        res["programs"] = len(shared_expert.PROGRAMS)
        say("one program for all", shared_expert.PROGRAMS.stats["built"] == 1, str(shared_expert.PROGRAMS.stats))
        res["done"] = True
    finally:
        R.close_mesh(mesh)
        res["ok"] = bool(res.get("done")) and not bad
        res["bad"] = bad
        json.dump(res, open(a.out, "w"), indent=1)
    print("RESULT", "OK" if res["ok"] else "FAIL", bad, flush=True)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
