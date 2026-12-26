# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""moe_route's Rust kernels (NC95_ROUTE_RUST=1) against the C++ kernels and a float64 reference. Simulator or cards.

The experts, slots and the down projection's rows in the record have to be the same as the C++ kernels'. The weights are
rounded in another way, so both are measured against float64, and what serving relies on is checked bit by bit.

--parts:
  form   for each of --rows, --patterns and --cards, plain and remap with three rows of the table: experts, slots and
         record against C++; every other number of the outputs, padding included, exactly 0; the weights of the plain
         form, the remap form and the record equal in all bits; inputs with NaN, inf and 3e38 in their unused rows and
         free L1: the same bits
  alone  each row of 16 alone, and 3, 6 and 9 of them in another order: the same bits for that row
  trace  a trace of a plain and a remap call replayed with changed inputs == the same calls without a trace, the replays
         differ from each other, and no program is built after the first call
--tp 2: `form` on two cards, each with its own experts and its own table.

Weights: relative error of each against float64 for the ten experts that were chosen (score / sum of the ten * scale).
Where more than ten tie at the tenth place, C++ divides by the sum of all of them: these rows are counted separately, for
C++ only as information. Over all other rows Rust's rms may be 1.1 times that of C++, and 1e-7, which is what float32
leaves (it is 6.5e-8, that of C++ 2e-7).

After the parts, `controls` damages what the Rust kernels returned, once in each way that a check has to notice, and
each check has to notice it (--no-controls: not). --expect-fail: a planted error in the kernels.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python \
        python models/demos/blackhole/nc95/tools/route_rust_check.py --out x.json
"""

import argparse
import contextlib
import json
import os
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.n40_route_check import logits_for
from models.demos.blackhole.nc95.tt import expert_cache as EC
from models.demos.blackhole.nc95.tt import runtime as R

EA, K, E, L, SCALE = 512, 10, 256, 768, 3.16
FILLS = (0x7FC07F80, 0x7F61FF80, 0xFFFF7F61)  # NaN, inf and 3e38, as bf16 pairs and as fp32
RUBBISH = (float("nan"), 3e38, float("inf"), -3e38, 1.0)
OWN = ("many", "tile", "all", "wide")
PATTERNS = ("random", "tied", "quant", "near", "bound", *OWN)
TABLES = ("identity", "partial", "none")


def pattern(name, T, g):
    """(logits [T, 512], bias [512]). Those of n40_route_check, and: many: 40 equal best experts, all over; tile: twelve
    of one tile are the best, with ties; all: like tied, but with a bias in two steps, so 256 tie; wide: logits up to
    +-100, where the sigmoid is 0 or 1 and only the bias counts."""
    if name not in OWN:
        return logits_for(name, T, EA, K, g)
    bias = torch.randn(EA, generator=g) * 0.05
    x = torch.randn(T, EA, generator=g) - 5.0
    if name == "many":
        for t in range(T):
            x[t, torch.randperm(EA, generator=g)[:40]] = 2.0
        return x, torch.zeros(EA)
    if name == "tile":
        for t in range(T):
            at = 32 * (5 * t % 16) + torch.randperm(32, generator=g)[:12]
            x[t, at] = (torch.randint(0, 4, (12,), generator=g) * 0.25) + 1.0
        return x, torch.zeros(EA)
    if name == "all":
        return torch.zeros(T, EA), torch.arange(EA) % 2 * 0.25
    return torch.randn(T, EA, generator=g) * 40, bias


def tables(cards):
    """uint16 [cards, 3, 512]: a card's rows of the table: all of its experts, a third of them, none."""
    out = []
    for c in range(cards):
        ident = torch.as_tensor(EC.card_rows({e: e % E for e in range(EA)}, 2)[c]).to(torch.int64)
        rng = torch.Generator().manual_seed(11 + c)
        part, none = torch.full((EA,), EC.NOT_CACHED, dtype=torch.int64), torch.full((EA,), EC.NOT_CACHED, dtype=torch.int64)
        part[torch.randperm(E, generator=rng)[:85] + c * E] = torch.randperm(85, generator=rng)
        out.append(torch.stack([ident, part, none]))
    return torch.stack(out).to(torch.int32)


class Bench:
    def __init__(self, mesh, tp, seed):
        import ttnn

        from models.demos.blackhole.nc95.tt.fused import l1_fill, moe_route

        self.ttnn, self.mesh, self.tp, self.MR, self.l1_fill = ttnn, mesh, tp, moe_route, l1_fill
        self.g = torch.Generator().manual_seed(seed)
        self.offs, self.tab_h = {}, tables(2)
        self.fills = 0
        for card in ((None,) if tp == 2 else (0, 1)):
            off = torch.zeros(tp, 1, 1, 8, dtype=torch.int32)
            off[:, 0, 0, 0] = torch.arange(tp) * E if tp == 2 else card * E
            t = self.tab_h if tp == 2 else self.tab_h[card : card + 1]
            shard = ttnn.ShardTensorToMesh(mesh, dim=0) if tp == 2 else None
            self.offs[card] = tuple(ttnn.from_torch(x.contiguous(), dtype=d, layout=ttnn.ROW_MAJOR_LAYOUT, device=mesh, mesh_mapper=shard,
                                                    memory_config=ttnn.DRAM_MEMORY_CONFIG)
                                    for x, d in ((off, ttnn.uint32), (t.reshape(tp, 1, 3, EA), ttnn.uint16)))

    def host(self, x, dtype, layout=None):
        t = self.ttnn
        return t.from_torch(x.contiguous(), dtype=dtype, layout=layout or t.TILE_LAYOUT,
                            **({"mesh_mapper": t.ReplicateTensorToMesh(self.mesh)} if self.tp == 2 else {}))

    def dev(self, x, dtype, layout=None):
        return self.ttnn.to_device(self.host(x, dtype, layout), self.mesh, memory_config=self.ttnn.DRAM_MEMORY_CONFIG)

    def rows_dev(self, x, dtype, planted):
        """[n, w] as [1, 1, n, w] with 0 or rubbish in the tile's other rows"""
        n, w = x.shape
        if not planted:
            return self.dev(x.reshape(1, 1, n, w), dtype)
        full = torch.tensor(RUBBISH)[torch.arange(32 * w) % len(RUBBISH)].reshape(1, 1, 32, w).to(x.dtype)
        full[0, 0, :n] = x
        d, t = self.dev(full, dtype), self.ttnn
        return t.reshape(d, t.Shape([1, 1, n, w]), t.Shape([1, 1, 32, w]))

    def dirty(self):
        self.l1_fill.fill(self.mesh, 1 << 20, pattern=FILLS[self.fills % 3])
        self.fills += 1

    def record(self, T):
        return self.dev(torch.full((1, 1, 1, self.MR.record_words(T, K, L)), -1, dtype=torch.int32), self.ttnn.uint32, self.ttnn.ROW_MAJOR_LAYOUT)

    def inputs(self, x, bias, lat, planted=False):
        t = self.ttnn
        return dict(T=x.shape[0], logits=self.rows_dev(x, t.float32, planted), bias=self.MR.replicate_rows(bias, self.mesh),
                    lat=self.rows_dev(lat, t.bfloat16, planted))

    def call(self, arm, i, card, row=None, record=None, dense=False):
        """One call: (w, ids, ws). row: of the table, or None for the plain form."""
        off, table = self.offs[card]
        os.environ["NC95_ROUTE_RUST"] = "1" if arm == "rust" else "0"
        rm = None if row is None else self.MR.Remap(table, row, record, i["lat"])
        return self.MR.run(i["logits"], i["bias"], off, k=K, e_local=E, scale=SCALE, dense=dense, remap=rm)

    def read(self, ids, ws, record=None):
        """The bits, for each card: ids [T * 10], ws with its padding [rows, 32], record"""
        t, out = self.ttnn, []
        for n in range(self.tp):
            one = lambda x: t.get_device_tensors(x)[n].cpu()  # noqa: E731
            r = {"ids": t.to_torch(one(ids)).to(torch.int64).flatten(),
                 "ws": one(ws).to_torch_with_padded_shape().float().view(torch.int32)[0, 0].contiguous()}
            if record is not None:
                r["record"] = t.to_torch(one(record)).to(torch.int64).flatten() & 0xFFFFFFFF
            out.append(r)
        return out

    def outs(self, arm, i, card, row=None, planted=False):
        rec = None if row is None else self.record(i["T"])
        if planted:
            self.dirty()
        _, ids, ws = self.call(arm, i, card, row, rec)
        out = self.read(ids, ws, rec)
        for x in (ids, ws, *([rec] if rec is not None else [])):
            self.ttnn.deallocate(x)
        return out

    def slots(self, card, n, row, experts):
        """The slot of each expert on card n of the mesh, NOT_CACHED if it isn't there"""
        c = n if card is None else card
        if row is None:
            return torch.where((experts >= c * E) & (experts < (c + 1) * E), experts - c * E, EC.NOT_CACHED)
        return self.tab_h[c, row][experts].long()


def reference(x, experts):
    """float64: the weights of these experts [T, 10]"""
    s = torch.sigmoid(x.double()).gather(1, experts)
    return s / s.sum(1, keepdim=True) * SCALE


def best(x, bias):
    """The ten best by the float32 keys that the host computes: for information, as its sigmoid isn't the cards'."""
    keys = torch.sigmoid(x) + bias
    return torch.stack([torch.tensor(sorted(range(EA), key=lambda e: (-float(k[e]), e))[:K]) for k in keys])


def whole(experts, weights, slots, lat=None):
    """All numbers of the outputs, for these experts [T, 10], bits of weights [T, 10] and slots: ids, ws with padding, record"""
    S, there = experts.numel(), (slots != EC.NOT_CACHED).flatten()
    ws = torch.zeros((S + 31) // 32 * 32, 32, dtype=torch.int32)
    ws[:S, 0] = torch.where(there, weights.flatten(), 0)
    out = {"ids": torch.where(there, slots.flatten(), 0), "ws": ws}
    if lat is not None:
        r = torch.cat([experts.flatten(), weights.flatten().long(), lat.contiguous().view(torch.int32).flatten().long()]) & 0xFFFFFFFF
        out["record"] = torch.cat([r, torch.zeros(-len(r) % 8, dtype=torch.int64)])
    return out


def differ(a, b):
    """{name: how many numbers differ} of two outputs"""
    return {k: (int((a[k] != b[k]).sum()) if a[k].shape == b[k].shape else "shape") for k in a if not torch.equal(a[k], b[k])}


def of_record(r, T):
    return r["record"][: T * K].reshape(T, K), r["record"][T * K : 2 * T * K].reshape(T, K)


def signed(words):
    return torch.where(words >= 1 << 31, words - (1 << 32), words).to(torch.int32)


def judge(b, x, lat, card, n, cpp, rust, tied):
    """What is wrong with one card's outputs, and the weights' relative errors. cpp, rust: {None, 0, 1, 2 (rows of the table): outputs}"""
    T, bad, err = x.shape[0], {}, {}
    for form, r in rust.items():
        c = cpp[form]
        name = "plain" if form is None else TABLES[form]
        experts, w = of_record(rust[0] if form is None else r, T)
        w = signed(w)
        if d := differ(whole(experts.clamp(0, EA - 1), w, b.slots(card, n, form, experts.clamp(0, EA - 1)), None if form is None else lat), r):
            bad[f"{name}: not what follows from the record, or not 0 elsewhere"] = d
        if (m := int((c["ids"] != r["ids"]).sum())):
            bad[f"{name}: slots not those of C++"] = m
        if form is not None:
            e = of_record(c, T)[0]
            if (m := int((e != experts).sum())):
                bad[f"{name}: experts not those of C++"] = m
            if (m := int((c["record"][2 * T * K :] != r["record"][2 * T * K :]).sum())):
                bad[f"{name}: lat or padding of the record not that of C++"] = m
        if differ({"w": of_record(rust[0], T)[1]}, {"w": experts * 0 + of_record(rust[0] if form is None else r, T)[1]}):
            bad[f"{name}: other weights than with another table"] = True
    for arm, r in (("cpp", cpp), ("rust", rust)):
        e, w = of_record(r[0], T)
        ref = reference(x, e.clamp(0, EA - 1))
        err[arm] = ((signed(w).view(torch.float32).double() - ref) / ref)
    r = {"bad": bad}
    for arm, e in err.items():
        r[arm] = {"rms": float((e[~tied] ** 2).mean() ** 0.5) if (~tied).any() else None, "max": float(e[~tied].abs().max()) if (~tied).any() else None,
                  "sum": float((e[~tied] ** 2).sum()), "n": int((~tied).sum()) * K, "tied": float(e[tied].abs().max()) if tied.any() else None}
    return r


def form(b, T, name, card, keep):
    x, bias = pattern(name, T, b.g)
    lat = torch.randn(T, L, generator=b.g).bfloat16()
    i = b.inputs(x, bias, lat)
    rows = (None, 0, 1, 2)
    cpp, rust = ({f: b.outs(arm, i, card, f) for f in rows} for arm in ("cpp", "rust"))
    # The C++ dense weights say how many experts it divides by.
    w = b.call("cpp", i, card, dense=True)
    tied = (b.ttnn.to_torch(b.ttnn.get_device_tensors(w[0])[0].cpu()).float()[0, 0] != 0).sum(1) > K
    r = {"part": "form", "rows": T, "pattern": name, "card": card, "rows with more than ten": int(tied.sum()), "bad": {}}
    if all(rust[f][0]["ids"].any() for f in (None, 0)) and rust[None][0]["ws"].any():  # the controls damage a slot and a weight
        keep["form"] = (x, lat, card, cpp, rust, tied)
    for n in range(b.tp):
        one = judge(b, x, lat, card, n, {f: o[n] for f, o in cpp.items()}, {f: o[n] for f, o in rust.items()}, tied)
        r["bad"] |= {f"card {n}: {k}" if b.tp == 2 else k: v for k, v in one.pop("bad").items()}
        r |= {k + (str(n) if n else ""): v for k, v in one.items()}
        r["not the host's experts"] = int((of_record(rust[0][n], T)[0] != best(x, bias)).sum())
    p = b.inputs(x, bias, lat, planted=True)
    for f in rows:
        for n, (y, z) in enumerate(zip(rust[f], b.outs("rust", p, card, f, planted=True))):
            if d := differ(y, z):
                r["bad"][f"planted, {f}, card {n}"] = d
    r["ok"] = not r["bad"]
    return r


def one_row(out, t, T):
    """Row t's own part of the outputs of T rows: experts, weights, lat"""
    e, w = of_record(out, T)
    return {"experts": e[t], "weights": w[t], "lat": out["record"][2 * T * K :][t * L // 2 : (t + 1) * L // 2]}


def alone(b, keep):
    x, bias = logits_for("quant", 16, EA, K, b.g)
    x[::2] = torch.randn(8, EA, generator=b.g)
    lat, r = torch.randn(16, L, generator=b.g).bfloat16(), {"part": "alone", "bad": {}}
    run = lambda at: b.outs("rust", b.inputs(x[at], bias, lat[at]), 0, 0)[0]  # noqa: E731
    all_, got = run(list(range(16))), {}
    keep["alone"] = all_
    orders = [[t] for t in range(16)] + [[15, 0, 7], [6, 5, 4, 3, 2, 1], [9, 8, 1, 14, 3, 12, 13, 2, 11]]
    for at in orders:
        out = run(at)
        for i, t in enumerate(at):
            if d := differ(one_row(all_, t, 16), one_row(out, i, len(at))):
                r["bad"][f"row {t} as {i} of {len(at)}"] = d
    again = run(list(range(16)))
    if d := differ(all_, again):
        r["bad"]["the same call again"] = d
    r["ok"] = not r["bad"]
    return r


def trace(b, T, keep):
    t, r = b.ttnn, {"part": "trace", "rows": T, "bad": {}}
    steps = [(*pattern(p, T, b.g), torch.randn(T, L, generator=b.g).bfloat16()) for p in ("random", "quant", "tile", "random")]
    got = {}
    for traced in (False, True):
        i, rec = b.inputs(*steps[0]), b.record(T)
        both = lambda: (b.call("rust", i, 0), b.call("rust", i, 0, 1, rec))  # noqa: E731
        read = lambda o: b.read(*o[0][1:]) + b.read(*o[1][1:], rec)  # noqa: E731
        runs = [read(both())]
        entries, tid = b.mesh.num_program_cache_entries(), None
        if traced:
            tid = t.begin_trace_capture(b.mesh, cq_id=0)
            o = both()
            t.end_trace_capture(b.mesh, tid, cq_id=0)
        for x, bias, lat in steps[1:]:
            for h, d in ((b.host(x.reshape(1, 1, T, EA), t.float32), i["logits"]), (b.host(lat.reshape(1, 1, T, L), t.bfloat16), i["lat"]),
                         (b.host(bias.reshape(1, 1, 1, EA).expand(1, 1, 32, EA), t.float32), i["bias"])):
                t.copy_host_to_device_tensor(h, d)
            if traced:
                t.execute_trace(b.mesh, tid, cq_id=0, blocking=True)
            else:
                o = both()
            runs.append(read(o))
        if traced:
            t.release_trace(b.mesh, tid)
        if b.mesh.num_program_cache_entries() != entries:
            r["bad"]["new programs" + (" traced" if traced else "")] = b.mesh.num_program_cache_entries() - entries
        got[traced] = runs
    for n, (p, q) in enumerate(zip(got[False], got[True])):
        for m, (y, z) in enumerate(zip(p, q)):
            if d := differ(y, z):
                r["bad"][f"step {n}, call {m}"] = d
    if any(not differ(p, q) for p, q in zip(got[True][1][1:], got[True][2][1:])):
        r["bad"]["the replays"] = "did nothing"
    r["ok"] = not r["bad"]
    return r


def controls(b, keep):
    """Damages the kept outputs of the Rust kernels in one place, or a little everywhere, and asks the same checks."""
    x, lat, card, cpp, rust, tied = keep["form"]
    T, found = x.shape[0], {}
    copy = lambda: {f: {k: v.clone() for k, v in o[0].items()} for f, o in rust.items()}  # noqa: E731
    first = {f: o[0] for f, o in cpp.items()}
    noticed = lambda r: bool(judge(b, x, lat, card, 0, first, r, tied)["bad"])  # noqa: E731
    found["(undamaged)"] = not noticed(copy())

    def damage(name, f):
        r = copy()
        f(r)
        found[name] = noticed(r)

    def last_bit(r):
        r[None]["ws"][int(r[None]["ws"][:, 0].nonzero()[0]), 0] ^= 1

    def swap(r):
        for o in (r[0], r[1], r[2]):
            o["record"][[0, 1]] = o["record"][[1, 0]]

    damage("the last bit of one weight of the plain form", last_bit)
    damage("the smallest number in the padding of ws", lambda r: r[None]["ws"].__setitem__((-1, 31), 1))
    damage("the smallest number in an unused slot of the remap form", lambda r: r[2]["ws"].__setitem__((T * K - 1, 0), 1))
    damage("one slot one higher", lambda r: r[0]["ids"].__setitem__(int(r[0]["ids"].nonzero()[0]), int(r[0]["ids"][r[0]["ids"].nonzero()[0]]) + 1))
    damage("the first two experts of a record exchanged", swap)
    damage("one bit of lat", lambda r: r[1]["record"].__setitem__(-9, int(r[1]["record"][-9]) ^ 1))
    damage("one bit of the record's padding", lambda r: r[1]["record"].__setitem__(-1, int(r[1]["record"][-1]) ^ 1))
    if "alone" in keep:
        y = {k: v.clone() for k, v in keep["alone"].items()}
        y["record"][16 * K + 5] ^= 1
        found["alone: the last bit of one weight"] = bool(differ(one_row(keep["alone"], 0, 16), one_row(y, 0, 16)))
    return found


def weights(cases, extra=0.0):
    """rms of the relative errors over all cases, and whether Rust's is good enough. extra: added to Rust's, in squares."""
    s = {arm: [sum(c[arm][k] for c in cases if arm in c) for k in ("sum", "n")] for arm in ("cpp", "rust")}
    rms = {arm: (a / n) ** 0.5 for arm, (a, n) in s.items() if n}
    if not rms:
        return {}
    rms["rust"] = (rms["rust"] ** 2 + extra**2) ** 0.5
    return {"rms": rms, "max": {arm: max((c[arm]["max"] for c in cases if arm in c and c[arm]["max"] is not None)) for arm in s},
            "rows with more than ten, largest error": {arm: max((c[arm]["tied"] or 0.0 for c in cases if arm in c), default=0.0) for arm in s},
            "weights": s["rust"][1], "ok": rms["rust"] <= min(1.1 * rms["cpp"], 1e-7)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=["form", "alone", "trace"])
    ap.add_argument("--rows", type=int, nargs="*", default=[1, 3, 12, 16])
    ap.add_argument("--patterns", nargs="*", default=list(PATTERNS))
    ap.add_argument("--cards", type=int, nargs="*", default=[0, 1], help="whose experts, if there is one card")
    ap.add_argument("--trace-rows", type=int, nargs="*", default=[3, 12])
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-controls", action="store_true")
    ap.add_argument("--expect-fail", action="store_true", help="a planted error (TT_METAL_RUST_FLAGS=--wrong): good if a case of each --patterns fails")
    ap.add_argument("--out")
    a = ap.parse_args()
    R.set_tp(a.tp)
    from models.demos.blackhole.nc95.tt.fused.moe_route import rust

    rust.helper()  # a missing toolchain is an error before the device opens
    mesh = R.open_mesh(a.tp, trace_region_size=(8 << 20) if "trace" in a.parts else 0)
    res, keep = {"args": vars(a), "flags": os.environ.get("TT_METAL_RUST_FLAGS", ""), "cases": []}, {}
    try:
        b = Bench(mesh, a.tp, a.seed)
        todo = [(form, (T, p, c)) for T in a.rows for p in a.patterns for c in ((None,) if a.tp == 2 else a.cards)] if "form" in a.parts else []
        todo += [(alone, ())] if "alone" in a.parts else []
        todo += [(trace, (T,)) for T in a.trace_rows] if "trace" in a.parts else []
        for f, x in todo:
            t0 = time.time()
            r = f(b, *x, keep) | {"seconds": round(time.time() - t0, 1)}
            res["cases"].append(r)
            print("CASE", json.dumps(r), flush=True)
        res["ran"] = rust.RAN
    finally:
        with contextlib.suppress(Exception):
            os.environ.pop("NC95_ROUTE_RUST", None)
        R.close_mesh(mesh)
    forms = [c for c in res["cases"] if c["part"] == "form"]
    res["ok"] = all(c["ok"] for c in res["cases"]) and len(res["cases"]) > 0
    if forms:
        res["weights"] = weights(forms)
        res["ok"] &= res["weights"].get("ok", True)
        print("WEIGHTS", json.dumps(res["weights"]), flush=True)
    if a.expect_fail:
        res["noticed"] = {p: any(not c["ok"] for c in forms if c["pattern"] == p) for p in a.patterns}
        res["ok"] = all(res["noticed"].values())
        print("NOTICED", json.dumps(res["noticed"]), flush=True)
    elif forms and not a.no_controls:
        c = res["controls"] = controls(b, keep)
        if res["weights"].get("rms"):
            # The last bit of a float32 is between 6e-8 and 1.2e-7 of it.
            c["weights: an error of 1e-7 more in all"] = not weights(forms, 1e-7)["ok"]
        res["ok"] &= all(c.values())
        print("CONTROLS", json.dumps(c), flush=True)
    print("ALL OK" if res["ok"] else "FAIL", sum(c["ok"] for c in res["cases"]), "/", len(res["cases"]), json.dumps(res["ran"]), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
