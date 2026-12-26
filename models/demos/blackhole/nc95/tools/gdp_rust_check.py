# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gdp_step's Rust kernel (NC95_GDP_STEP_RUST=1) against the C++ kernels and a float64 reference (one device, simulator
or card). The Rust kernel solves a row's three householder changes together, so its state and output are not
bit-identical to the C++: here both are measured against float64, and what serving relies on is checked bit by bit.

--parts:
  form   for each --case ROWS,LANES,VERIFY,FOLD,SHARD: a step from random state (with FOLD a second one from accepted
         rows 0, 1, ... by lane), twice per kernel: clean, and planted (NaN / inf / 3e38 in the padding rows of P, the
         logits and the window, in all of the snapshots' and the history's old content and, by l1_fill, in L1).
         Rust: planted == clean in all bits, every padding row 0, window and history == C++'s live rows, sharded
         output == output. Errors of both kernels against float64: Rust's rms at most 1.5 times that of C++ (one step's
         scatter is up to 1.25; `long` is the finer comparison).
  equal  Rust and, for information, C++: row t of a verify == t + 1 plain steps; each lane == the lane alone; fold ==
         gdp_commit and then a verify
  long   --steps chained verifies (all rows accepted): errors of state and output against a float64 run of its own, rms
         over all steps: Rust at most 1.1 times C++
  trace  a captured step replayed with changed inputs == the same steps without a trace, with no program cache miss

    TT_METAL_SIMULATOR=/data/config/libttsim_bh.so TT_METAL_RUST_TOOLCHAIN=DIR PYTHONPATH=$PWD:DIR/python \
        python models/demos/blackhole/nc95/tools/gdp_rust_check.py --out x.json
"""

import argparse
import json
import os
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.win_pad_check import plant_rows
from models.demos.blackhole.nc95.tt import runtime as R

DK, DV, NH = 128, 64, 3
ARMS = ("cpp", "rust")


def reference(P, db, win, c, S, H):
    """float64 step: P [rows, C + 64H], db [rows, 64], win [3, C], S [H, 128, 64]. Returns out, snaps, xc."""
    rows, d = P.shape[0], lambda x: x.double()  # noqa: E731
    nq, nk = H * DK, H * NH * DK
    C = nq + nk + H * NH * DV
    xc = torch.cat([d(win), d(P[:, :C])])
    y = sum(d(c["taps"][j]) * xc[j : j + rows] for j in range(4))
    y = y * torch.sigmoid(y)
    unit = lambda x: x / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6)  # noqa: E731
    q, k = unit(y[:, :nq].reshape(rows, H, DK)), unit(y[:, nq : nq + nk].reshape(rows, H, NH, DK))
    v, z = y[:, nq + nk :].reshape(rows, H, NH, DV), d(P[:, C:]).reshape(rows, H, DV)
    decay = torch.exp(d(c["negA"]) * torch.nn.functional.softplus(d(db[:, :H]) + d(c["dt"]), threshold=1e9))
    beta = torch.sigmoid(d(db[:, H : H + NH * H])).reshape(rows, H, NH)
    S, o, snaps = d(S), [], []
    for t in range(rows):
        S = S * decay[t][:, None, None]
        for i in range(NH):
            delta = (v[t, :, i] - torch.einsum("hk,hkv->hv", k[t, :, i], S)) * beta[t, :, i][:, None]
            S = S + torch.einsum("hk,hv->hkv", k[t, :, i], delta)
        o.append(torch.einsum("hk,hkv->hv", q[t], S) * DK**-0.5)
        snaps.append(S)
    g = torch.stack(o) * (z * torch.sigmoid(z))
    n = g / torch.sqrt((g * g).mean(-1, keepdim=True) + 1e-5)
    return n.reshape(rows, H * DV) * d(c["onw"]), torch.stack(snaps), xc


class Bench:
    def __init__(self, mesh, a):
        import ttnn

        from models.demos.blackhole.nc95.tt.fused import gdp_commit, gdp_step, l1_fill

        self.ttnn, self.mesh, self.a, self.step, self.commit_op, self.l1_fill = ttnn, mesh, a, gdp_step, gdp_commit, l1_fill
        self.H = H = a.heads
        self.C = H * (DK + NH * DK + NH * DV)
        self.g = torch.Generator().manual_seed(a.seed)
        onw = (1 + self.rnd(H * DV, scale=0.1)).bfloat16().float()
        self.c = dict(taps=self.rnd(4, self.C, scale=0.4).bfloat16(), dt=self.rnd(H, scale=0.5).bfloat16().float(),
                      negA=-torch.exp(self.rnd(H, scale=0.5)), onw=onw)
        gc = torch.zeros(1, 1, 32, 64)
        gc[0, 0, :, :H], gc[0, 0, :, 32 : 32 + H] = self.c["dt"], self.c["negA"]
        self.taps = [self.dev(self.c["taps"][j].reshape(1, 1, 1, -1), ttnn.bfloat16) for j in range(4)]
        self.gc, self.onw = self.dev(gc, ttnn.float32), self.dev(onw.reshape(1, 1, 1, -1), ttnn.float32)
        self.fills = 0

    def rnd(self, *s, scale=1.0):
        return torch.randn(*s, generator=self.g) * scale

    def dev(self, x, dtype, layout=None):
        t = self.ttnn
        return t.from_torch(x.contiguous(), dtype=dtype, layout=layout or t.TILE_LAYOUT, device=self.mesh,
                            memory_config=t.DRAM_MEMORY_CONFIG)

    def rows_dev(self, x, planted):
        """bf16 [n, w] as [1, 1, n, w], its padding rows 0 or planted"""
        n, w = x.shape
        t = self.ttnn
        if not planted:
            return self.dev(x.reshape(1, 1, n, w), t.bfloat16)
        d = self.dev(plant_rows(x.reshape(1, 1, n, w), n), t.bfloat16)
        return t.reshape(d, t.Shape([1, 1, n, w]), t.Shape([1, 1, 32, w]))

    def raw(self, t):
        x = self.ttnn.get_device_tensors(t)[0].cpu().to_torch_with_padded_shape()
        return x.view(torch.int32) if x.dtype == torch.float32 else x.view(torch.int16)

    def inputs(self, n):
        db = torch.zeros(n, 64)
        db[:, : self.H * (1 + NH)] = self.rnd(n, self.H * (1 + NH))
        db[:, self.H : self.H * (1 + NH)] += self.a.beta_shift
        P = self.rnd(n, self.C + self.H * DV)
        if self.a.cos:  # k1, k2 like k0
            k = P[:, self.H * DK : self.H * DK * 4].reshape(n, self.H, NH, DK)
            k[:, :, 1:] = self.a.cos * k[:, :, :1] + (1 - self.a.cos**2) ** 0.5 * k[:, :, 1:]
        return P.bfloat16(), db.bfloat16()

    def starts(self, B):
        return [self.rnd(self.H, DK, DV, scale=0.05) for _ in range(B)], [self.rnd(3, self.C).bfloat16() for _ in range(B)]

    def states(self, S, W, rows, verify, planted):
        t, out = self.ttnn, []
        for s, w in zip(S, W):
            st = {"fused": True, "S": self.dev(s.reshape(1, self.H, DK, DV), t.float32), "win": self.rows_dev(w, planted)}
            if verify:
                old = float("nan") if planted else 0.0
                st["snap"] = self.dev(torch.full((rows, self.H, DK, DV), old), t.float32)
                h = torch.full((rows + 3, self.C), old).bfloat16()
                st["hist"] = self.rows_dev(h, planted)
            out.append(st)
        return out

    def dirty(self):
        """another content in L1 each time"""
        self.fills += 1
        self.l1_fill.fill(self.mesh, self.a.dirty_kb << 10, pattern=(0x7FC07F80, 0x7F61FF80, 0xFFFF7F61)[self.fills % 3])

    def shard_config(self):
        t = self.ttnn
        n = 8 if self.H * 2 % 8 == 0 else 1
        crs = t.CoreRangeSet([t.CoreRange(t.CoreCoord(0, 0), t.CoreCoord(n - 1, 0))])
        return t.MemoryConfig(t.TensorMemoryLayout.WIDTH_SHARDED, t.BufferType.L1,
                              t.ShardSpec(crs, [32, self.H * DV // n], t.ShardOrientation.ROW_MAJOR))

    def run(self, arm, st, P, db, rows, *, fold=None, shard=False, **more):
        """One step from device tensors; returns (out, shard or None)"""
        os.environ["NC95_GDP_STEP_RUST"] = str(int(arm == "rust"))
        before = self.step.rust.RAN[arm]
        lane = lambda k: ([s[k] for s in st] if len(st) > 1 else st[0][k]) if k in st[0] else None  # noqa: E731
        r = self.step.run(P, db, lane("win"), self.taps, self.gc, self.onw, lane("S"), heads=self.H, rows=rows,
                          snap=lane("snap"), hist=lane("hist"), fold=fold, shard=self.shard_config() if shard else None, **more)
        assert self.step.rust.RAN[arm] == before + 1, (arm, self.step.rust.RAN)
        return r if shard else (r, None)

    def kernels(self, own=True):
        """The kernels' sources. They are looked for in the current directory, then in TT_METAL_HOME, which may have
        another version of the model: all have to be this workspace's."""
        got = [os.path.realpath(x) for x in (self.step.READER, self.step.COMPUTE, self.step.WRITER, self.step.rust.SOURCE)]
        assert all(os.path.isfile(x) and x.startswith(os.path.realpath(R.WS_ROOT) + "/") for x in got[: 4 if own else 3]), got
        return got

    def accepted(self, rows_by_lane, rows):
        v = torch.full((1, 1, 1, 32), rows - 1, dtype=torch.int32)
        v[0, 0, 0, : len(rows_by_lane)] = torch.tensor(rows_by_lane)
        return self.dev(v, self.ttnn.uint32, self.ttnn.ROW_MAJOR_LAYOUT)

    def got(self, st, out, sh=None):
        r = {"out": self.raw(out)}
        if sh is not None:
            r["shard"] = self.raw(sh)
        for l, s in enumerate(st):
            r |= {f"{k}{l}": self.raw(s[k]) for k in ("S", "win", "snap", "hist") if k in s}
        return r


def floats(x, dtype):
    return x.view(dtype).double()


def errors(b, got, refs, rows):
    """worst and rms error of the output rows and the states, over the rms of the reference"""
    n = {}
    H = b.H
    for name, pairs in (("out", [(floats(got["out"], torch.bfloat16)[0, 0, l * rows : (l + 1) * rows], r[0]) for l, r in enumerate(refs)]),
                        ("state", [(floats(got[f"S{l}"], torch.float32).reshape(H, DK, DV), r[1][-1]) for l, r in enumerate(refs)]),
                        ("snap", [(floats(got[f"snap{l}"], torch.float32).reshape(rows, H, DK, DV), r[1]) for l, r in enumerate(refs) if f"snap{l}" in got])):
        if pairs:
            e, r = torch.cat([(x - y).flatten() for x, y in pairs]), torch.cat([y.flatten() for _, y in pairs])
            n[name] = [float(e.abs().max() / r.square().mean().sqrt()), float(e.square().mean().sqrt() / r.square().mean().sqrt())]
    return n


def padding(got, rows, B):
    """the padding rows that are not 0, by tensor"""
    live = {"out": B * rows, "shard": B * rows, "win": 3, "hist": rows + 3}
    return {k: n for k, x in got.items() if (r := live.get(k.rstrip("0123456789"))) and (n := int((x[..., r:, :] != 0).any(-1).sum()))}


def same(x, y, skip=()):
    return [k for k in x if k not in skip and not torch.equal(x[k], y[k])]


def form(b, rows, B, verify, fold, shard):
    S, W = b.starts(B)
    P, db = b.inputs(B * rows)
    P2, db2 = b.inputs(B * rows)
    acc = [l % rows for l in range(B)]
    got, sec = {}, {}
    refs = [reference(P[l * rows :][:rows], db[l * rows :][:rows], W[l], b.c, S[l], b.H) for l in range(B)]
    for arm in b.a.arms:
        for planted in (False, True):
            st = b.states(S, W, rows, verify, planted)
            t = time.time()
            if planted:
                b.dirty()
            r1 = b.got(st, *b.run(arm, st, b.rows_dev(P, planted), b.rows_dev(db, planted), rows, shard=shard))
            r2 = {}
            if fold:
                if planted:
                    b.dirty()
                f = (b.accepted(acc, rows), list(range(B)))
                r2 = b.got(st, *b.run(arm, st, b.rows_dev(P2, planted), b.rows_dev(db2, planted), rows, shard=shard, fold=f))
            got[arm, planted], sec[arm] = (r1, r2), round(time.time() - t, 1)
    r = {"part": "form", "rows": rows, "lanes": B, "verify": verify, "fold": fold, "shard": shard, "s": sec, "error": {}, "bad": {}}
    for arm in b.a.arms:
        clean, plant = got[arm, False], got[arm, True]
        bad = {f"planted{i + 1}": x for i in range(2) if (x := same(clean[i], plant[i]))}
        bad |= {f"padding{i + 1}{n}": x for i in range(2) for n, g in (("", clean), (" planted", plant)) if (x := padding(g[i], rows, B))}
        for i in range(2):
            if "shard" in clean[i] and not torch.equal(clean[i]["shard"][..., : B * rows, :], clean[i]["out"][..., : B * rows, :]):
                bad[f"shard{i + 1}"] = True
        exact = lambda x, ref: torch.equal(floats(x, torch.bfloat16)[0, 0, : ref.shape[0]], ref)  # noqa: E731
        for l in range(B):
            if not exact(clean[0][f"win{l}"], refs[l][2][rows:]):
                bad[f"window{l}"] = True
            if verify and not exact(clean[0][f"hist{l}"], refs[l][2]):
                bad[f"history{l}"] = True
            if verify and not torch.equal(clean[0][f"snap{l}"][-1:], clean[0][f"S{l}"]):
                bad[f"last snapshot{l}"] = True
            if not all(torch.isfinite(floats(clean[i][k], d)).all() for i in range(2) for k, d in (("out", torch.bfloat16), (f"S{l}", torch.float32)) if clean[i]):
                bad[f"not finite{l}"] = True
        r["error"][arm] = [errors(b, clean[0], refs, rows)]
        if fold:  # the second step starts from what this kernel left for the accepted row
            at = [floats(clean[0][f"snap{l}"], torch.float32).reshape(rows, b.H, DK, DV)[acc[l]] for l in range(B)]
            second = [reference(P2[l * rows :][:rows], db2[l * rows :][:rows], refs[l][2][acc[l] + 1 :][:3], b.c, at[l], b.H) for l in range(B)]
            r["error"][arm].append(errors(b, clean[1], second, rows))
            for l in range(B):
                if not exact(clean[1][f"win{l}"], second[l][2][rows:]) or not exact(clean[1][f"hist{l}"], second[l][2]):
                    bad[f"window after fold{l}"] = True
        r["bad"][arm] = bad
    if len(r["error"]) == 2:
        for i, (x, y) in enumerate(zip(r["error"]["rust"], r["error"]["cpp"])):
            if worse := [k for k in x if not x[k][1] <= 1.5 * y[k][1]]:
                r["bad"]["rust"][f"less accurate{i + 1}"] = worse
    r["ok"] = not r["bad"].get("rust")
    return r


def equal(b, rows, B):
    S, W = b.starts(B)
    P, db = b.inputs(B * rows)
    P2, db2 = b.inputs(B * rows)
    acc = [l % rows for l in range(B)]
    r = {"part": "equal", "rows": rows, "lanes": B, "bad": {}}
    for arm in b.a.arms:
        bad = {}
        both = b.states(S, W, rows, True, False)
        whole = b.got(both, b.run(arm, both, b.rows_dev(P, False), b.rows_dev(db, False), rows)[0])
        for l in range(B):
            part = slice(l * rows, (l + 1) * rows)
            alone = b.states(S[l : l + 1], W[l : l + 1], rows, True, False)
            one = b.got(alone, b.run(arm, alone, b.rows_dev(P[part], False), b.rows_dev(db[part], False), rows)[0])
            x = {k: whole[f"{k}{l}"] for k in ("S", "win", "snap", "hist")} | {"out": whole["out"][..., part, :]}
            y = {k: one[f"{k}0"] for k in ("S", "win", "snap", "hist")} | {"out": one["out"][..., :rows, :]}
            if B > 1 and (n := same(x, y)):
                bad[f"lane {l} alone"] = n
            if l == 0:
                st = b.states(S[:1], W[:1], 1, False, False)
                for t in range(rows):
                    g = b.got(st, b.run(arm, st, b.rows_dev(P[t : t + 1], False), b.rows_dev(db[t : t + 1], False), 1)[0])
                    n = [k for k, u, v in (("out", g["out"][..., 0, :], y["out"][..., t, :]), ("state", g["S0"][0], y["snap"][t])) if not torch.equal(u, v)]
                    if n:
                        bad[f"plain step {t}"] = n
                if not torch.equal(g["win0"], y["win"]):
                    bad["plain window"] = True
        ab, after = b.accepted(acc, rows), []
        for fold in (False, True):
            st = both if fold else b.states(S, W, rows, True, False)
            if not fold:
                b.run(arm, st, b.rows_dev(P, False), b.rows_dev(db, False), rows)
                for l in range(B):
                    b.commit_op.run([st[l]], [l], abuf=ab)
            after.append(b.got(st, b.run(arm, st, b.rows_dev(P2, False), b.rows_dev(db2, False), rows, fold=(ab, list(range(B))) if fold else None)[0]))
        if n := same(*after):
            bad["fold"] = n
        r["bad"][arm] = bad
    r["ok"] = not r["bad"].get("rust")
    return r


def long(b, rows, steps):
    S, W = b.starts(1)
    r = {"part": "long", "rows": rows, "steps": steps, "beta_shift": b.a.beta_shift, "cos": b.a.cos, "error": {x: {} for x in b.a.arms}}
    st = {arm: b.states(S, W, rows, True, False) for arm in b.a.arms}
    exact_S, w = S[0].double(), W[0].double()
    worst, all_steps = {arm: [0.0, 0.0] for arm in b.a.arms}, {arm: {"state": [], "out": []} for arm in b.a.arms}
    for n in range(steps):
        P, db = b.inputs(rows)
        ref = reference(P, db, w, b.c, exact_S, b.H)
        exact_S, w = ref[1][-1], ref[2][rows:]
        for arm in b.a.arms:
            g = b.got(st[arm], b.run(arm, st[arm], b.rows_dev(P, False), b.rows_dev(db, False), rows)[0])
            e = errors(b, g, [ref], rows)
            worst[arm] = [max(x, y) for x, y in zip(worst[arm], e["out"])]
            for k, x in all_steps[arm].items():
                x.append(e[k][1])
            if n + 1 in (1, steps // 4, steps // 2, steps):
                r["error"][arm][n + 1] = {"state": e["state"], "out": e["out"], "worst out so far": worst[arm]}
    r["rms_by_step"] = all_steps
    # The error doesn't grow: old roundings decay with the state. So a step's error is one sample, 10 % up or down
    # between equally good kernels, and the rms over the steps is what is compared.
    r["rms"] = {arm: {k: sum(v * v for v in x) ** 0.5 / steps**0.5 for k, x in m.items()} for arm, m in all_steps.items()}
    r["ok"] = len(r["rms"]) < 2
    if len(r["rms"]) == 2:
        r["rust_over_cpp"] = {k: r["rms"]["rust"][k] / r["rms"]["cpp"][k] for k in ("state", "out")}
        r["ok"] = all(x <= 1.1 for x in r["rust_over_cpp"].values())
    return r


def trace(b, rows, B, shard):
    t = b.ttnn
    S, W = b.starts(B)
    steps = [b.inputs(B * rows) for _ in range(4)]
    accs = [[(l + n) % rows for l in range(B)] for n in range(4)]
    r = {"part": "trace", "rows": rows, "lanes": B, "bad": {}}
    arm = "rust"
    host = lambda x, d, layout=t.TILE_LAYOUT: t.from_torch(x.contiguous(), dtype=d, layout=layout)  # noqa: E731
    words = lambda acc: torch.cat([torch.tensor(acc), torch.full((32 - B,), rows - 1)]).to(torch.int32).reshape(1, 1, 1, 32)  # noqa: E731
    got = {}
    for traced in (False, True):
        st = b.states(S, W, rows, True, False)
        P, db, ab = b.rows_dev(steps[0][0], False), b.rows_dev(steps[0][1], False), b.accepted([rows - 1] * B, rows)
        fold, runs, tid = (ab, list(range(B))), [], None
        more = {}
        # The first call makes the program, and from then on a miss is an error.
        runs.append(b.got(st, *b.run(arm, st, P, db, rows, fold=fold, shard=shard)))
        entries = b.mesh.num_program_cache_entries()
        if traced:
            tid = t.begin_trace_capture(b.mesh, cq_id=0)
            out = b.run(arm, st, P, db, rows, fold=fold, shard=shard, **more)
            t.end_trace_capture(b.mesh, tid, cq_id=0)
        for n in range(1, 4):
            for x, to in ((host(steps[n][0].reshape(1, 1, B * rows, -1), t.bfloat16), P), (host(steps[n][1].reshape(1, 1, B * rows, -1), t.bfloat16), db),
                          (host(words(accs[n]), t.uint32, t.ROW_MAJOR_LAYOUT), ab)):
                t.copy_host_to_device_tensor(x, to)
            if traced:
                t.execute_trace(b.mesh, tid, cq_id=0, blocking=True)
            else:
                out = b.run(arm, st, P, db, rows, fold=fold, shard=shard)
            runs.append(b.got(st, *out))
        if traced:
            t.release_trace(b.mesh, tid)
        if b.mesh.num_program_cache_entries() != entries:
            r["bad"]["new programs" + (" traced" if traced else "")] = b.mesh.num_program_cache_entries() - entries
        got[traced] = runs
    r["bad"] |= {f"replay {n}": x for n in range(4) if (x := same(got[False][n], got[True][n]))}
    if not same(got[True][1], got[True][2]):
        r["bad"]["the replays"] = "did nothing"
    r["ok"] = not r["bad"]
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="*", default=["form", "equal", "long", "trace"])
    ap.add_argument("--case", nargs="*", default=["3,1,1,1,1"], help="ROWS,LANES,VERIFY,FOLD,SHARD")
    ap.add_argument("--arms", nargs="*", default=list(ARMS), choices=ARMS)
    ap.add_argument("--heads", type=int, default=12)
    ap.add_argument("--rows", type=int, default=3, help="equal, long, trace")
    ap.add_argument("--lanes", type=int, default=2, help="equal, trace")
    ap.add_argument("--steps", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=1, help="repeat all parts with so many seeds")
    ap.add_argument("--beta-shift", type=float, default=0.0)
    ap.add_argument("--cos", type=float, default=0.0, help="k1 and k2 of the inputs have this correlation with k0")
    ap.add_argument("--dirty-kb", type=int, default=1024)
    ap.add_argument("--source", help="another step.rs, for deliberate errors")
    ap.add_argument("--expect-fail", action="store_true", help="a planted error (TT_METAL_RUST_FLAGS=--wrong): pass if every case fails")
    ap.add_argument("--out")
    a = ap.parse_args()
    R.set_tp(1)
    if "rust" in a.arms:
        from models.demos.blackhole.nc95.tt.fused.gdp_step import rust

        rust.helper()  # a missing toolchain is an error before the device opens
        rust.SOURCE = os.path.abspath(a.source) if a.source else rust.SOURCE
    mesh = R.open_mesh(1, trace_region_size=(8 << 20) if "trace" in a.parts else 0)
    res = {"args": vars(a), "flags": os.environ.get("TT_METAL_RUST_FLAGS", ""), "cases": []}
    try:
        b = Bench(mesh, a)
        res["kernels"] = b.kernels(own=not a.source)
        todo = []
        if "form" in a.parts:
            todo += [(form, tuple(int(x) for x in c.split(","))) for c in a.case]
        todo += [(f, x) for n, f, x in (("equal", equal, (a.rows, a.lanes)), ("long", long, (a.rows, a.steps)), ("trace", trace, (a.rows, a.lanes, True))) if n in a.parts]
        for i, (f, x) in enumerate(todo * a.seeds):
            t = time.time()
            b.g.manual_seed(a.seed + 1000 * (i // len(todo) + 1))
            r = f(b, *x) | {"seed": i // len(todo), "seconds": round(time.time() - t, 1)}
            res["cases"].append(r)
            print("CASE", json.dumps(r), flush=True)
        res["ran"] = b.step.rust.RAN
    finally:
        R.close_mesh(mesh)
    good = sum(c["ok"] != a.expect_fail for c in res["cases"])
    res["ok"] = good == len(res["cases"]) > 0
    print("ALL OK" if res["ok"] else "FAIL", good, "/", len(res["cases"]), "" if not a.expect_fail else "(expected to fail)", json.dumps(res["ran"]), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
