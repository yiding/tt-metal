# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N34 card gates for continuation prefill (stage A) and the prefix cache (B2), on the serving open (every program
warmed, program-cache misses forbidden: a continuation shape outside the warm set throws).

  hits     for each grid point h: A = src[:h + 300], C = an unrelated 600-token prompt, B = A[:h + 77] + 200 other
           tokens. Reference: reset + cold prefill of B. Cache (strict_cold): A, C (A's points spilled to the host),
           B (host mode at h). BITWISE: first token (greedy, and seeded device-sampled), drafter output, last hidden,
           every DSA / MTP cache row < P_B per card, GDP states per card. Also: DSA cache replicas equal across the
           cards (the store keeps one copy only if they are). TTFT of the hit vs the cold prefill, transfer timings.
  conv     W19 a1 / b / a2: turn 1 (A1 + spec decode), turn 2 A2 = A1 + emitted + new tokens as the lane's own
           continuation, vs the same after an eviction (C) and a host restore of the turn point: BITWISE; TTFT own /
           restore / cold of A2.
  fronts   the forbidden-miss loop: prefill src[:s], then continue to P, for starts with every front 0..31 at grid
           and off-grid positions; 0 misses, program-cache entries and L1_SMALL flat; a start on the seg grid must be
           BITWISE the cold prefill (row by row); off-grid: first token and the first differing row tile reported
           (prefill rows are not M-independent (N32 / N33), so front-padded passes are statistical).

    /data/tools/tt-hw -n nc95-n34-gate hwguard.sh 3600 python .../n34_card_gate.py --prompts P --max-ctx 262144 \\
        --scenarios hits conv fronts --grid 8192 32768 131072 --out g.json
"""

import argparse
import hashlib
import json
import random
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg, serve_open
from models.demos.blackhole.nc95.tt import runtime as R


DRAFTER_ROW_TOL = 1e-2  # max |diff| allowed in the mtp_row-rewritten drafter row s-1 and the drafter output g (sim: <=2e-3)


def grid_start_check(hcold, hcont, s, mtp_key, vcold, vcont, tol=DRAFTER_ROW_TOL):
    """fronts, grid start s: the continuation must be the cold prefill bitwise, except that mtp_row rewrote drafter row
    s-1 in a 32-row pass (N32 row-form dependence). Allowed: in the MTP caches (keys starting with mtp_key) a difference
    in row s-1 only, and in the drafter output "g"; each at most tol in absolute value. Any other row of that tile, any
    other tile, any other key, or a value above tol (or NaN) fails.

    hcold / hcont: state_hash dicts (caches: per card, a tuple of per-32-row-tile hashes). vcold / vcont: values for the
    keys that may differ: "g" -> per-card tensors; MTP keys -> per-card tensors of tile (s-1)//32 (row r of the tile =
    cache row (s-1)//32*32 + r). Returns (bad keys, max |diff| measured in the allowed places)."""
    bad, mx = [], 0.0
    t_row, r_in = (s - 1) // 32, (s - 1) % 32
    for k in sorted(hcold):
        if hcold[k] == hcont.get(k):
            continue
        ds = []
        if k == "g":
            ds = [(a.float() - b.float()).abs().max().item() for a, b in zip(vcold[k], vcont[k])]
        elif k.startswith(mtp_key):
            tiles = {i for cx, cy in zip(hcold[k], hcont[k]) for i, (u, v) in enumerate(zip(cx, cy)) if u != v}
            if not tiles <= {t_row} or k not in vcold or k not in vcont:
                bad.append(k)
                continue
            other_rows_equal = True
            for a, b in zip(vcold[k], vcont[k]):
                keep = torch.ones(a.shape[0], dtype=torch.bool)
                keep[r_in] = False
                other_rows_equal &= torch.equal(a[keep], b[keep])
                ds.append((a[r_in].float() - b[r_in].float()).abs().max().item())
            if not other_rows_equal:
                bad.append(k)
                continue
        else:
            bad.append(k)
            continue
        for d in ds:
            if d == d:
                mx = max(mx, d)
        if not ds or not all(d <= tol for d in ds):  # NaN fails too
            bad.append(k)
    return bad, mx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--src", default="ctx262k")
    ap.add_argument("--other", default="ctx8k_b")
    ap.add_argument("--max-ctx", type=int, default=262144)
    ap.add_argument("--seg", type=int, default=None)
    ap.add_argument("--scenarios", nargs="*", default=["hits", "conv", "fronts"])
    ap.add_argument("--grid", type=int, nargs="*", default=[8192, 32768, 131072])
    ap.add_argument("--hit-arms", nargs="*", default=["greedy", "sampled"], choices=["greedy", "sampled"],
                    help="hits scenario arms (N48 card plan: greedy only, one case per depth)")
    ap.add_argument("--conv-len", type=int, default=5000)
    ap.add_argument("--conv-steps", type=int, default=12)
    ap.add_argument("--fronts-n", type=int, default=48)
    ap.add_argument("--fronts-end", type=int, default=3, help="continuations ending at the source's end (cache-end forms; "
                                                              "miss check only, no cold reference: each is a ~full-context prefill)")
    ap.add_argument("--allow-misses", action="store_true",
                    help="diagnostic: misses allowed after the open; fronts still FAILs on any new program and lists "
                         "every case that added one (new_programs)")
    ap.add_argument("--recover-len", type=int, default=40000, help="recover scenario prompt (evicting at 262k)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = {p["id"]: p["tokens"] for p in json.load(open(a.prompts))}
    src, oth = P[a.src], P[a.other]
    out = {"args": vars(a), "load_start": load_avg(), "hits": [], "conv": [], "fronts": [], "ok": True}
    t_all = time.time()
    mesh = R.open_mesh(2)
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.model import NC95Device
    from models.demos.blackhole.nc95.tt.prefix_cache import DeviceOps, PrefixCache
    from models.demos.blackhole.nc95.tt.prefix_store import dsa_states, dsa_tensors, gdp_states, gdp_tensors
    from models.demos.blackhole.nc95.tt.serving import DEV_PARAMS

    def per_card(t, rows=None):
        r = []
        for d in ttnn.get_device_tensors(t):
            x = ttnn.to_torch(d)
            if rows is not None:  # caches: one hash per 32-row tile row (a difference is located row-tile by row-tile)
                x = x[..., :rows, :].reshape(-1, x.shape[-1])
                r.append(tuple(hashlib.sha1(x[i : i + 32].contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:12]
                               for i in range(0, rows, 32)))
            else:
                r.append(hashlib.sha1(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16])
        return r

    def drafter_values(g, s, Pn):
        """per-card values of the drafter output g and of the MTP caches' tile holding row s-1 (grid_start_check);
        the same row layout as per_card's tile hashes"""
        v = {"g": [ttnn.to_torch(d) for d in ttnn.get_device_tensors(g)]}
        t_row = (s - 1) // 32
        for nm, t in zip(("k", "v", "ik", "kvp"), dsa_tensors(dsa_states(m, st)[-1])):
            tiles = []
            for d in ttnn.get_device_tensors(t):
                x = ttnn.to_torch(d)
                x = x[..., :Pn, :].reshape(-1, x.shape[-1])
                tiles.append(x[t_row * 32 : t_row * 32 + 32].clone())
            v[f"dsa{len(dsa_states(m, st)) - 1}_{nm}"] = tiles
        return v

    def l1s():
        v = ttnn.get_memory_view(mesh, ttnn.BufferType.L1_SMALL)
        return int(v.total_bytes_allocated_per_bank)

    def fail(what):
        out["ok"] = False
        print("FAIL", what, flush=True)

    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx)
        st = m.new_state()
        spec, dec = SpecDecoder(m, st), Decoder(m, st)
        serve_open(m, [st], [spec, dec], seg=a.seg, out=out, rollback=True)  # N35: end_turn's rollback program too
        if a.allow_misses:  # N35 diagnostic: every miss is recorded (entries per fronts case) instead of thrown
            mesh.set_program_cache_misses_allowed(True)
        seg = a.seg or m.serving["seg"] if getattr(m, "serving", None) else a.seg or m.prefill_seg()
        out["seg"] = seg
        rows_max = m.cache_rows()

        def state_hash(Pn, g, t0):
            s = {"t0": t0, "g": per_card(g)[0], "h_last": per_card(st["h_last"])[0]}
            for i, ls in enumerate(dsa_states(m, st)):
                for nm, t in zip(("k", "v", "ik", "kvp"), dsa_tensors(ls)):
                    s[f"dsa{i}_{nm}"] = per_card(t, Pn)
            for i, ls in enumerate(gdp_states(m, st)):
                s[f"gdp{i}"] = [per_card(t) for t in gdp_tensors(ls)]
            return s

        def cold(prompt, params=None):
            m.reset_state(st)
            tb = time.time()
            t0, g = m.prefill(prompt, st, seg=seg, mtp=True, params=params)
            ttnn.synchronize_device(mesh)
            return t0, g, time.time() - tb

        def new_cache(strict):
            ops = DeviceOps(m, [st], seg)
            ops.on_change = lambda lane: setattr(spec, "_dev_next", None)
            return ops, PrefixCache(ops, 1, seg, strict_cold=strict)

        def timed(c, prompt, params=None):
            tb = time.time()
            t0, g, d = c.prefill(0, prompt, mtp=True, params=params)
            ttnn.synchronize_device(mesh)
            return t0, g, d, time.time() - tb

        def diff(x, y):
            """differing keys; for caches the first differing row tile per card (N32 / N33: prefill rows are not
            M-independent, so a continuation is bitwise only where it runs the cold pass's form)"""
            out_ = []
            for k in sorted(x):
                if x[k] == y.get(k):
                    continue
                if k.startswith("dsa"):
                    first = [next((i * 32 for i, (u, v) in enumerate(zip(cx, cy)) if u != v), None)
                             for cx, cy in zip(x[k], y[k])]
                    out_.append(f"{k}@row{first}")
                else:
                    out_.append(k)
            return out_

        C = oth[:600]
        if "hits" in a.scenarios:
            for h in a.grid:
                if h + 300 >= rows_max:
                    continue
                A, B = src[: h + 300], src[: h + 77] + oth[1000:1200]
                for arm, prm in [x for x in (("greedy", None), ("sampled", DEV_PARAMS)) if x[0] in a.hit_arms]:
                    t0r, gr, s_cold = cold(B, prm)
                    ref = state_hash(len(B), gr, t0r)
                    reps = {k: v for k, v in ref.items() if k.startswith("dsa")}
                    ops, c = new_cache(True)
                    m.reset_state(st)
                    timed(c, A)
                    timed(c, C)
                    t0, g, d, s_hit = timed(c, B, prm)
                    got = state_hash(len(B), g, t0)
                    bad = diff(ref, got)
                    rep_bad = [k for k, v in reps.items() if len(set(v)) != 1]  # card 0 vs card 1, every row tile
                    r = {"h": h, "P": len(B), "arm": arm, "mode": d.mode, "start": d.start, "drafter": d.drafter,
                         "bitwise": not bad, "diff": bad, "replicas_differ": rep_bad, "cold_s": round(s_cold, 3),
                         "hit_s": round(s_hit, 3), "transfers": [(w, n, round(s, 4)) for w, n, s in ops.T.timings],
                         "host_gb": round(c.store.used / 2**30, 3), "load": load_avg()}
                    out["hits"].append(r)
                    print("hits", json.dumps(r), flush=True)
                    if bad or d.mode != "host" or d.start != h:
                        fail(f"hit h={h} {arm}")
        if "conv" in a.scenarios:
            A1 = src[: a.conv_len]
            new = oth[2000:2300]

            def turn1(c):
                t0, g, d, s1 = timed(c, A1)
                gen, raw, v = [t0], [t0], None
                drafts = spec.start(g, len(A1))
                # until the last step accepted a draft (at most 16 more steps), so end_turn's overshoot rollback runs
                # (DeviceOps.rollback on a folded device-accept state: the N35 served-run failure)
                for i in range(a.conv_steps + 16):
                    p = len(A1) + len(raw) - 1
                    em, drafts = spec.step(raw[-1], drafts, p)
                    raw += [int(t) for t in em]
                    v = (p, len(em) - 1)
                    if i + 1 >= a.conv_steps and v[1] >= 1:
                        break
                drop = min(2, v[1]) if v is not None else 0  # emitted < accepted (inside the last verify): the rollback
                gen = raw[: len(raw) - drop]
                n_rb = c.stats["rollbacks"]
                c.end_turn(0, gen, raw, v)
                if drop and c.stats["rollbacks"] != n_rb + 1:
                    fail("conv: the overshoot did not roll back")
                if not drop:
                    fail("conv: no accepted draft in the last step: the rollback path was not reached")
                return gen

            ops, c = new_cache(False)
            m.reset_state(st)
            gen = turn1(c)
            A2 = A1 + gen + new
            t0o, go, do, s_own = timed(c, A2)
            own = state_hash(len(A2), go, t0o)
            ops2, c2 = new_cache(False)
            m.reset_state(st)
            gen2 = turn1(c2)
            timed(c2, C)
            t0x, gx, dx, s_rst = timed(c2, A2)
            rst = state_hash(len(A2), gx, t0x)
            t0c, gc, s_cold = cold(A2)
            bad = diff(own, rst)
            r = {"P1": len(A1), "P2": len(A2), "gen_equal": gen == gen2, "own": [do.mode, do.start, do.drafter],
                 "restore": [dx.mode, dx.start, dx.drafter], "bitwise_restore_vs_own": not bad, "diff": bad,
                 "t0_own_cold": [t0o, t0c], "own_s": round(s_own, 3), "restore_s": round(s_rst, 3),
                 "cold_s": round(s_cold, 3), "rollbacks": c.stats["rollbacks"],
                 "transfers": [(w, n, round(s, 4)) for w, n, s in ops2.T.timings], "load": load_avg()}
            out["conv"].append(r)
            print("conv", json.dumps(r), flush=True)
            if bad or do.mode != "own" or dx.mode != "host" or gen != gen2:
                fail("conv")
        if "fronts" in a.scenarios:
            rng = random.Random(0)
            e0, l0 = int(mesh.num_program_cache_entries()), l1s()
            out["fronts_start"] = {"entries": e0, "l1_small": l0}
            cases = []
            for i in range(a.fronts_n):
                base = rng.choice([0, seg, 2 * seg, 32 * rng.randrange(1, 64)] + ([4 * seg] if 4 * seg < rows_max else []))
                s = min(rows_max - 400, base + (i % 32))
                cases.append((max(1, s), min(rows_max - 8, s + rng.choice([1, 31, 32, 33, 200, seg - 5, seg + 40]))))
            L = min(len(src), rows_max - 8)
            ends = [(L - seg - 19, L), (L - 300 + 5, L), ((L - 40) // 32 * 32 + 31, L - 9)][: a.fronts_end]
            for s, Pn in cases + [(s_, P_, ) for s_, P_ in ends]:
                if Pn > len(src):
                    continue
                end_case = (s, Pn) in ends
                m.reset_state(st)
                m.prefill(src[:s], st, seg=seg, mtp=True)
                h = st["h_last"]
                m.mtp_row(st, s - 1, src[s], h, seg=seg)
                tb = time.time()
                t0, g = m.prefill(src[:Pn], st, seg=seg, mtp=True)
                ttnn.synchronize_device(mesh)
                s_c = time.time() - tb
                grid = s % seg == 0
                bad, mx = [], None
                if end_case:  # cache-end forms: the program-cache / L1_SMALL check below only
                    t0c, dd = None, []
                else:
                    mtp_key = f"dsa{len(dsa_states(m, st)) - 1}_"
                    hc = state_hash(Pn, g, t0)
                    vc = drafter_values(g, s, Pn)  # read before cold() overwrites the state
                    t0c, gc, _ = cold(src[:Pn])
                    hcold = state_hash(Pn, gc, t0c)
                    dd = diff(hcold, hc)  # row by row (first differing row tile per cache)
                    if grid:
                        bad, mx = grid_start_check(hcold, hc, s, mtp_key, drafter_values(gc, s, Pn), vc)
                r = {"start": s, "front": s % 32, "P": Pn, "grid": grid, "end": end_case, "drafter_row_maxdiff": mx,
                     "t0_equal": None if end_case else t0 == t0c, "diff": dd[:12],
                     "cont_s": round(s_c, 3),
                     "entries": int(mesh.num_program_cache_entries()), "l1_small": l1s()}
                r["new_programs"] = r["entries"] - (out["fronts"][-1]["entries"] if out["fronts"] else e0)
                out["fronts"].append(r)
                print("fronts", json.dumps(r), flush=True)
                if grid and bad:
                    fail(f"fronts: grid start {s} not bitwise to cold (drafter row max |diff| {mx}): {bad[:6]}")
            out["fronts_end"] = {"entries": int(mesh.num_program_cache_entries()), "l1_small": l1s()}
            if out["fronts_end"] != out["fronts_start"]:
                fail("fronts: program cache / L1_SMALL changed")
        if "recover" in a.scenarios:
            # N35: a prefill that fails mid-pass (forced: the 3rd packed-cache row write raises) on an evicting
            # 262k prompt must give back its DRAM before the table upload, so the next request runs normally
            from models.demos.blackhole.nc95.tt.fused import kv_write as KW

            Pr = min(a.recover_len, len(src), rows_max - 8)
            t0c, _, s_cold = cold(src[:Pr])
            m.reset_state(st)
            dram0, orig, calls = R.dram_view(mesh), KW.chunk_rows, [0]

            def boom(*args, **kw):
                calls[0] += 1
                if calls[0] == 3:
                    raise RuntimeError("N35 recover: forced failure mid-prefill")
                return orig(*args, **kw)

            KW.chunk_rows, err = boom, None
            try:
                m.prefill(src[:Pr], st, seg=seg, mtp=True)
            except RuntimeError as e:
                err = str(e)[:200]
            finally:
                KW.chunk_rows = orig
            m.reset_state(st)
            dram1 = R.dram_view(mesh)
            t0r, _, s_r = cold(src[:Pr])
            emb = getattr(m, "emb_dev", None)
            r = {"P": Pr, "error": err, "evicts": len(m.evict_log), "resident": bool(getattr(emb, "resident", True)),
                 "allocated_gb": [dram0["allocated_gb"], dram1["allocated_gb"]], "t0_equal": t0r == t0c,
                 "cold_s": round(s_cold, 3), "after_s": round(s_r, 3)}
            out["recover"] = r
            print("recover", json.dumps(r), flush=True)
            if not (err and "forced failure" in err and r["resident"] and t0r == t0c
                    and dram1["allocated_gb"] <= dram0["allocated_gb"]):
                fail("recover: the request after a failed prefill")
    except Exception as e:
        out["error"] = repr(e)[:600]
        out["ok"] = False
        print("ERROR", out["error"], flush=True)
    finally:
        out["wall_s"] = round(time.time() - t_all, 1)
        out["load_end"] = load_avg()
        json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)
    print("ALL OK" if out["ok"] else "FAIL", flush=True)
    return 0 if out["ok"] else 1  # N35: a FAIL exits 1 (a queue stops on the rc; 2026-12-22 it printed FAIL with rc 0)


if __name__ == "__main__":
    sys.exit(main())
