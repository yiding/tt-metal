# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N52 option C card proof: the targeted prefill width warm (serving.warm_dsa_widths, the default) leaves the program
cache able to run every prefill the open promises (q38fn W25's proof: same program count, no miss at real lengths).

One open per configuration (lanes x max_ctx, NC95_KV_PAGED, NC95_DSA_RT_WIDTH as set by the caller), through the
server's own device backend (tools/nc95_vllm.NC95DeviceBackend: 1 lane = SpecDecoder + Decoder, 2+ lanes = each
lane's SpecDecoder + the LaneSpecDecoder + Decoder; prefix cache per NC95_VLLM_PREFIX_CACHE, default on, so the
rollback warm too), so the decode forms warmed are the served ones:
  1. the serving open with the targeted warm (misses forbidden after it): its width-warm wall and program counts
     (entries before / after the targeted width warm, and at the open's end);
  2. today's full width warm (the whole DSA layer per (form, width)) on lane 0's state, misses still forbidden: a
     program the targeted warm did not make raises here. Pass: no miss and 0 new entries;
  3. real prefills with misses forbidden: per lane a cold prefill then continuations at the given lengths, off the
     8192-row grid (every pass of plan_continue: forms, widths, the paged pool's rows when on). Pass: no miss and the
     entry count unchanged after every prefill.
  2b. (only when 2 failed on a forbidden miss) the gap list: the full warm per (form, width) with misses forbidden; each combo that
     misses records its first missing op, then runs with misses allowed (its new entries), so one run lists every
     combo with a gap; 3 then runs on the filled cache (prefills beyond the full warm). Any other failure (e.g. out
     of memory) is recorded and ends the listing. Steps 2 / 2b run with the embedding table released, as the open's
     warm does, unless the open kept it in place (N38 table_kept); it is uploaded again before 3.
--full: the reference arm (the open runs today's full warm). The open's total ("programs") is printed for comparison with a logged full-warm open of the same configuration
(e.g. int_gate's 262k open); since 2 proves targeted >= full on the width programs, an equal total proves the sets
are equal.

    python n52_warm_proof.py --max-ctx 262144 --lanes 1 --out f.json
"""

import argparse
import json
import re
import time

from models.demos.blackhole.nc95.tools.common import load_avg

TOKENS = "/data/q38fn-ws/validation/nc95-n43/tokens_262k.json"


MISS = "cache misses are forbidden"


def op_name(err: str) -> str:
    """the op of a forbidden-miss error ('Device operation "SliceDeviceOperation": program cache miss ...')"""
    m = re.search(r'Device operation \\?"([A-Za-z0-9_:]+)\\?"', err)
    return m.group(1) if m else err[:120]


def gaps(m, mesh, wd, st, seg, combos, mtp, ent):
    """every (form, width) of today's full warm one at a time, misses forbidden: a miss records its op (the first
    one of that combo), then the combo runs again with misses allowed (its new entries: every program it lacked) and
    misses are forbidden again. Then the whole full warm once more, misses forbidden (0 new entries expected)."""
    import ttnn

    rows, t0 = [], time.time()
    for (F, W), a in sorted(combos.items()):
        e0 = ent()
        try:
            wd(m, st, seg, {(F, W): a}, mtp, full=True)
            ttnn.synchronize_device(mesh)
            continue
        except Exception as e:  # noqa: BLE001
            if MISS not in repr(e):  # not a forbidden miss (e.g. out of memory): record it and stop listing
                m.masks.clear()
                rows.append({"F": F, "W": W, "a": a, "op": None, "error": repr(e)[:400], "new_entries": ent() - e0})
                break
            op = op_name(repr(e))
        m.masks.clear()
        mesh.set_program_cache_misses_allowed(True)
        fill = None
        try:
            wd(m, st, seg, {(F, W): a}, mtp, full=True)
            ttnn.synchronize_device(mesh)
        except Exception as e:  # noqa: BLE001  (the fill itself failed: recorded, the listing stops)
            fill = repr(e)[:400]
            m.masks.clear()
        finally:
            mesh.set_program_cache_misses_allowed(False)
        rows.append({"F": F, "W": W, "a": a, "op": op, "new_entries": ent() - e0})
        if fill:
            rows.append({"F": F, "W": W, "a": a, "op": None, "error": fill, "new_entries": 0})
            break
    m.reset_state(st)
    e0, err = ent(), None
    try:
        wd(m, st, seg, combos, mtp, full=True)
        ttnn.synchronize_device(mesh)
    except Exception as e:  # noqa: BLE001
        err = repr(e)[:400]
        m.masks.clear()
    m.reset_state(st)
    ops = {}
    for r in rows:
        if r["op"] is not None:
            ops[r["op"]] = ops.get(r["op"], 0) + 1
    other = [r["error"] for r in rows if r["op"] is None]
    return {"rows": rows, "summary": {"other_error": other[0] if other else None,
                                      "combos_missing": sum(r["op"] is not None for r in rows), "combos": len(combos),
                                      "first_miss_ops": ops,
                                      "new_entries": sum(r["new_entries"] for r in rows), "s": round(time.time() - t0, 2),
                                      "full_again_new_entries": ent() - e0, "full_again_error": err}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-ctx", type=int, default=262144)
    ap.add_argument("--lanes", type=int, default=1)
    ap.add_argument("--tokens", default=TOKENS)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--lift-lane-cap", action="store_true",
                    help="stand-in for N54 S3 (as tools/n38_open_probe): allow --max-ctx above model.LANE_MAX_CTX with 2+ "
                         "lanes (the target shape: 2 x 262144 on the paged pool)")
    ap.add_argument("--full", action="store_true", help="reference arm: the open runs today's full width warm (its "
                    "program total is the one the targeted open must equal); steps 2 and 3 run the same")
    ap.add_argument("--seqs", nargs="+", default=["4088,249991", "1016,32760,131063"],
                    help="prompt sequences, each comma-separated cumulative lengths (a cold prefill, then continuations "
                         "on the same state); the state is reset between sequences. Lane l > 0: each length minus "
                         "37 * l from the corpus offset 1000 * l, capped by the lane's context. Default: the longest "
                         "jump first (every width early), then W25's other lengths")
    a = ap.parse_args()
    import os

    out = {"args": vars(a), "load_start": load_avg(), "env": {k: v for k, v in os.environ.items() if k.startswith("NC95_")},
           "ok": False}
    t_all = time.time()
    from models.demos.blackhole.nc95.tt import runtime as R

    mesh = R.open_mesh(2, trace_region_size=R.TRACE_MB << 20)
    from models.demos.blackhole.nc95.tools import nc95_vllm as NV
    from models.demos.blackhole.nc95.tt import model as MD
    from models.demos.blackhole.nc95.tt import serving as S

    ent = lambda: int(mesh.num_program_cache_entries())  # noqa: E731
    toks = json.load(open(a.tokens))[0]["tokens"]
    wd = S.warm_dsa_widths
    seen = {}

    def spy(m, st, seg, combos, mtp, full=False):
        e0, t0 = ent(), time.time()
        r = wd(m, st, seg, combos, mtp, full=full or a.full)
        import ttnn

        ttnn.synchronize_device(mesh)
        seen.update({"combos": len(combos), "forms": len({F for F, _ in combos}), "widths": len({W for _, W in combos}),
                     "entries_before": e0, "entries_after": ent(), "s": round(time.time() - t0, 2), "full": full or a.full})
        return r

    try:
        if a.lift_lane_cap:
            MD.LANE_MAX_CTX = max(MD.LANE_MAX_CTX, a.max_ctx)
        out["lane_max_ctx"] = MD.LANE_MAX_CTX
        m = MD.NC95Device(mesh, max_ctx=a.max_ctx, load_mtp=True, load_head=True, lanes=a.lanes)
        S.warm_dsa_widths = spy
        try:
            be = NV.NC95DeviceBackend(m, a.lanes, a.depth, True, seg=None, open_serving=True)
        finally:
            S.warm_dsa_widths = wd
        info = be.serving
        out["serving"] = info
        out["decoders"] = sorted({type(d).__name__ for d in list(be.one or []) + [be.multi] + list(be.plain) if d})
        out["open"] = {k: info.get(k) for k in ("open_s", "forms_s", "dsa_s", "dsa_combos", "dsa_widths", "programs",
                                                "decode_s", "record_s", "rollback_warm_s", "keep_front_warm", "seg",
                                                "forbidden", "rt_width", "trace_resident", "max_ctx", "lanes")}
        out["open"]["dsa_widths"] = len(info.get("dsa_widths") or [])
        out["targeted"] = dict(seen)
        out["entries_open"] = ent()
        print("open", json.dumps(out["open"]), "targeted", json.dumps(out["targeted"]), flush=True)
        assert info.get("forbidden"), "the proof needs misses forbidden after the open"
        assert bool(seen.get("full")) == a.full, ("the open's width warm is not the arm's", seen)
        # 2. today's full width warm, misses forbidden
        states = be.states
        st0, seg = states[0], info["seg"]
        mtp = "mtp" in st0 and m.mtp is not None
        # the open's warm ran with the embedding table released unless N38 kept it in place (wp3 D, 12-25: with the
        # table resident the full warm ran out of DRAM at 131k x 2 pool on): the same here, uploaded again after
        emb = getattr(m, "emb_dev", None)
        rel = emb is not None and emb.resident and not (info.get("table_kept") or {}).get("kept")
        out["table_released_for_warm"] = bool(rel)
        if rel:
            emb.release()
        try:
            e0, t0, err = ent(), time.time(), None
            try:
                wd(m, st0, seg, S.dsa_combos(m, st0, seg), mtp, full=True)
                import ttnn

                ttnn.synchronize_device(mesh)
            except Exception as e:  # noqa: BLE001  (a forbidden miss, or another failure: gaps() tells them apart)
                err = repr(e)[:400]
            m.masks.clear()
            m.reset_state(st0)
            out["full_after"] = {"new_entries": ent() - e0, "error": err, "s": round(time.time() - t0, 2),
                                 "miss": bool(err) and MISS in err}
            print("full warm after targeted", json.dumps(out["full_after"]), flush=True)
            if err and MISS in err:  # 2b. every gap: per (form, width), misses forbidden; a miss -> its op, then the
                out["gaps"] = gaps(m, mesh, wd, st0, seg, S.dsa_combos(m, st0, seg), mtp, ent)  # combo filled
                print("gaps", json.dumps(out["gaps"]["summary"]), flush=True)
        finally:
            if rel:
                emb.upload()
        # 3. real prefills (cold + continuations), misses forbidden
        cap = m.cache_rows()
        out["prefills"] = []
        for seq in a.seqs:
            for l, st in enumerate(states):
                m.reset_state(st)
                base = 1000 * l
                lens = [min(int(n) - 37 * l, cap - 64) for n in seq.split(",")]
                lens = [n for i, n in enumerate(lens) if n > 0 and (i == 0 or n > lens[i - 1])]
                for n in lens:
                    e0, t0, err = ent(), time.time(), None
                    p0 = st["pos"]
                    try:
                        m.prefill(toks[base: base + n], st, mtp=True)
                    except Exception as e:  # noqa: BLE001
                        err = repr(e)[:400]
                    rec = {"lane": l, "from": p0, "to": n, "new_entries": ent() - e0, "error": err,
                           "s": round(time.time() - t0, 2)}
                    out["prefills"].append(rec)
                    print("prefill", json.dumps(rec), flush=True)
                    if err:
                        break
                m.reset_state(st)
        fa = out["full_after"]
        out["proof"] = {"no_miss_full_warm": fa["error"] is None and fa["new_entries"] == 0,
                        "no_miss_prefills": all(r["error"] is None and r["new_entries"] == 0 for r in out["prefills"]),
                        "prefills_ran": len(out["prefills"]) >= len(states)}
        out["ok"] = all(out["proof"].values())
    finally:
        R.close_mesh(mesh)
    out["wall_s"] = round(time.time() - t_all, 1)
    out["load_end"] = load_avg()
    json.dump(out, open(a.out, "w"), indent=1)
    print("N52 warm proof", "PASS" if out["ok"] else "FAIL", json.dumps(out.get("proof")), "programs",
          out.get("open", {}).get("programs"), "width warm", json.dumps(out.get("targeted")), flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
