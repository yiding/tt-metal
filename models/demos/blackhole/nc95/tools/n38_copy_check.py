# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N38 copy-mode card check (coordinator 12-25, after soak run 4's bsy / bsy_solo token difference): does copying a
point out of a lane that is decoding change that lane, and is the branch it starts the same as a cold one?

One open of the server's backend (n38_target_run.open_target: NC95DeviceBackend, packed lanes on the shared paged
pool, the prefix cache from NC95_VLLM_PREFIX_CACHE). Run it with the expert cache OFF (every expert resident: no
cache state can differ between arms) for the gate, and with it on for information. Arms, one after the other, each
from a clean state (every lane forgotten by the prefix cache and reset, the host store emptied):

  none   source S (greedy, MTP) on lane 0: prefill, --before steps alone, then --after steps alone
  copy   the same, and after --before steps the branch B = S + tail prefilled on lane 1 while lane 0 is decoding
         (the cache picks "copy": lane 0's point copied out to the host, restored into lane 1); then --after steps
         of both lanes (greedy)
  cold   the same as copy with the branch prefilled cold (the cache's copy mode off for that one prefill)

S is --src's first --src-rows tokens: past the 8192-row grid, so the branch's longest point is S's prompt end (off
grid, its drafter row rewritten: the "on" cache) and the grid point 8192 below it (drafter row exact: "strict", where a
restored prefill is bitwise the cold one; N34 / N48). The tail is --tail's tokens (no BOS).

Checked (bitwise; ids and every lane-0 row the decode wrote):
  source   lane 0's emitted ids and, after the last step, its KV rows [0, pos) (packed DSA KV + indexer keys per state,
           read through the row path) and small K / V, and its GDP states: identical over none / copy / cold. Lane
           count alone does not change them with the cache off (N54 gate g3_lanes4: b3 / b4 vs B=1 bitwise, pool on;
           R3 lanes.json: b2 vs B=1, pool off).
  rows     copy and cold: lane 1's KV rows [0, start) equal lane 0's (the copy's image restored = the source's rows;
           cold: the same tokens prefilled cold: equal where prefill is row-exact, reported). The MTP drafter's row
           start-1 is compared apart: a copy with drafter "rewrite" rewrites it for the branch's own next token (N34),
           so it must differ only there (c_off_on, 12-25: the one differing chunk / state was exactly this row's).
  cold     copy vs cold branch rows below the copy's start: equal (gated in both modes; coordinator 12-25), at one
           split: the cold branch is read once more at the copy's start (branch_rows_check)
  branch   copy vs cold: the branch's ids (gate under strict, where a restored prefill is bitwise the cold one; under
           "on" reported: the drafter row rewrite is held to N34's tolerance, as every host / lane restore).
  decision the copy arm's prefill decision is "copy" (start = 8192 under strict, S's end under on); cold's is "cold".

    /data/tools/tt-hw -n nc95-n38-copy hwguard.sh 1800 env NC95_KV_PAGED=1 NC95_KV_POOL_TOKENS=65536 \\
        NC95_VLLM_PREFIX_CACHE=strict python models/demos/blackhole/nc95/tools/n38_copy_check.py \\
        --prompts .../nc95-dp11/prompts.json --out c.json
--no-pool (coordinator 12-25): the pool-off server shape (flat per-lane caches, --lanes 2, NC95_KV_PAGED unset), where
the copy mode is active without a switch at --max-num-seqs 2.
Exit 0 pass, 3 fail.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback

from models.demos.blackhole.nc95.tools.common import load_avg

ARMS = ("none", "copy", "cold")


def _digest(t) -> str:
    """a host tensor (ttnn or torch) -> sha256 of its bits"""
    import torch

    if not isinstance(t, torch.Tensor):
        import ttnn

        t = ttnn.to_torch(t)
    t = t.contiguous()
    v = t.view(torch.int16) if t.element_size() == 2 else t.view(torch.int32) if t.element_size() == 4 else t
    return hashlib.sha256(v.numpy().tobytes()).hexdigest()[:16]


def _shards(h) -> list:
    import ttnn

    try:
        return list(ttnn.get_device_tensors(h))
    except Exception:  # noqa: BLE001 (a single-device host tensor)
        return [h]


def kv_digest(ops, lane: int, rows: int) -> dict:
    """lane's KV rows [0, rows) through the row path (tt/prefix_store.Transfers.save_kv: one replica; both cards'
    replicas are equal by N48's check): per staging chunk and DSA state, the live rows' digest; the small K / V. The
    last state is the MTP drafter's (prefix_store.dsa_states): its row rows-1 is digested apart ("drafter_last"),
    because a restored point's drafter row h-1 is rewritten for the new next token by design (decision drafter
    "rewrite", N34) and a cold prefill of another continuation writes it with that continuation's token."""
    import ttnn

    img = ops.save_kv(lane, rows)
    pl = img.tensors
    if not hasattr(pl, "chunks"):
        raise RuntimeError("the KV image is v1 whole tensors (no N48 row staging on this open): rows not comparable")
    out = {"rows": int(img.rows), "chunk": int(pl.chunk), "kv": [], "small": [_digest(t) for t in pl.small],
           "drafter_last": None}
    for kv_h, ik_h, lo, n in pl.chunks:
        live = min(int(n), rows - int(lo))
        kv, ik = ttnn.to_torch(kv_h), ttnn.to_torch(ik_h)
        nst = kv.shape[-2] // pl.chunk
        for j in range(nst):
            last = j == nst - 1 and int(lo) + live == rows  # the drafter state's chunk holding row rows-1
            m = live - 1 if last else live
            a = kv[..., j * pl.chunk : j * pl.chunk + m, :]
            b = ik[..., j * pl.chunk : j * pl.chunk + m, :]
            out["kv"].append([int(lo), j, _digest(a), _digest(b)])
            if last:
                r = j * pl.chunk + m
                out["drafter_last"] = [_digest(kv[..., r : r + 1, :]), _digest(ik[..., r : r + 1, :])]
    return out


def gdp_digest(ops, lane: int) -> list:
    host, _ = ops.save_gdp(lane)
    return [[_digest(s) for s in _shards(h)] for h in host]


def clean(be, m, lanes):
    """every lane forgotten by the prefix cache and reset, the host store emptied, the decoders' inputs dropped"""
    c = be.cache
    for l in lanes:
        if c is not None:
            c.forget(l)
        m.reset_state(be.states[l])
        be._state_changed(l)
    if c is not None:
        for k in list(c.store.entries):
            c.store._drop(k)
        c.kv_base = [None] * len(c.kv_base)


def steps(be, seqs: dict, n: int, eos: int) -> int:
    """n spec steps of every lane in seqs ({lane: seq}); greedy. Returns the steps run."""
    from models.demos.blackhole.nc95.tt.sampling import GREEDY

    for _ in range(n):
        req = {l: (s["gen"][-1], s["drafts"], s["P"] + len(s["gen"]) - 1, GREEDY) for l, s in seqs.items()}
        res = be.spec_step(req)
        for l, (e, nd) in res.items():
            s = seqs[l]
            s["drafts"] = nd
            s["raw"].extend(int(t) for t in e)
            s["verify"] = (req[l][2], len(e) - 1)
            s["gen"].extend(int(t) for t in e)
            s["steps"].append(len(e))
    return n


def prefill(be, lane, tokens, cold=False, chunked=True):
    """the server's prefill of a whole prompt on `lane` (chunks of seg rows, then the final pass; chunked False: one
    call, as the pool-off server prefills whole prompts); cold: the cache's copy mode off for this prefill (nothing
    else reachable: the branch prefills cold)"""
    from models.demos.blackhole.nc95.tt.sampling import GREEDY

    c = be.cache
    keep = c.copy_lanes if c is not None else None
    if cold and c is not None:
        c.copy_lanes = False
    try:
        P, seg = len(tokens), be.seg
        stop = seg
        while chunked and stop < P:
            be.prefill_chunk(lane, tokens, stop)
            stop += seg
        t0, _, nxt = be.prefill(lane, tokens, GREEDY, True, False)
    finally:
        if c is not None:
            c.copy_lanes = keep
    d = dict(getattr(be, "last_prefix", None) or {})
    d.pop("copies", None)
    d.pop("shared_chunks", None)
    return {"P": P, "gen": [int(t0)], "raw": [int(t0)], "drafts": nxt, "verify": None, "steps": [], "prefix": d}


def run_arm(be, m, a, arm, S, B, at=None) -> dict:
    """one arm (module doc); at: the copy arm's branch start, where the cold branch is read once more ("at"), so both
    branches are digested at one split (the drafter's row at-1 apart in both)"""
    ch = not getattr(a, "no_pool", False)
    from models.demos.blackhole.nc95.tools.common import EOS

    clean(be, m, range(a.lanes))
    t0 = time.time()
    src = prefill(be, 0, S, chunked=ch)
    steps(be, {0: src}, a.before, EOS)
    br = None
    if arm in ("copy", "cold"):
        br = prefill(be, 1, B, cold=arm == "cold", chunked=ch)
        steps(be, {0: src, 1: br}, a.after, EOS)
    else:
        steps(be, {0: src}, a.after, EOS)
    ops = be.cache.ops
    pos0 = src["P"] + len(src["gen"]) - 1  # rows the decode wrote and kept (the last token is pending)
    out = {"arm": arm, "source": {"ids": src["gen"], "steps": src["steps"], "prefix": src["prefix"], "pos": pos0,
                                   "kv": kv_digest(ops, 0, pos0), "gdp": gdp_digest(ops, 0)}}
    if br is not None:
        st = int(br["prefix"].get("start") or 0) or len(S)
        out["branch"] = {"ids": br["gen"], "steps": br["steps"], "prefix": br["prefix"], "rows_at": st,
                         "kv": kv_digest(ops, 1, st), "src_kv": kv_digest(ops, 0, st)}
        if at and int(at) != st:
            out["branch"]["at"] = {"rows": int(at), "kv": kv_digest(ops, 1, int(at))}
    out["s"] = round(time.time() - t0, 2)
    for l, s in ((0, src), (1, br)):  # the server's hand-back (the next arm's clean drops what the cache keeps)
        if s is not None:
            be.release(l, emitted=s["gen"], raw=s["raw"], verify=s["verify"])
    return out


def run_arms(be, m, a, S, B) -> list:
    """every arm in ARMS order; the cold arm reads its branch once more at the copy arm's start"""
    out, at = [], None
    for arm in ARMS:
        out.append(run_arm(be, m, a, arm, S, B, at=at if arm == "cold" else None))
        if arm == "copy":
            at = out[-1]["branch"]["rows_at"]
    return out


def rows_below(d: dict, start: int) -> list:
    """the digests of the whole chunks of rows below `start` (entries [first row, state, kv, ik])"""
    c = int(d.get("chunk") or 1024)
    return [x for x in d["kv"] if x[0] + c <= start]


def _same_read(x: dict, y: dict) -> bool:
    """two reads of the same rows: every digest, the drafter's last row, the small K / V"""
    return (x["kv"] == y["kv"] and x.get("drafter_last") == y.get("drafter_last")
            and x.get("small") == y.get("small"))


def branch_rows_check(cp: dict, cd: dict, sp: dict | None = None, sd: dict | None = None) -> dict:
    """the copy branch's rows [0, start) == the cold branch's (gated in both modes), compared at ONE split: the copy's
    start. A read at r rows digests the drafter state's chunk holding row r-1 without that row (kv_digest), so reads at
    different row counts digest different row sets and are not comparable chunk by chunk (r4 c_flat_strict, 12-25: the
    copy read at 8192 left row 8191 out of the drafter chunk 7168, the cold read at 8392 kept it in: one false
    difference). How, in order:
      same     the cold branch was read at the copy's start (its own start, or the "at" read): every digest, the
               drafter's row start-1 (both hold the branch's own next token) and the small K / V
      whole    the copy read has no drafter_last (run 1's tool digested every chunk whole): the whole chunks below the
               start
      chain    otherwise (reads at different rows, no "at" read: r4), from sp / sd, the copy / cold arms' sources: the
               copy == its source read at the start (all digests, the drafter row included); the two arms' sources
               equal (read at their end, the same pos); the cold branch == its source in every whole chunk below the
               start, and those chunks cover [0, start). A lane's two reads are of one state (no step between them)."""
    st = int(cp["rows_at"])
    if int(cd["rows_at"]) == st or int((cd.get("at") or {}).get("rows", -1)) == st:
        other = cd["kv"] if int(cd["rows_at"]) == st else cd["at"]["kv"]
        return {"ok": _same_read(cp["kv"], other), "rows": st, "digests": len(cp["kv"]["kv"]), "how": "same"}
    if cp["kv"].get("drafter_last") is None:
        a, b = rows_below(cp["kv"], st), rows_below(cd["kv"], st)
        return {"ok": bool(a) and a == b, "rows": st, "digests": len(a), "how": "whole"}
    out = {"ok": False, "rows": st, "how": "chain"}
    if sp is None or sd is None:
        out["why"] = "reads at different rows and no sources"
        return out
    c = int(cp["kv"].get("chunk") or cd["kv"].get("chunk") or 1024)
    below = rows_below(cd["kv"], st)
    parts = {"copy_is_source": _same_read(cp["kv"], cp["src_kv"]),
             "sources_equal": sp["kv"] == sd["kv"] and sp["pos"] == sd["pos"] and int(sp["pos"]) >= st,
             "cold_is_source": bool(below) and below == rows_below(cd["src_kv"], st),
             "covers": st % c == 0 and int(cd["rows_at"]) > st
                       and {x[0] for x in below} == set(range(0, st, c)),
             "small": cp["kv"].get("small") == cd["kv"].get("small")}
    out.update(parts=parts, ok=all(parts.values()), digests=len(below))
    return out


def compare(res: dict, mode: str) -> dict:
    """the checks of the module doc; mode: the prefix cache's (strict gates the branch ids)"""
    by = {r["arm"]: r for r in res}
    chk = {}
    ref = by["none"]["source"]
    for arm in ("copy", "cold"):
        s = by[arm]["source"]
        first = next((i for i, (x, y) in enumerate(zip(ref["ids"], s["ids"])) if x != y), None)
        chk[f"source_ids_{arm}"] = {"ok": s["ids"] == ref["ids"], "first_diff": first}
        chk[f"source_rows_{arm}"] = {"ok": s["kv"] == ref["kv"] and s["pos"] == ref["pos"],
                                     "kv_diff": [x for x, y in zip(s["kv"]["kv"], ref["kv"]["kv"]) if x != y][:4],
                                     "small_ok": s["kv"]["small"] == ref["kv"]["small"]}
        chk[f"source_gdp_{arm}"] = {"ok": s["gdp"] == ref["gdp"],
                                    "diff": [i for i, (x, y) in enumerate(zip(s["gdp"], ref["gdp"])) if x != y][:8]}
    cp, cd = by["copy"]["branch"], by["cold"]["branch"]
    chk["decision_copy"] = {"ok": cp["prefix"].get("mode") == "copy", "got": cp["prefix"]}
    chk["decision_cold"] = {"ok": cd["prefix"].get("mode") == "cold", "got": cd["prefix"]}
    # every row below h equal; the drafter's row h-1 equal too when the decision kept it ("ok"), else rewritten
    dr_same = cp["kv"].get("drafter_last") == cp["src_kv"].get("drafter_last")
    chk["copy_rows_equal_source"] = {"ok": cp["kv"]["kv"] == cp["src_kv"]["kv"]
                                     and (dr_same or cp["prefix"].get("drafter") == "rewrite"),
                                     "rows": cp["rows_at"], "drafter_last_same": dr_same,
                                     "drafter": cp["prefix"].get("drafter")}
    chk["copy_rows_equal_cold"] = branch_rows_check(cp, cd, by["copy"]["source"], by["cold"]["source"])
    first = next((i for i, (x, y) in enumerate(zip(cp["ids"], cd["ids"])) if x != y), None)
    chk["branch_ids"] = {"ok": cp["ids"] == cd["ids"] or mode != "strict", "same": cp["ids"] == cd["ids"],
                         "first_diff": first, "gated": mode == "strict"}
    chk["cold_rows_equal_source"] = {"info": cd["kv"]["kv"] == cd["src_kv"]["kv"],  # reported
                                     "drafter_last_same": cd["kv"].get("drafter_last") == cd["src_kv"].get("drafter_last")}
    return chk


def open_flat(a):
    """the server's pool-off shape (NC95_KV_PAGED unset: flat per-lane caches, at most FLAT_MAX_LANES lanes): mesh +
    NC95Device(lanes, max_ctx for --max-ctx) + NC95DeviceBackend, as n38_target_run.open_target without the pool.
    Returns (mesh, m, be, info)."""
    from models.demos.blackhole.nc95.tools import n38_target_run as TR
    from models.demos.blackhole.nc95.tools import nc95_vllm as V
    from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
    from models.demos.blackhole.nc95.tt import model as M
    from models.demos.blackhole.nc95.tt import runtime as R

    if core.kv_paged():
        raise RuntimeError("--no-pool with NC95_KV_PAGED=1: unset it for the flat (pool-off) caches")
    t0 = time.time()
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    lane_rows = core.max_ctx_for(a.max_ctx, a.lanes)
    m = M.NC95Device(mesh, max_ctx=lane_rows, lanes=a.lanes, load_mtp=True, paged_shared_blocks=None)
    be = V.NC95DeviceBackend(m, a.lanes, a.depth, True, grammar=a.grammar)
    info = {"lane_rows": lane_rows, "pool": None, "seg": be.seg, "packed": bool(getattr(be, "packed", False)),
            "open_s": round(time.time() - t0, 2), "view": TR.view(mesh), "load": load_avg()}
    return mesh, m, be, info


def main(argv=None) -> int:
    from models.demos.blackhole.nc95.tools import n38_target_run as TR

    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help="validation/nc95-dp11/prompts.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--src", default="ctx32k")
    ap.add_argument("--src-rows", type=int, default=8192 + 200)
    ap.add_argument("--tail", default="capital")
    ap.add_argument("--before", type=int, default=16, help="source steps before the branch")
    ap.add_argument("--after", type=int, default=40, help="steps after it (both lanes)")
    ap.add_argument("--arms", nargs="*", default=list(ARMS), choices=ARMS)
    ap.add_argument("--lanes", type=int, default=4)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--pool", type=int, default=65536)
    ap.add_argument("--trace-mb", type=int, default=64)
    ap.add_argument("--grammar", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--fit-check", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--no-pool", action="store_true",
                    help="the pool-off server shape (flat per-lane caches, NC95_KV_PAGED unset); --lanes <= 2")
    ap.add_argument("--max-ctx", type=int, default=16384, help="--no-pool: vLLM's max_model_len for the lane caches")
    a = ap.parse_args(argv)
    if a.no_pool and a.lanes > 2:
        ap.error("--no-pool: the flat caches serve at most 2 lanes")
    if set(ARMS) - set(a.arms):
        ap.error("the comparison needs every arm (none copy cold)")
    ps = {p["id"]: p for p in json.load(open(a.prompts))}
    for k in (a.src, a.tail):
        if k not in ps:
            ap.error(f"--prompts lacks {k}")
    if len(ps[a.src]["tokens"]) < a.src_rows:
        ap.error(f"{a.src} has {len(ps[a.src]['tokens'])} tokens < --src-rows {a.src_rows}")
    S = list(ps[a.src]["tokens"][: a.src_rows])
    B = S + list(ps[a.tail]["tokens"][1:])
    out = {"args": {k: v for k, v in vars(a).items() if k != "out"}, "load_start": load_avg(), "error": None,
           "env": {k: v for k, v in os.environ.items() if k.startswith("NC95") or k.startswith("TT_METAL_PINNED")},
           "P": {"S": len(S), "B": len(B)}}
    t0 = time.time()
    mesh = m = be = None
    try:
        mesh, m, be, info = open_flat(a) if a.no_pool else TR.open_target(a)
        out["open"] = info
        out["prefix_cache"] = be.cache_mode
        if be.cache is None:
            raise RuntimeError("the prefix cache is off (NC95_VLLM_PREFIX_CACHE=0): nothing to check")
        out["arms"] = run_arms(be, m, a, S, B)
        out["checks"] = compare(out["arms"], be.cache_mode)
        out["cache_on"] = getattr(m, "cache_path", None) is not None
    except Exception as e:  # noqa: BLE001 (recorded; the verdict fails)
        out["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        out["load_end"] = load_avg()
        out["wall_s"] = round(time.time() - t0, 1)
        if mesh is not None:
            try:
                TR.close_target(mesh, m, be)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
    chk = out.get("checks") or {}
    out["ok"] = out["error"] is None and bool(chk) and all(v.get("ok", True) for v in chk.values())
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print("n38 copy check", "PASS" if out["ok"] else "FAIL",
          json.dumps({k: v.get("ok", v.get("info")) for k, v in chk.items()}), out["error"], flush=True)
    return 0 if out["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
