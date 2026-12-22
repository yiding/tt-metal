# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N34 / N35 check of tt/prefix_cache.DeviceOps.rollback after a device-accept speculative step with the N29 folded
commit (simulator-sized, no cards). One arm per process: NC95_COMMIT_FOLD is read at import, so run the tool once with
the default (fold on) and once with NC95_COMMIT_FOLD=0, then `--cmp off.json on.json`.

Per case (block subset with a GDP layer, the MTP drafter, the LM head; greedy, eager units): the prompt's post-prefill
state is restored from host copies, then start, two speculative steps (the second verify folds the first's commit),
then DeviceOps.rollback(lane, a) for every verify row a (a <= accepted = the prefix cache's overshoot case; larger a
are snapshot rows too), then one more speculative step from row a. Recorded per case: whether rollback raised the N29
assertion on the pending state (it is then retried after gdp.settle: what N35's fix does inside rollback), the bytes
of S and the window of every GDP state after the rollback and after the next step, and the next step's tokens.
--lanes 2: a LaneSpecDecoder of two lanes; lane 0 is rolled back while lane 1's commit is still pending; case "none"
(no rollback) gives lane 1's reference: its next step must be the same in every case and arm.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so python .../n34_rollback_sim.py --out on.json
    NC95_COMMIT_FOLD=0 TT_METAL_SIMULATOR=... python .../n34_rollback_sim.py --out off.json
    python .../n34_rollback_sim.py --cmp off.json on.json
"""

import argparse
import hashlib
import json
import os
import sys
import time

import torch

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


def cmp(fa, fb):
    a, b = json.load(open(fa)), json.load(open(fb))
    out = {"a": fa, "b": fb, "fold": [a["fold"], b["fold"]], "cases": {}}
    ok = a["args"]["lanes"] == b["args"]["lanes"] and set(a["cases"]) == set(b["cases"]) and len(a["cases"]) > 0
    for k in a["cases"]:
        x, y = a["cases"][k], b["cases"].get(k, {})
        r = {f: x.get(f) == y.get(f) for f in ("acc", "after_rollback", "next_tokens", "after_next")}
        r["raised"] = [x.get("raised"), y.get("raised")]
        out["cases"][k] = r
        ok &= all(v for f, v in r.items() if f != "raised")
    if a["args"]["lanes"] == 2:  # lane 1: the same next step in every case (rolling back lane 0 does not touch it)
        for f in (a, b):
            l1 = {json.dumps([c["next_tokens"][1], c["after_next"]["lane1"]]) for c in f["cases"].values()}
            out[f"lane1_same_{f['fold']}"] = len(l1) == 1
            ok &= len(l1) == 1
    out["ok"] = bool(ok)
    print(json.dumps(out, indent=1))
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--cmp", nargs=2)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--blocks", type=int, nargs="*", default=[0])
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--max-ctx", type=int, default=256)
    ap.add_argument("--lanes", type=int, default=1, choices=[1, 2])
    ap.add_argument("--seg", type=int, default=64)
    a = ap.parse_args()
    if a.cmp:
        sys.exit(cmp(*a.cmp))
    from models.demos.blackhole.nc95.tools.common import load_avg
    from models.demos.blackhole.nc95.tt import runtime as R

    toks = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"]
    prompts = [toks[: a.prompt_len], toks[500 : 500 + a.prompt_len - 3]][: a.lanes]
    out = {"args": vars(a), "fold": os.environ.get("NC95_COMMIT_FOLD", "1") != "0", "load_start": load_avg(), "cases": {}}
    mesh = R.open_mesh(a.tp)
    import ttnn

    from models.demos.blackhole.nc95.tt import gdp
    from models.demos.blackhole.nc95.tt.decode import SpecDecoder
    from models.demos.blackhole.nc95.tt.model import NC95Device
    from models.demos.blackhole.nc95.tt.prefix_cache import DeviceOps
    from models.demos.blackhole.nc95.tt.prefix_store import gdp_states

    def h(t):
        return [hashlib.sha1(ttnn.to_torch(d).contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()[:16]
                for d in ttnn.get_device_tensors(t)]

    def gdp_bytes(st):
        with gdp._inside():  # read S / win as they are (a pending state included); no settle
            return [{"S": h(dict.__getitem__(s, "S")), "win": h(dict.__getitem__(s, "win"))} for s in gdp_states(m, st)]

    t_all = time.time()
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, blocks=a.blocks, load_mtp=True, load_head=True, lanes=a.lanes)
        assert any(L["kind"] == "gdp" for L in m.layers.values()), "the block subset needs a GDP layer"
        states = [m.new_state(mtp=True) for _ in range(a.lanes)]
        ops = DeviceOps(m, states, a.seg)
        base = []
        for l, st in enumerate(states):  # the post-prefill state of each lane, kept on the host (restored per case)
            m.reset_state(st)
            t0, g_last = m.prefill(prompts[l], st, seg=a.seg, mtp=True)
            base.append((t0, g_last, ops.save_gdp(l)[0], ops.save_kv(l, len(prompts[l]) + 8)))
        one = [SpecDecoder(m, st, use_trace=False) for st in states]
        if a.lanes == 1:
            dec = one[0]
        else:
            from models.demos.blackhole.nc95.tt.lanes import LaneSpecDecoder

            dec = LaneSpecDecoder(m, states, use_trace=False)
        assert dec.dev, "device accept is off (NC95_SPEC_DEV / NC95_COMMIT_FUSED)"
        out["fold_active"] = bool(dec.fold)
        ops.on_change = lambda lane: setattr(dec, "_dev_next", None)
        k = dec.k
        for case in ["none"] * (a.lanes == 2) + [str(x) for x in range(k + 1)]:
            tc = time.time()
            gens, drafts, pos = [], [], []
            for l, st in enumerate(states):
                t0, g_last, hg, kv = base[l]
                ops.restore_gdp(l, hg)
                ops.restore_kv(l, kv)
                st["pos"] = len(prompts[l])
                gens.append([t0])
                drafts.append(one[l].start(g_last, len(prompts[l])))
                pos.append(len(prompts[l]))
            acc = []
            for _ in range(2):
                if a.lanes == 1:
                    em, nx = dec.step(gens[0][-1], drafts[0], pos[0])
                    em, nx = [em], [nx]
                else:
                    em, nx = dec.step([g[-1] for g in gens], drafts, pos)
                p2 = list(pos)
                acc.append([len(e) - 1 for e in em])
                for l in range(a.lanes):
                    gens[l] += em[l]
                    pos[l] += len(em[l])
                drafts = nx
            r = {"acc": acc, "raised": None}
            if case != "none":
                ra = int(case)
                try:
                    ops.rollback(0, ra)
                    r["raised"] = False
                except AssertionError as e:
                    r["raised"] = str(e)[:120]
                    gdp.settle(gdp_states(m, states[0]))
                    ops.rollback(0, ra)
                # lane 0 now covers rows up to p2 + ra; next token: the target's row ra if emitted, else any token
                emitted = gens[0][len(gens[0]) - (acc[-1][0] + 1):]
                keep = len(gens[0]) - len(emitted) + min(ra, acc[-1][0]) + 1
                gens[0] = gens[0][:keep]
                pos[0] = p2[0] + ra + 1
                drafts[0] = [gens[0][-1]] * k
                ops.on_change(0)
            else:
                dec._dev_next = None  # the same host inputs as the rollback cases
            # lane 0 only: lane 1 may still be pending in the fold arm (its raw S / win are then the verify's last row);
            # lane 1 is checked through its next step. Case "none": nothing rolled back, nothing to read.
            r["after_rollback"] = None if case == "none" else {"lane0": gdp_bytes(states[0])}
            if a.lanes == 1:
                em, _ = dec.step(gens[0][-1], drafts[0], pos[0])
                em = [em]
            else:
                em, _ = dec.step([g[-1] for g in gens], drafts, pos)
            r["next_tokens"] = [list(map(int, e)) for e in em]
            gdp.settle([s for st in states for s in gdp_states(m, st)])  # the committed state, both arms alike
            r["after_next"] = {f"lane{l}": gdp_bytes(st) for l, st in enumerate(states)}
            r["case_s"] = round(time.time() - tc, 1)
            out["cases"][case] = r
            print("case", case, json.dumps({x: r[x] for x in ("acc", "raised", "next_tokens", "case_s")}), flush=True)
    finally:
        out["wall_s"] = round(time.time() - t_all, 1)
        out["load_end"] = load_avg()
        if a.out:
            json.dump(out, open(a.out, "w"), indent=1)
        R.close_mesh(mesh)


if __name__ == "__main__":
    main()
