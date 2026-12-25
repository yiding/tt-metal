# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N29 card check of the folded GDP commit across decoder switches (run once per NC95_COMMIT_FOLD arm, compare the
outputs with --compare): per prompt, reset + prefill, `--spec` speculative steps (greedy, device accept), then
`--plain` plain decode steps on the same state (spec -> plain: the pending commit is settled first), then the next
prompt reuses the state (reset after spec + plain). Runs under the N32 serving open (program-cache misses forbidden;
NC95_SERVE_OPEN=0 skips it). Records the token stream, the accepted counts and a hash of every
fused GDP state (S, window) at the end.

    python models/demos/blackhole/nc95/tools/n29_switch_check.py --prompts P.json --out fold1.json
    python models/demos/blackhole/nc95/tools/n29_switch_check.py --compare fold0.json fold1.json
"""

import argparse
import hashlib
import json

import torch

from models.demos.blackhole.nc95.tools.common import load_avg, serve_open
from models.demos.blackhole.nc95.tt import runtime as R


def state_hash(m, st):
    import ttnn

    from models.demos.blackhole.nc95.tt.decode import gdp_states

    h = hashlib.sha256()
    for s in gdp_states(m, st):
        for k in ("S", "win"):
            h.update(ttnn.to_torch(ttnn.get_device_tensors(s[k])[0]).float().numpy().tobytes())
    return h.hexdigest()[:16]


def compare(fa, fb):
    a, b = json.load(open(fa)), json.load(open(fb))
    ok = True
    for x, y in zip(a["items"], b["items"]):
        same = {k: x[k] == y[k] for k in ("gen", "accepted", "h_end")}
        ok &= all(same.values())
        print(x["id"], same, "fold:", a["fold"], b["fold"])
    print("ALL SAME" if ok and len(a["items"]) == len(b["items"]) else "DIFFER")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts")
    ap.add_argument("--out")
    ap.add_argument("--ids", nargs="*", default=None)
    ap.add_argument("--spec", type=int, default=24, help="speculative steps per prompt")
    ap.add_argument("--plain", type=int, default=16, help="plain steps after them")
    ap.add_argument("--max-ctx", type=int, default=0)
    ap.add_argument("--trace-mb", type=int, default=R.TRACE_MB)
    ap.add_argument("--compare", nargs=2)
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare)
    prompts = [p for p in json.load(open(a.prompts)) if a.ids is None or p["id"] in a.ids]
    need = max(len(p["tokens"]) for p in prompts) + 8 * a.spec + a.plain + 64
    max_ctx = a.max_ctx or (need + 1023) // 1024 * 1024
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    from models.demos.blackhole.nc95.tt import gdp
    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.model import NC95Device

    out = {"fold": gdp.COMMIT_FOLD, "args": vars(a), "load_start": load_avg(), "items": []}
    try:
        m = NC95Device(mesh, max_ctx=max_ctx, load_mtp=True)
        st = m.new_state(mtp=True)
        dec, spec = Decoder(m, st), SpecDecoder(m, st)
        serve_open(m, [st], [dec, spec], out=out)  # N32: warm everything, forbid misses (the switch's settle included)
        out["spec_fold"] = spec.fold
        for p in prompts:
            toks = p["tokens"]
            P = len(toks)
            m.reset_state(st)
            t0, g_last = m.prefill(toks, st, mtp=True)
            gen, acc = [t0], []
            drafts = spec.start(g_last, P)
            for _ in range(a.spec):
                emitted, drafts = spec.step(gen[-1], drafts, P + len(gen) - 1)
                acc.append(len(emitted) - 1)
                gen += emitted
            h_spec_pending = any(s.get("pend") is not None for s in spec.gdp)
            item = {"id": p["id"], "prompt_len": P, "pending_after_spec": h_spec_pending}
            for _ in range(a.plain):
                gen.append(int(dec.step([gen[-1]], P + len(gen) - 1)[0]))
            item.update(gen=gen, accepted=acc, h_end=state_hash(m, st))
            out["items"].append(item)
            print(p["id"], json.dumps({k: v for k, v in item.items() if k != "gen"}), flush=True)
        out["load_end"] = load_avg()
        dec.release()
        spec.release()
    finally:
        R.close_mesh(mesh)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
