# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N29 coverage count (card, eager): per plain and speculative step, the Python-level calls of dsmm.shard_x (the
to_memory_config activation programs), producer shards taken by a DS linear (Ops.ds_take hits), producer shards freed
untaken (ds_drop), DS linears, and gdp_commit / settle programs.

    python models/demos/blackhole/nc95/tools/n29_count.py --prompts P.json --id capital --out count.json
"""

import argparse
import json
from collections import Counter

from models.demos.blackhole.nc95.tt import runtime as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--id", default="capital")
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    p = next(p for p in json.load(open(a.prompts)) if p["id"] == a.id)
    toks = p["tokens"]
    mesh = R.open_mesh(2, trace_region_size=R.TRACE_MB << 20)
    from models.demos.blackhole.nc95.tt import dsmm, ops as O
    from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
    from models.demos.blackhole.nc95.tt.fused import gdp_commit, linears
    from models.demos.blackhole.nc95.tt.model import NC95Device

    C = Counter()

    def wrap(mod, name, key, pred=None):
        f = getattr(mod, name)

        def g(*args, **kw):
            r = f(*args, **kw)
            if pred is None or pred(r):
                C[key] += 1
            return r

        setattr(mod, name, g)

    wrap(dsmm, "shard_x", "shard_x")
    wrap(dsmm, "linear", "ds_linear")
    wrap(linears, "run", "linears")  # wqkvz and wdb, or the MoE's down and gate, in one program
    wrap(gdp_commit, "run", "gdp_commit")
    wrap(O.Ops, "ds_take", "take_hit", lambda r: r is not None)
    drop = O.Ops.ds_drop

    def ds_drop(self):
        C["dropped"] += len(self._ds_att)
        return drop(self)

    O.Ops.ds_drop = ds_drop
    out = {"id": a.id}
    try:
        m = NC95Device(mesh, max_ctx=2048, load_mtp=True)
        st = m.new_state(mtp=True)
        dec, spec = Decoder(m, st, use_trace=False), SpecDecoder(m, st, use_trace=False)
        m.reset_state(st)
        t0, g_last = m.prefill(toks, st, mtp=True)
        P = len(toks)
        gen = [t0]
        drafts = spec.start(g_last, P)
        steps = []
        for i in range(a.steps):
            C.clear()
            emitted, drafts = spec.step(gen[-1], drafts, P + len(gen) - 1)
            gen += emitted
            steps.append(("spec", dict(C)))
        for i in range(a.steps):
            C.clear()
            gen.append(int(dec.step([gen[-1]], P + len(gen) - 1)[0]))
            steps.append(("plain", dict(C)))
        out["steps"] = steps
        for s in steps:
            print(json.dumps(s), flush=True)
    finally:
        R.close_mesh(mesh)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
