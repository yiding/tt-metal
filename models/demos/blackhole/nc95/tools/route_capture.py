# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""What moe_route gets in the model, from teacher-forced 3-row steps of corpus texts (two cards, eager, without the
expert cache, so every layer takes the plain form): each MoE layer's logits in every step, its bias, and the slots and
weights that each card's call returned, so that a replay can prove that it is one. tools/route_rust_real.py replays it.

    run_py.sh route_capture --dir <oracle> --texts ifb195:0 long:0 --steps 40 --out x.json     # TEXT:SPAN of the corpus

Writes x.pt: logits [texts, steps, layers, 3, 512], bias [layers, 512], ids [.., 2 cards, 30], ws [.., 2, 30].
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg

ROWS = 3


class Recorder:
    """in place of moe_route.run: the call, with its inputs and outputs read back"""

    def __init__(self, module):
        self.module, self.real, self.calls = module, module.run, []

    def __enter__(self):
        self.module.run = self
        return self

    def __exit__(self, *_):
        self.module.run = self.real

    def __call__(self, logits, bias_rep, card_off, **more):
        import ttnn

        assert int(tuple(logits.shape)[-2]) == ROWS and more.get("remap") is None, (logits.shape, more.keys())
        cards = lambda t: torch.stack([ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)])  # noqa: E731
        x, bias = cards(logits), cards(bias_rep)
        assert torch.equal(x[0], x[1]) and torch.equal(bias[0], bias[1]), "the cards' logits or biases differ"
        out = self.real(logits, bias_rep, card_off, **more)
        self.calls.append((x[0, 0, 0], bias[0, 0, 0, 0], cards(out[1])[:, 0, 0, 0].to(torch.int32), cards(out[2])[:, 0, 0, :, 0]))
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="n43_oracle.py's output directory (corpus.json)")
    ap.add_argument("--texts", nargs="+", required=True, help="TEXT:SPAN, the assistant span whose rows are decoded")
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    C = {c["id"]: c for c in json.load(open(f"{a.dir}/corpus.json"))}
    todo = [(t.split(":")[0], C[t.split(":")[0]]["rows"][int(t.split(":")[1])]) for t in a.texts]
    for name, (r0, r1) in todo:
        assert r1 - r0 >= ROWS * a.steps, (name, r0, r1)
    max_ctx = (max(len(C[n]["tokens"]) for n, _ in todo) + 1023) // 1024 * 1024
    out = {"args": vars(a), "load_start": load_avg(), "texts": {}, "ok": False}
    from models.demos.blackhole.nc95.tt import runtime as RT

    t_all, got = time.time(), []
    mesh = RT.open_mesh(2)
    try:
        from models.demos.blackhole.nc95.tt.decode import Decoder
        from models.demos.blackhole.nc95.tt.fused import moe_route
        from models.demos.blackhole.nc95.tt.model import NC95Device

        m = NC95Device(mesh, max_ctx=max_ctx, load_mtp=False, load_head=True)
        st = m.new_state(mtp=False)
        dec = Decoder(m, st, rows=ROWS, use_trace=False)
        for name, (r0, _) in todo:
            toks, t = C[name]["tokens"], time.time()
            m.reset_state(st)
            m.prefill(toks[:r0], st)
            with Recorder(moe_route) as rec:
                for n in range(a.steps):
                    p = r0 + n * ROWS
                    dec.step(toks[p : p + ROWS], p)
            st["pos"] = r0 + a.steps * ROWS
            layers, rest = divmod(len(rec.calls), a.steps)
            assert rest == 0 and layers > 0, (len(rec.calls), a.steps)
            got.append([torch.stack([c[i] for c in rec.calls]).reshape(a.steps, layers, *rec.calls[0][i].shape) for i in range(4)])
            assert all(torch.equal(got[-1][1][s], got[0][1][0]) for s in range(a.steps)), "calls are not in the layers' order"
            out["texts"][name] = {"pos": r0, "layers": layers, "seconds": round(time.time() - t, 1)}
            print(name, json.dumps(out["texts"][name]), flush=True)
        logits, ids, ws = (torch.stack([g[i] for g in got]) for i in (0, 2, 3))
        torch.save({"logits": logits, "bias": got[0][1][0], "ids": ids, "ws": ws, "texts": list(out["texts"])}, a.out.replace(".json", ".pt"))
        out |= {"shapes": [list(x.shape) for x in (logits, ids, ws)], "ok": bool(torch.isfinite(logits).all() and torch.isfinite(ws).all())}
    finally:
        RT.close_mesh(mesh)
    out |= {"card_s": round(time.time() - t_all, 1), "load_end": load_avg()}
    json.dump(out, open(a.out, "w"), indent=1)
    print("done", out["card_s"], "s ok", out["ok"], flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
