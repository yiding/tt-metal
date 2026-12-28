# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Everything gdp_step gets in the served model, from teacher-forced 3-row steps of a corpus text (two cards, eager): for each GDP layer and card the projected rows and logits of every step, the taps, gate
constants and output weight, the state and window before the first step; and what it gave: the output of every step and
the state after the last, so that a replay can prove that it is one. tools/gdp_rust_real.py replays it.

    run_py.sh gdp_capture --dir <oracle> --texts ctx32k_s:1 ifb195:0 --steps 53 --out x.json     # TEXT:SPAN of the corpus

Writes x_TEXT.pt: P [steps, layers, 2, 3, W], db [steps, layers, 2, 3, 64], out [steps, layers, 2, 3, 64 H] (bf16), taps
[layers, 2, 4, C], gc [layers, 2, 32, 64], onw [layers, 2, 64 H], S0, S1 [layers, 2, H, 128, 64], win0 [layers, 2, 3, C].
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg

ROWS = 3


def cards(t):
    """a mesh tensor's value on each card, [2, ...]"""
    import ttnn

    return torch.stack([ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)])


class Recorder:
    """in place of gdp_step.run: the call, with its inputs and outputs read back"""

    def __init__(self, module, layers, steps):
        self.module, self.real, self.layers, self.steps, self.n = module, module.run, layers, steps, 0
        self.first, self.consts, self.last = [], [], []
        self.P, self.db, self.out = [], [], []

    def __enter__(self):
        self.module.run = self
        return self

    def __exit__(self, *_):
        self.module.run = self.real

    def in_order(self, own, heads):
        """[tp, 4, C] from gdp_step.own_taps' [tp, 32, 128 * heads]: each value from the place where own_taps puts it"""
        n = heads * 704  # columns of the convolution
        places = self.module.own_taps(torch.arange(4 * n, dtype=torch.int32).reshape(4, n), heads)
        out, used = torch.empty(own.shape[0], 4 * n, dtype=own.dtype), torch.zeros_like(places, dtype=torch.bool)
        used[:12], used[12:] = True, torch.arange(own.shape[-1]) // 32 % 2 == 0  # 44 rows of 64
        out[:, places[used].long()] = own[:, used]
        return out.reshape(-1, 4, n)

    def __call__(self, P, db, win, taps, gc, o_norm, S, *, rows, **more):
        assert rows == ROWS and not isinstance(S, (list, tuple)) and more.get("fold") is None, (rows, more.keys())
        step = self.n // self.layers
        if step == 0:
            self.first.append((cards(S)[:, 0], cards(win)[:, 0, 0]))
            self.consts.append((self.in_order(cards(taps)[:, 0, 0], more["heads"]), cards(gc)[:, 0, 0], cards(o_norm)[:, 0, 0, 0]))
        self.P.append(cards(P)[:, 0, 0])
        self.db.append(cards(db)[:, 0, 0])
        r = self.real(P, db, win, taps, gc, o_norm, S, rows=rows, **more)
        self.out.append(cards(r[0] if isinstance(r, tuple) else r)[:, 0, 0])
        if step == self.steps - 1:
            self.last.append(cards(S)[:, 0])
        self.n += 1
        return r

    def result(self):
        assert self.n == self.layers * self.steps, (self.n, self.layers, self.steps)
        by_step = lambda x: torch.stack(x).reshape(self.steps, self.layers, *x[0].shape)  # noqa: E731
        each = lambda x, i: torch.stack([v[i] for v in x])  # noqa: E731
        return {"P": by_step(self.P), "db": by_step(self.db), "out": by_step(self.out), "S0": each(self.first, 0),
                "win0": each(self.first, 1), "S1": torch.stack(self.last), "taps": each(self.consts, 0),
                "gc": each(self.consts, 1), "onw": each(self.consts, 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="n43_oracle.py's output directory (corpus.json)")
    ap.add_argument("--texts", nargs="+", required=True, help="TEXT:SPAN, the assistant span whose rows are decoded")
    ap.add_argument("--steps", type=int, default=53)
    ap.add_argument("--max-ctx", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    C = {c["id"]: c for c in json.load(open(f"{a.dir}/corpus.json"))}
    todo = [(t.split(":")[0], C[t.split(":")[0]]["rows"][int(t.split(":")[1])]) for t in a.texts]
    for name, (r0, r1) in todo:
        assert r1 - r0 >= ROWS * a.steps, (name, r0, r1)
    max_ctx = a.max_ctx or (max(len(C[n]["tokens"]) for n, _ in todo) + 1023) // 1024 * 1024
    out = {"args": vars(a), "load_start": load_avg(), "texts": {}, "ok": False}
    from models.demos.blackhole.nc95.tt import runtime as RT

    t_all = time.time()
    mesh = RT.open_mesh(2)
    try:
        from models.demos.blackhole.nc95.tt.decode import Decoder
        from models.demos.blackhole.nc95.tt.fused import gdp_step
        from models.demos.blackhole.nc95.tt.model import NC95Device

        m = NC95Device(mesh, max_ctx=max_ctx, load_mtp=False, load_head=True)
        st = m.new_state(mtp=False)
        layers = [bi for bi, L in m.layers.items() if L["kind"] == "gdp"]
        dec = Decoder(m, st, rows=ROWS, use_trace=False)
        for name, (r0, _) in todo:
            toks, t = C[name]["tokens"], time.time()
            m.reset_state(st)
            m.prefill(toks[:r0], st)
            t1 = time.time()
            with Recorder(gdp_step, len(layers), a.steps) as rec:
                for n in range(a.steps):
                    p = r0 + n * ROWS
                    dec.step(toks[p : p + ROWS], p)
            st["pos"] = r0 + a.steps * ROWS
            got = rec.result() | {"layers": layers, "pos": r0, "text": name}
            file = a.out.replace(".json", f"_{name}.pt")
            torch.save(got, file)
            out["texts"][name] = {"file": file, "pos": r0, "layers": layers, "prefill_s": round(t1 - t, 1), "steps_s": round(time.time() - t1, 1),
                                  "shapes": {k: list(v.shape) for k, v in got.items() if torch.is_tensor(v)},
                                  "finite": all(bool(torch.isfinite(v).all()) for v in got.values() if torch.is_tensor(v))}
            print(name, json.dumps(out["texts"][name]), flush=True)
        out["ok"] = all(t["finite"] for t in out["texts"].values())
    finally:
        RT.close_mesh(mesh)
    out |= {"card_s": round(time.time() - t_all, 1), "load_end": load_avg()}
    json.dump(out, open(a.out, "w"), indent=1)
    print("done", out["card_s"], "s ok", out["ok"], flush=True)
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
