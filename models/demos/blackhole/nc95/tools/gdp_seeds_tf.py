# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""How far a forced-reply score moves by itself: n38_tf_rows' passes (R:text, tools/n43_tf_rows.plan) with the kernel of
NC95_GDP_STEP_RUST, repeated with another random change of the GDP states after each prefill, as large as the kernel's
own error (--noise, of each head's rms). Seed 0 has no change. Two kernels are equally good if their scores over the
seeds are; one run of each can't say, as a text's score moves with any change of the bits.

    run_py.sh gdp_seeds_tf --dir <oracle> --passes 3:ctx32k_s --seeds 8 --out x.json     # x_TEXT_SEED.pt: (positions, logits)
"""

import argparse
import json
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tools.n43_tf_rows import parse_pass, plan


def change(m, st, noise, seed):
    """S += noise * rms(S of the head) * normal, in every GDP layer"""
    import ttnn

    g = torch.Generator().manual_seed(seed)
    for bi, L in m.layers.items():
        if L["kind"] != "gdp":
            continue
        S = st["layers"][bi]["S"]
        x = torch.cat([ttnn.to_torch(t) for t in ttnn.get_device_tensors(S)])  # [cards, H, dk, dv]
        d = torch.randn(x.shape, generator=g) * x.square().mean((2, 3), keepdim=True).sqrt() * noise
        d = ttnn.from_torch(d.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=m.mesh,
                            mesh_mapper=ttnn.ShardTensorToMesh(m.mesh, dim=0), memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.add(S, d, output_tensor=S)
        ttnn.deallocate(d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--passes", nargs="+", required=True)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--noise", type=float, default=4e-5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    C = {c["id"]: c for c in json.load(open(f"{a.dir}/corpus.json"))}
    passes = [parse_pass(p) for p in a.passes]
    assert len({r for r, _, _ in passes}) == 1, "one row count per run"
    max_ctx = (max(len(C[s]["tokens"]) for _, s, _ in passes) + 1023) // 1024 * 1024
    out = {"args": vars(a), "load_start": load_avg(), "runs": [], "ok": False}
    from models.demos.blackhole.nc95.tt import runtime as RT

    t_all = time.time()
    mesh = RT.open_mesh(2)
    try:
        from models.demos.blackhole.nc95.tt.decode import Decoder
        from models.demos.blackhole.nc95.tt.model import NC95Device
        from models.demos.blackhole.nc95.tt.sampling import SamplingParams

        class TFDecoder(Decoder):
            def _token(self, o, kind, params, pos0):
                return RT.to_host(o, self.m.mesh, dim=-1).reshape(-1, self.m.d.vocab)[: self.rows].float().clone()

        host = SamplingParams(temperature=1.0, top_p=0.5, seed=0)  # top_p < 1: the logits
        m = NC95Device(mesh, max_ctx=max_ctx, load_mtp=False, load_head=True)
        st = m.new_state(mtp=False)
        dec = TFDecoder(m, st, rows=passes[0][0])
        for seed in range(a.seeds):
            for r, text, tail in passes:
                t, toks, pos, lg = time.time(), C[text]["tokens"], [], []
                m.reset_state(st)
                for n, (a0, steps) in enumerate(plan(C[text]["rows"], r, tail)):
                    m.prefill(toks[:a0], st)
                    if seed:
                        change(m, st, a.noise, 1000 * seed + n)
                    for p in steps:
                        lg.append(dec.step(toks[p : p + r], p, params=host))
                        pos += range(p, p + r)
                    st["pos"] = steps[-1] + r
                lg = torch.cat(lg)
                assert lg.shape[0] == len(pos) and bool(torch.isfinite(lg).all()), (text, seed)
                file = a.out.replace(".json", f"_{text}_{seed}.pt")
                torch.save((pos, lg), file)
                out["runs"].append({"text": text, "seed": seed, "file": file, "s": round(time.time() - t, 1)})
                print(json.dumps(out["runs"][-1]), flush=True)
        out["ok"] = True
    finally:
        RT.close_mesh(mesh)
    out |= {"card_s": round(time.time() - t_all, 1), "load_end": load_avg()}
    json.dump(out, open(a.out, "w"), indent=1)
    print("done", out["card_s"], "s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
