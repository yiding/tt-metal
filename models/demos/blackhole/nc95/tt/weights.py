# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 weight conversion into a keyed device cache, and the loader.

Every matrix the device multiplies by is stored as one tensorbin per tensor under
`config.cache_dir(tp)` = CACHE_ROOT/<CONVERSION_VERSION>-tp<tp>-<sha12>/: per-card host shards (`ttnn.from_torch`
to the device dtype in TILE layout, no device) joined with `ttnn.from_host_shards(MeshShape(1, tp))`, written with
`ttnn.dump_tensor`, loaded with `ttnn.load_tensor(path, device=mesh)`. Conversion is host-only (run it with
TT_METAL_SIMULATOR set; it never opens a device). A `manifest.json` written last marks the cache complete.

Layouts (in1 = W^T [K, N]; bfp blocks along N exactly as the N1 dev arms emulate):
- GDP (card c owns heads 12c..12c+11): wqkvz [3072, q|k|v|z of its heads] bfp8, wdb [3072, decay(12)|beta(36)|pad]
  bf16, wo [768 (its heads), 3072] bfp8 (row parallel).
- DSA (card c owns q heads 8c..8c+7): wqkv [3072, q(2048)|k(256)|v(256)|ik(128)] bfp8 (K/V/indexer-K replicated in
  every card's slice), iwq [3072, 512] bfp8, iwp [3072, 32] bf16 (4 used), wo [2048, 3072] bfp8.
- MoE: gate [3072, 512] bf16 (router GEMM in fp32 accumulate), down [3072, 768] / up [768, 3072] bfp8 replicated,
  shared sw1 [3072, 2048 per card] / sw2 [2048, 3072] bfp8, experts w1 [1, 256, 768, 4096] / w2 [1, 256, 4096, 768]
  bfp4 (expert parallel: card c owns experts 256c..256c+255), from the exact MXFP4 dequant. The trunk's experts also in bfp8
  (NC95_EXPERT_FORMAT=bf8), in a directory of their own (`config.expert_cache_dir`) with the same names.
- dense FFN w1 [3072, 6144 per card] / w2 [6144, 3072] bfp8; LM head [3072, 131072 per card] bfp8, and in bfp4 for the draft
  passes (draft_head.0 to .3, a quarter of the columns each; made at the first opening if the cache is older); mtp_linear [6144, 3072] bfp8 replicated.
Vectors (norm weights, residual scalars, conv taps, decay params, router bias) are read from the checkpoint at load.
"""

from __future__ import annotations

import json
import os
import time

import torch

from models.demos.blackhole.nc95 import config as C
from models.demos.blackhole.nc95.reference import numerics as nx

HEAD_CHUNK = 32768  # columns of the LM head in a chunk (tt/head.CHUNK)
GDP_HPC = 12  # GDP heads per card at TP2 (24 / tp)


def draft_head_names(columns: int) -> list[str]:
    """The bf4 copy of the LM head for the draft passes, a tensor for each chunk of a card's columns"""
    return [f"draft_head.{i}" for i in range(columns // HEAD_CHUNK)]


def _t(w):
    """[out, in] -> [in, out] contiguous (in1 = W^T)."""
    return w.t().contiguous()


def _rows(w, start, n):
    return w[start : start + n]


def _cols(w, start, n):
    return w[:, start : start + n]


class Specs:
    """name -> (device dtype, per-card builder(ckpt, card) -> torch [.., K, N])."""

    def __init__(self, d: C.NC95Dims, tp: int, experts: str = "bf4"):
        """experts: the format of the trunk's experts; the drafter's are always bf4"""
        self.d, self.tp = d, tp
        self.items: dict[str, tuple[str, callable]] = {}
        for b in d.blocks:
            mi = b["mixer_idx"]
            if b["mixer"] == "gdp":
                self._gdp(f"layers.{mi}.attention.", f"L{mi}.gdp")
            else:
                self._dsa(f"layers.{mi}.attention.", f"L{mi}.dsa")
            if b["ffn"] == "moe":
                self._moe(f"layers.{mi}.", f"L{mi}.moe", experts)
            elif b["ffn"] == "dense":
                self._dense_ffn(f"layers.{b['ffn_idx']}.ffn.ffn.", f"L{b['ffn_idx']}.ffn")
        self._dsa("mtp_layers.0.attention.", "mtp.dsa")
        self._moe("mtp_layers.0.", "mtp.moe", C.DRAFTER_EXPERTS)
        self.items["mtp.linear"] = ("bf8", lambda ck, c: _t(ck.get("mtp_linear.weight")))
        V = d.vocab // tp
        self.items["head"] = ("bf8", lambda ck, c: _t(_rows(ck.get("output.weight"), V * c, V)))
        for i, name in enumerate(draft_head_names(V)):
            self.items[name] = ("bf4", lambda ck, c, i=i: _t(_rows(ck.get("output.weight"), V * c + i * HEAD_CHUNK, HEAD_CHUNK)))

    # each builder returns the card's tensor in bf16 (exact copies of the bf16 masters / MXFP4 dequant)
    def _gdp(self, a, n):
        d, tp = self.d, self.tp
        H = d.gdp_heads // tp
        dk, dv, nh = d.gdp_dk, d.gdp_dv, d.householders

        def qkvz(ck, c):
            parts = [
                _rows(ck.get(a + "wq.weight"), c * H * dk, H * dk),
                _rows(ck.get(a + "wk.weight"), c * H * nh * dk, H * nh * dk),
                _rows(ck.get(a + "wv.weight"), c * H * nh * dv, H * nh * dv),
                _rows(ck.get(a + "wo_gate.weight"), c * H * dv, H * dv),
            ]
            return _t(torch.cat(parts))

        def db(ck, c):
            w = torch.cat([_rows(ck.get(a + "w_decay.weight"), c * H, H), _rows(ck.get(a + "w_beta.weight"), c * H * nh, H * nh)])
            pad = torch.zeros(64 - w.shape[0], w.shape[1], dtype=w.dtype)
            return _t(torch.cat([w, pad]))

        self.items[n + ".wqkvz"] = ("bf8", qkvz)
        self.items[n + ".wdb"] = ("bf16", db)
        self.items[n + ".wo"] = ("bf8", lambda ck, c: _t(_cols(ck.get(a + "wo.weight"), c * H * dv, H * dv)))

    def _dsa(self, a, n):
        d, tp = self.d, self.tp
        Hq = d.att_heads // tp
        hd = d.att_head_dim

        def qkv(ck, c):
            parts = [
                _rows(ck.get(a + "wq.weight"), c * Hq * hd, Hq * hd),
                ck.get(a + "wk.weight"),
                ck.get(a + "wv.weight"),
                ck.get(a + "indexer.wk.weight"),
            ]
            return _t(torch.cat(parts))

        def iwp(ck, c):
            w = ck.get(a + "indexer.weights_proj.weight")
            return _t(torch.cat([w, torch.zeros(32 - w.shape[0], w.shape[1], dtype=w.dtype)]))

        self.items[n + ".wqkv"] = ("bf8", qkv)
        self.items[n + ".iwq"] = ("bf8", lambda ck, c: _t(ck.get(a + "indexer.wq_b.weight")))
        self.items[n + ".iwp"] = ("bf16", iwp)
        self.items[n + ".wo"] = ("bf8", lambda ck, c: _t(_cols(ck.get(a + "wo.weight"), c * Hq * hd, Hq * hd)))

    def _moe(self, p, n, form):
        d, tp = self.d, self.tp
        Hs = d.shared_hidden // tp
        E = d.n_experts // tp
        self.items[n + ".gate"] = ("bf16", lambda ck, c: _t(ck.get(p + "gate.weight")))
        self.items[n + ".down"] = ("bf8", lambda ck, c: _t(ck.get(p + "routed_expert_down_proj.weight")))
        self.items[n + ".up"] = ("bf8", lambda ck, c: _t(ck.get(p + "routed_expert_up_proj.weight")))
        self.items[n + ".sw1"] = ("bf8", lambda ck, c: _t(_rows(ck.get(p + "shared_experts.w1.weight"), c * Hs, Hs)))
        self.items[n + ".sw2"] = ("bf8", lambda ck, c: _t(_cols(ck.get(p + "shared_experts.w2.weight"), c * Hs, Hs)))

        def experts(wn):
            def build(ck, c):
                out = None
                for j, e in enumerate(range(c * E, (c + 1) * E)):
                    q = f"{p}experts.{e}.{wn}"
                    W = nx.mxfp4_dequant(ck.get(q + ".weight"), ck.get(q + ".weight_scale"))  # [out, in] exact
                    Wt = W.t().to(torch.bfloat16)  # exact: MXFP4 values are bf16-representable
                    if out is None:
                        out = torch.empty(1, E, *Wt.shape, dtype=torch.bfloat16)
                    out[0, j] = Wt
                return out

            return build

        self.items[n + ".w1"] = (form, experts("w1"))
        self.items[n + ".w2"] = (form, experts("w2"))

    def _dense_ffn(self, p, n):
        Hd = self.d.dense_hidden // self.tp
        self.items[n + ".w1"] = ("bf8", lambda ck, c: _t(_rows(ck.get(p + "w1.weight"), c * Hd, Hd)))
        self.items[n + ".w2"] = ("bf8", lambda ck, c: _t(_cols(ck.get(p + "w2.weight"), c * Hd, Hd)))


def _ttnn_dtype(name):
    import ttnn

    return {"bf4": ttnn.bfloat4_b, "bf8": ttnn.bfloat8_b, "bf16": ttnn.bfloat16, "fp32": ttnn.float32}[name]


def tensor_path(cache: str, name: str) -> str:
    return os.path.join(cache, name + ".tensorbin")


def convert_one(name: str, dtype: str, build, tp: int, cache: str, ck) -> dict:
    import ttnn

    path = tensor_path(cache, name)
    if os.path.exists(path):
        return {"name": name, "skipped": True}
    t0 = time.time()
    shards = []
    shape = None
    for c in range(tp):
        x = build(ck, c)
        shape = tuple(x.shape)
        shards.append(ttnn.from_torch(x, dtype=_ttnn_dtype(dtype), layout=ttnn.TILE_LAYOUT))
        del x
    host = ttnn.from_host_shards(shards, ttnn.MeshShape(1, tp)) if tp > 1 else shards[0]
    tmp = os.path.join(cache, f".{name}.tmp.tensorbin")
    ttnn.dump_tensor(tmp, host)
    os.replace(tmp, path)
    return {"name": name, "shape": shape, "dtype": dtype, "seconds": round(time.time() - t0, 1)}


def make_missing(names, tp: int, cache: str, ck) -> list[str]:
    """Convert those of `names` that the cache doesn't have yet, in this process and on the host (for small tensors that are newer than a cache). Returns their names"""
    missing = [n for n in names if not os.path.exists(tensor_path(cache, n))]
    if missing:
        specs = Specs(C.load_dims(), tp)
        for n in missing:
            print("nc95: a weight that the cache doesn't have yet:", json.dumps(convert_one(n, *specs.items[n], tp, cache, ck)), flush=True)
    return missing


def _worker(args):
    names, tp, cache, experts = args
    import os as _os

    assert _os.environ.get("TT_METAL_SIMULATOR"), "host-only conversion: set TT_METAL_SIMULATOR"
    torch.set_num_threads(4)
    from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint

    ck = Checkpoint(C.CHECKPOINT_DIR)
    specs = Specs(C.load_dims(), tp, experts)
    out = []
    for n in names:
        dt, b = specs.items[n]
        out.append(convert_one(n, dt, b, tp, cache, ck))
        print(json.dumps(out[-1]), flush=True)
    return out


def convert(tp: int, workers: int = 4, only: list[str] | None = None, experts: str = "bf4") -> str:
    """Build the keyed cache (idempotent; finished tensors are skipped). Returns the cache dir.
    experts bf8: only the trunk's experts, in their own directory."""
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp

    assert os.environ.get("TT_METAL_SIMULATOR"), "host-only conversion: set TT_METAL_SIMULATOR"
    cache = C.expert_cache_dir(tp, experts)
    os.makedirs(cache, exist_ok=True)
    specs = Specs(C.load_dims(), tp, experts)
    every = [n for n in specs.items if experts == "bf4" or C.is_trunk_expert(n)]
    names = [n for n in every if only is None or any(n.startswith(o) for o in only)]
    heavy = [n for n in names if n.endswith((".moe.w1", ".moe.w2")) or n == "head"]
    light = [n for n in names if n not in heavy]
    jobs = [[n] for n in heavy] + [light[i::workers] for i in range(workers)]
    res = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("spawn")) as ex:
        for r in ex.map(_worker, [(j, tp, cache, experts) for j in jobs if j]):
            res.extend(r)
    if only is None:
        missing = [n for n in every if not os.path.exists(tensor_path(cache, n))]
        assert not missing, missing
        man = {"key": os.path.basename(cache), "hub_revision": C.HUB_REVISION, "version": C.CONVERSION_VERSION, "tp": tp}
        man["tensors"] = {n: specs.items[n][0] for n in every}
        with open(os.path.join(cache, "manifest.json.tmp"), "w") as f:
            json.dump(man, f, indent=1)
        os.replace(os.path.join(cache, "manifest.json.tmp"), os.path.join(cache, "manifest.json"))
    return cache


def load(mesh, tp: int, names: list[str] | None = None, cache: str | None = None, experts: str = "bf4") -> dict:
    """Device tensors {name: ttnn.Tensor} from the keyed cache (all of them, or `names`). experts: the format of the trunk's experts,
    which come from their own directory if it isn't bf4."""
    import ttnn

    cache = cache or C.cache_dir(tp)
    if names is None:
        with open(os.path.join(cache, "manifest.json")) as f:
            names = list(json.load(f)["tensors"])
    out = {}
    for n in names:
        other = experts != "bf4" and C.is_trunk_expert(n)
        p = tensor_path(C.expert_cache_dir(tp, experts) if other else cache, n)
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p}: run tools/n3_convert.py first")
        out[n] = ttnn.load_tensor(p, device=mesh)
        if n.endswith((".moe.w1", ".moe.w2")) and out[n].dtype != _ttnn_dtype(experts if other else "bf4"):
            raise ValueError(f"{p} has {out[n].dtype}, not {experts if other else 'bf4'}")
    return out
