# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 composed device model (N3): 40 blocks over the 3-stream wide residual, LM head, MTP drafter.

    mesh = runtime.open_mesh(2); m = NC95Device(mesh, max_ctx=8192)
    st = m.new_state(); h = m.forward(tokens, st)            # prefill (tile-aligned start) or one decode token
    logits = m.logits(h)                                       # torch fp32 [T, vocab]

Embeddings stay on the host (bf16 rows, uploaded per call). Streams are fp32 device tensors replicated on the cards.
"""

from __future__ import annotations

import time

import torch
import ttnn

from models.demos.blackhole.nc95 import config as C
from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import weights as Wt
from models.demos.blackhole.nc95.tt.dsa import DSALayer, MaskCache
from models.demos.blackhole.nc95.tt.gdp import GDPLayer
from models.demos.blackhole.nc95.tt.moe import DenseFFN, MoELayer
from models.demos.blackhole.nc95.tt.ops import DRAM, Ops


def _conn(ck, prefix, max_forget):
    s = torch.sigmoid
    return {
        "read": s(ck.f32(prefix + ".reader.read_logit")).tolist(),
        "write": (2.0 * s(ck.f32(prefix + ".writer.write_logit"))).tolist(),
        "ret": (1.0 - max_forget * s(-ck.f32(prefix + ".writer.discount.retention_logit"))).tolist(),
    }


class NC95Device:
    def __init__(self, mesh, max_ctx: int = 8192, blocks: list[int] | None = None, load_mtp: bool = True,
                 expert_ck: str = "hifi4", cache: str | None = None):
        """blocks: subset of block indices to build (None = all); used by the per-block tests."""
        t0 = time.time()
        self.mesh = mesh
        self.ops = ops = Ops(mesh)
        self.tp = ops.tp
        self.d = d = C.load_dims()
        self.ck = ck = Checkpoint(C.CHECKPOINT_DIR)
        self.max_ctx = max_ctx
        sel = set(range(len(d.blocks))) if blocks is None else set(blocks)
        names = []
        for bi, b in enumerate(d.blocks):
            if bi not in sel:
                continue
            mi = b["mixer_idx"]
            names += [f"L{mi}.gdp" + s for s in (".wqkvz", ".wdb", ".wo")] if b["mixer"] == "gdp" else \
                [f"L{mi}.dsa" + s for s in (".wqkv", ".iwq", ".iwp", ".wo")]
            if b["ffn"] == "moe":
                names += [f"L{mi}.moe" + s for s in (".gate", ".down", ".up", ".sw1", ".sw2", ".w1", ".w2")]
            elif b["ffn"] == "dense":
                names += [f"L{b['ffn_idx']}.ffn" + s for s in (".w1", ".w2")]
        if blocks is None:
            names.append("head")
        if load_mtp:
            names += ["mtp.linear"] + [f"mtp.dsa{s}" for s in (".wqkv", ".iwq", ".iwp", ".wo")] + \
                [f"mtp.moe{s}" for s in (".gate", ".down", ".up", ".sw1", ".sw2", ".w1", ".w2")]
        self.W = W = Wt.load(mesh, self.tp, names, cache)
        self.layers = {}
        mf = d.max_forget
        for bi, b in enumerate(d.blocks):
            if bi not in sel:
                continue
            mi = b["mixer_idx"]
            pre = f"layers.{mi}."
            L = {"kind": b["mixer"], "ffn": b["ffn"], "attn_norm": self._vec(pre + "attention_norm.weight"),
                 "conn_a": _conn(ck, pre + "attention_connection", mf)}
            if b["mixer"] == "gdp":
                L["mixer"] = GDPLayer(ops, W, f"L{mi}.gdp", ck, pre + "attention.", d)
            else:
                L["mixer"] = DSALayer(ops, W, f"L{mi}.dsa", ck, pre + "attention.", d, max_ctx)
            if b["ffn"] == "dense":
                fp = f"layers.{b['ffn_idx']}."
                L["ffn_norm"] = self._vec(fp + "ffn_norm.weight")
                L["conn_f"] = _conn(ck, fp + "ffn_connection", mf)
                L["ffn_mod"] = DenseFFN(ops, W, f"L{b['ffn_idx']}.ffn", d)
            elif b["ffn"] == "moe":
                L["ffn_norm"] = self._vec(pre + "ffn_norm.weight")
                L["conn_f"] = _conn(ck, pre + "ffn_connection", mf)
                L["short_read"] = torch.sigmoid(ck.f32(pre + "shortcut_moe_reader.read_logit")).tolist()
                L["short_norm"] = self._vec(pre + "shortcut_moe_pre_norm.weight")
                L["ffn_mod"] = MoELayer(ops, W, f"L{mi}.moe", ck, pre, d, expert_ck)
            self.layers[bi] = L
        self.readout = torch.sigmoid(ck.f32("wide_residual_readout.read_logit")).tolist()
        self.final_norm = self._vec("norm.weight")
        self.emb = ck.get("tok_embeddings.weight")
        self.mtp = None
        if load_mtp:
            p = "mtp_layers.0."
            self.mtp = {
                "norm_e": self._vec("mtp_norm_e.weight"), "norm_h": self._vec("mtp_norm_h.weight"),
                "norm": self._vec("mtp_norm.weight"), "attn_norm": self._vec(p + "attention_norm.weight"),
                "short_norm": self._vec(p + "shortcut_moe_pre_norm.weight"), "ffn_norm": self._vec(p + "ffn_norm.weight"),
                "dsa": DSALayer(ops, W, "mtp.dsa", ck, p + "attention.", d, max_ctx),
                "moe": MoELayer(ops, W, "mtp.moe", ck, p, d, expert_ck),
            }
        self.masks = MaskCache(mesh)
        self.load_s = time.time() - t0

    def _vec(self, name):
        return ttnn.from_torch(
            self.ck.f32(name).reshape(1, 1, 1, -1).contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            device=self.mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh), memory_config=DRAM,
        )

    # ------------------------------------------------------------------------------------------------ state
    def new_state(self, mtp: bool = True):
        st = {"pos": 0, "layers": {bi: L["mixer"].new_state() for bi, L in self.layers.items()}}
        if mtp and self.mtp is not None:
            st["mtp"] = self.mtp["dsa"].new_state()
        return st

    def embed(self, tokens):
        x = self.emb[torch.as_tensor(tokens, dtype=torch.long).reshape(-1)].float()
        return ttnn.from_torch(
            x.view(1, 1, -1, self.d.dim), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh), memory_config=DRAM,
        )

    # ------------------------------------------------------------------------------------------------ blocks
    def block(self, bi, S, st, pos, trace=None):
        ops, L = self.ops, self.layers[bi]
        xm = ops.read(S, L["conn_a"]["read"], L["attn_norm"])
        xs = ops.read(S, L["short_read"], L["short_norm"]) if L["ffn"] == "moe" else None
        if L["kind"] == "gdp":
            y = L["mixer"](xm, st["layers"][bi])
        else:
            y = L["mixer"](xm, st["layers"][bi], pos, self.masks)
        if trace is not None:
            trace[(bi, "mixer")] = y
        S = ops.write(S, L["conn_a"], y)
        if L["ffn"] != "none":
            xf = ops.read(S, L["conn_f"]["read"], L["ffn_norm"])
            y = L["ffn_mod"](xf) if L["ffn"] == "dense" else L["ffn_mod"](xs, xf)
            if trace is not None:
                trace[(bi, "ffn")] = y
            S = ops.write(S, L["conn_f"], y)
        return S

    def forward(self, tokens, st, trace=None):
        """Advance `st` by `tokens` (one decode token, or a prefill chunk starting tile-aligned).
        Returns the final normed hidden, bf16 [1, 1, T, 3072] replicated."""
        tokens = torch.as_tensor(tokens, dtype=torch.long).reshape(-1)
        T = tokens.numel()
        pos = st["pos"]
        assert pos + T <= self.max_ctx, (pos, T, self.max_ctx)
        x = self.embed(tokens)
        S = [x, x, x]
        for bi in sorted(self.layers):
            S = self.block(bi, S, st, pos, trace)
        h = self.ops.read(S, self.readout, self.final_norm)
        st["pos"] = pos + T
        self.masks.clear()
        return h

    def logits(self, h, rows: slice | None = None, chunk: int = 256):
        """fp32 logits [T, vocab] on the host (vocab split across the cards, concatenated)."""
        T = int(tuple(h.shape)[-2])
        out = []
        for c0 in range(0, T, chunk):
            c1 = min(T, c0 + chunk)
            hc = h if (c0 == 0 and c1 == T) else ttnn.slice(h, [0, 0, c0, 0], [1, 1, c1, self.d.dim])
            lg = self.ops.linear(hc, self.W["head"], dtype=ttnn.float32)
            out.append(R.to_host(lg, self.mesh, dim=-1).reshape(c1 - c0, -1))
            ttnn.deallocate(lg)
        return torch.cat(out)

    def argmax(self, h):
        return self.logits(h).argmax(-1)

    # ------------------------------------------------------------------------------------------------ MTP
    def mtp_step(self, next_tokens, hidden, st, pos):
        """One drafter pass: (token t+1, target hidden at t) at drafter position `pos`. Writes the drafter KV row(s)
        at pos.. and returns the drafter output hidden bf16 [1, 1, T, 3072]."""
        ops, m = self.ops, self.mtp
        e = ops.bf16(ops.rms(self.embed(next_tokens), m["norm_e"]))
        hh = ops.bf16(ops.rms(hidden, m["norm_h"]))
        x = ops.linear(ttnn.concat([e, hh], dim=-1), self.W["mtp.linear"], dtype=ttnn.float32)
        a = ops.bf16(ops.rms(x, m["attn_norm"]))
        short = ops.bf16(ops.rms(x, m["short_norm"]))
        att = m["dsa"](a, st["mtp"], pos, self.masks)
        resid = ttnn.add(att, x)
        f = ops.bf16(ops.rms(resid, m["ffn_norm"]))
        y = m["moe"](short, f)
        out = ops.bf16(ops.rms(ttnn.add(y, resid), m["norm"]))
        self.masks.clear()
        return out
