# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Pure-torch CPU oracle for NemoChonk-Nano-95B-A7B-Preview (nc95, "Mistral Large 5" family in the reference).

Semantics are ported from the reference vLLM fork (github.com/mistral/Mistral5-NemoChonk-Preview @16916ca8,
cloned read-only at /data/nemochonk-eval/ref); file references below are relative to
vllm/models/mistral/mistral_large5/nvidia/ unless noted.

Default precision (the oracle, `Precision()`): bf16 checkpoint weights upcast to fp32, MXFP4 experts dequantized
exactly to fp32, every activation / residual stream / recurrent state / KV in fp32, fp32 LM head. The other
`Precision` settings emulate (a) bf16 activations at the reference's rounding points, (b) the official serving
path (MXFP8 trunk + MXFP8 dynamic activations + fp8 indexer + fp8 KV), (c) Blackhole bfp8_b / bfp4_b weights.

Block structure (model.py MistralLarge5DecoderLayer.forward / input_reads, wide_residual.py):
    S: [T, 3, D] residual streams, initialised to the token embedding in every stream.
    per block (one mixer M|* + optional FFN -|E):
        x_mix   = RMSNorm_attn( sum_s sigmoid(read_attn[s]) * S[:, s] )
        x_short = RMSNorm_shortcut( sum_s sigmoid(read_short[s]) * S[:, s] )      # MoE blocks only, same S
        y = mixer(x_mix)
        S = S * ret_attn + write_attn * y      ret = 1 - 0.1*sigmoid(-ret_logit), write = 2*sigmoid(write_logit)
        if FFN:
            x_ffn = RMSNorm_ffn( sum_s sigmoid(read_ffn[s]) * S[:, s] )
            y = dense_ffn(x_ffn)   or   routed_latent_moe(x_short) + shared_expert(x_ffn)
            S = S * ret_ffn + write_ffn * y
    h = RMSNorm_final( sum_s sigmoid(readout[s]) * S[:, s] );   logits = h @ output.T (fp32)
"""

import threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from . import numerics as nx
from .checkpoint import Checkpoint, parse_blocks

D = 3072
EPS = 1e-5  # norm_eps (RMSNorm, gated o_norm)
IDX_EPS = 1e-6  # dsa.norm_eps (indexer LayerNorms)
CLAMP = 16.0  # squared_relu_tanh_clamp_scale
N_EXPERTS, TOPK_E, ROUTED_SCALE, LATENT, EXPERT_HIDDEN = 512, 10, 3.16, 768, 4096
GDP_H, GDP_DK, GDP_DV, NH = 24, 128, 64, 3  # heads, qk dim, v dim, householders
ATT_H, ATT_HD = 16, 256
IDX_H, IDX_HD, IDX_TOPK = 4, 128, 2048
MAX_FORGET = 0.1
IMG = 10  # [IMG]: the only places that take an image's rows; [IMG_BREAK] 12 and [IMG_END] 13 are ordinary tokens


@dataclass
class Precision:
    """Numeric policy of one run. The default is the fp32 oracle."""

    name: str = "oracle"
    dense: str = "fp32"  # fp32 | mxfp8 (serving: qscale'd weights e4m3, others bf16) | bfp8 (device, blocks along N)
    experts: str = "exact"  # exact | bfp8 | bfp4  (routed experts, trunk and MTP)
    expert_axis: str = "N"  # bfp block axis for experts: N (device moe_compute in1=[K,N] tiles) or K
    act_bf16: bool = False  # round activations / streams / linear outputs to bf16 like the bf16 reference
    act_fp8: bool = False  # MXFP8 dynamic activation quant into MXFP8 linears and the MXFP4 experts (serving)
    idx_fp8: bool = False  # fp8 indexer q (per head) and k (per token), power-of-two scales (serving)
    kv_fp8: bool = False  # fp8 K/V cache rows, scale per 128 (serving trunk DSA; MTP has fp8_kv_cache false)
    lm_head: str = "fp32"  # fp32 (bf16 master) | bfp8
    extra: dict = field(default_factory=dict)


# Dense projections that the official serving path runs in MXFP8: exactly those stored with qscale_weight
# (fp8_scales.py excludes the GDP mixers and the latent projections; indexer.wk/weights_proj and the router gate
# are built with quant_config=None; lm_head/output is excluded by the config remap).


def clamped_relu2(x):
    """moe.py clamped_relu2 / mlp.py: relu(16*tanh(x/16))**2."""
    return torch.relu(CLAMP * torch.tanh(x / CLAMP)).square()


def rms_norm(x, w, eps=EPS):
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def layer_norm(x, w, b, eps=IDX_EPS):
    return F.layer_norm(x.float(), (x.shape[-1],), w, b, eps)


def l2norm(x, eps=1e-6):
    """FLA use_qk_l2norm_in_kernel: x / sqrt(sum x^2 + 1e-6)."""
    return x / torch.sqrt(x.pow(2).sum(-1, keepdim=True) + eps)


class NC95:
    def __init__(self, ckpt: Checkpoint | None = None, prec: Precision | None = None, load_mtp: bool = True):
        self.ck = ckpt or Checkpoint()
        self.p = prec or Precision()
        pr = self.ck.params
        self.pattern = pr["hybrid_layer_pattern"]
        self.blocks = parse_blocks(self.pattern)
        assert pr["dim"] == D and pr["moe"]["routed_scale"] == ROUTED_SCALE
        assert pr["gdp"]["num_householder"] == NH and pr["dsa"]["topk"] == IDX_TOPK
        sharing = pr["dsa"]["sharing"].split(",")
        for b in self.blocks:  # every '*' sublayer runs its own indexer ("full"); the others are "off"
            if b["mixer"] == "dsa":
                assert sharing[b["mixer_idx"]] == "full"
        self.emb = self.ck.get("tok_embeddings.weight")  # bf16, gathered per token
        self.W = {}
        self._load_trunk()
        self.mtp = None
        self.ecache, self.ecache_cap = OrderedDict(), 0
        self._elock = threading.Lock()
        self._pool = None  # expert worker pool, created on first MoE call (size = torch threads at that time)
        self.sel_log = None  # optional list: (max valid keys, selected, causal) per pruned query chunk
        if load_mtp:
            self._load_mtp()

    # ----------------------------------------------------------------------------------------------- weights
    def _dense(self, name, kind="lin"):
        """A dense [out, in] weight as fp32, transformed per the precision policy."""
        w = self.ck.get(name + ".weight")
        qs = name + ".qscale_weight"
        if self.p.dense == "mxfp8" and qs in self.ck:
            return nx.mxfp8_weight(w, self.ck.get(qs)).contiguous()
        if self.p.dense == "bfp8" and kind == "lin":
            # device in1 = W^T [K, N] tiles: block exponents along N, i.e. along dim 0 of [out, in]
            return nx.bfp_round(w.float().t().contiguous(), 7).t().contiguous()
        return w.float().contiguous()

    def _vec(self, name):
        return self.ck.f32(name)

    def _conn(self, prefix):
        return {
            "read": torch.sigmoid(self._vec(prefix + ".reader.read_logit")),
            "write": 2.0 * torch.sigmoid(self._vec(prefix + ".writer.write_logit")),
            "ret": 1.0 - MAX_FORGET * torch.sigmoid(-self._vec(prefix + ".writer.discount.retention_logit")),
        }

    def _load_dsa(self, pre):
        L = {
            "wq": self._dense(pre + "attention.wq"),
            "wk": self._dense(pre + "attention.wk"),
            "wv": self._dense(pre + "attention.wv"),
            "wo": self._dense(pre + "attention.wo"),
            "iq_norm_w": self._vec(pre + "attention.indexer.q_input_norm.weight"),
            "iq_norm_b": self._vec(pre + "attention.indexer.q_input_norm.bias"),
            "iwq": self._dense(pre + "attention.indexer.wq_b"),
            "iwk": self._dense(pre + "attention.indexer.wk"),
            "iw_proj": self._dense(pre + "attention.indexer.weights_proj", kind="small"),
            "ik_norm_w": self._vec(pre + "attention.indexer.k_norm.weight"),
            "ik_norm_b": self._vec(pre + "attention.indexer.k_norm.bias"),
        }
        return L

    def _load_moe(self, pre):
        return {
            "short_norm": self._vec(pre + "shortcut_moe_pre_norm.weight"),
            "gate": self.ck.f32(pre + "gate.weight"),  # GateLinear force_fp32_compute, bf16 master kept exact
            "bias": self._vec(pre + "router_biases"),
            "down": self._dense(pre + "routed_expert_down_proj"),  # [768, 3072]: hidden -> latent
            "lnorm": self._vec(pre + "routed_expert_norm.weight"),
            "up": self._dense(pre + "routed_expert_up_proj"),  # [3072, 768]: latent -> hidden
            "sw1": self._dense(pre + "shared_experts.w1"),
            "sw2": self._dense(pre + "shared_experts.w2"),
            "expert_prefix": pre + "experts.",
        }

    def _load_trunk(self):
        self.L = []
        for b in self.blocks:
            mi, fi = b["mixer_idx"], b["ffn_idx"]
            pre = f"layers.{mi}."
            L = {"kind": b["mixer"], "ffn": b["ffn"], "attn_norm": self._vec(pre + "attention_norm.weight")}
            L["conn_a"] = self._conn(pre + "attention_connection")
            if b["mixer"] == "gdp":
                a = pre + "attention."
                L.update(
                    wq=self._dense(a + "wq"),
                    wk=self._dense(a + "wk"),
                    wv=self._dense(a + "wv"),
                    wo_gate=self._dense(a + "wo_gate"),
                    wo=self._dense(a + "wo"),
                    w_decay=self._dense(a + "w_decay", kind="small"),  # bf16 in serving (N=24/72 < MXFP8 minimum)
                    w_beta=self._dense(a + "w_beta", kind="small"),
                    conv=torch.cat(
                        [
                            self._vec(a + "q_conv1d.weight"),
                            self._vec(a + "k_conv1d.weight"),
                            self._vec(a + "v_conv1d.weight"),
                        ]
                    ),  # [3072+9216+4608, 4]
                    A=torch.exp(self._vec(a + "decay.A_log")),
                    dt_bias=self._vec(a + "decay.dt_bias"),
                    o_norm=self._vec(a + "o_norm.weight"),
                )
            else:
                L.update(self._load_dsa(pre))
            if b["ffn"] == "dense":
                fp = f"layers.{fi}."
                L["ffn_norm"] = self._vec(fp + "ffn_norm.weight")
                L["conn_f"] = self._conn(fp + "ffn_connection")
                L["w1"] = self._dense(fp + "ffn.ffn.w1")
                L["w2"] = self._dense(fp + "ffn.ffn.w2")
            elif b["ffn"] == "moe":
                # The E sublayer is stored under the mixer's index (layers.<mi>.gate, .experts.*, .ffn_norm, ...)
                L["ffn_norm"] = self._vec(pre + "ffn_norm.weight")
                L["conn_f"] = self._conn(pre + "ffn_connection")
                L["short_read"] = torch.sigmoid(self._vec(pre + "shortcut_moe_reader.read_logit"))
                L.update(self._load_moe(pre))
            self.L.append(L)
        self.readout = torch.sigmoid(self._vec("wide_residual_readout.read_logit"))
        self.final_norm = self._vec("norm.weight")
        w = self.ck.get("output.weight")
        self.head = (
            nx.bfp_round(w.float().t().contiguous(), 7).t().contiguous() if self.p.lm_head == "bfp8" else w.float()
        )

    def _load_mtp(self):
        m = {"norm_e": self._vec("mtp_norm_e.weight"), "norm_h": self._vec("mtp_norm_h.weight")}
        m["linear"] = self._dense("mtp_linear")  # [3072, 6144] over cat(norm_e(embed), norm_h(hidden))
        m["norm"] = self._vec("mtp_norm.weight")
        pre = "mtp_layers.0."
        m["attn_norm"] = self._vec(pre + "attention_norm.weight")
        m.update(self._load_dsa(pre))
        m["ffn_norm"] = self._vec(pre + "ffn_norm.weight")
        m.update(self._load_moe(pre))
        self.mtp = m

    # -------------------------------------------------------------------------------------------- numerics
    def r(self, x):
        """bf16 rounding point of the bf16 reference (no-op in the fp32 oracle)."""
        return nx.bf16r(x) if self.p.act_bf16 else x

    def lin(self, x, w, fp8_in=False):
        """x @ w.T with optional MXFP8 dynamic activation quant (serving MXFP8 GEMMs)."""
        if fp8_in and self.p.act_fp8:
            x = nx.mxfp8_act(x)
        return self.r(F.linear(x, w))

    def mx(self, name):  # is this projection an MXFP8 GEMM in the serving path?
        return name in self.ck

    def expert(self, prefix, e):
        """Dequantised routed expert e: (w1 [4096, 768], w2 [768, 4096]) fp32, transformed per policy.
        Optional LRU (`self.ecache_cap` entries, 25 MB each) for decode, where hot experts repeat."""
        key = (prefix, e)
        if self.ecache_cap:
            with self._elock:
                hit = self.ecache.get(key)
                if hit is not None:
                    self.ecache.move_to_end(key)
                    return hit
        out = self._expert(prefix, e)
        if self.ecache_cap:
            with self._elock:
                self.ecache[key] = out
                while len(self.ecache) > self.ecache_cap:
                    self.ecache.popitem(last=False)
        return out

    def _expert(self, prefix, e):
        out = []
        for wn in ("w1", "w2"):
            n = f"{prefix}{e}.{wn}"
            W = nx.mxfp4_dequant(self.ck.get(n + ".weight"), self.ck.get(n + ".weight_scale"))
            if self.p.experts in ("bfp8", "bfp4"):
                mb = 7 if self.p.experts == "bfp8" else 3
                if self.p.expert_axis == "N":
                    W = nx.bfp_round(W.t().contiguous(), mb).t().contiguous()
                else:
                    W = nx.bfp_round(W, mb)
            out.append(W)
        return out

    # ---------------------------------------------------------------------------------------- wide residual
    def read(self, S, factors, norm_w):
        """wide_residual.py WideResidualReadout.read + RMSNorm."""
        mix = torch.einsum("s,tsd->td", factors, S)
        return self.r(rms_norm(self.r(mix), norm_w))

    def write(self, S, conn, y):
        """WideResidualConnection.write: S * retention + write * update (per stream)."""
        S = S * conn["ret"].view(1, 3, 1) + y.unsqueeze(1) * conn["write"].view(1, 3, 1)
        return self.r(S)

    # -------------------------------------------------------------------------------------------------- GDP
    def gdp(self, L, x, sts, lens):
        """gdp.py MistralGDPAttention.forward with the naive per-token recurrence as ground truth.

        x: rows of several independent segments (lengths `lens`, states `sts`); per state
        {"conv": [3, C] last conv inputs, "S": [24, 64, 128] fp32 recurrent state} (zeros at sequence start).
        """
        qkv = torch.cat([self.lin(x, L["wq"]), self.lin(x, L["wk"]), self.lin(x, L["wv"])], dim=-1)  # [R, C]
        z = self.lin(x, L["wo_gate"])  # output gate input [R, 1536]
        decay = self.lin(x, L["w_decay"])  # [R, 24]
        beta_logit = self.lin(x, L["w_beta"])  # [R, 72] -> (24, 3), heads outer
        outs = []
        for seg, st in zip(qkv.split(lens), sts):
            T = seg.shape[0]
            # causal depthwise conv1d (k=4) + silu over q|k|v channels, with the carried last-3 inputs
            xc = torch.cat([st["conv"], seg], dim=0)  # [3 + T, C]
            st["conv"] = xc[-3:].clone()
            w = L["conv"]  # [C, 4]: tap j multiplies input t-3+j
            y = sum(xc[j : j + T] * w[:, j] for j in range(4))
            outs.append(self.r(F.silu(y)))
        y = torch.cat(outs)
        R = y.shape[0]
        q = l2norm(y[:, :3072].view(R, GDP_H, GDP_DK)) * GDP_DK**-0.5
        k = l2norm(y[:, 3072 : 3072 + 9216].view(R, GDP_H, NH, GDP_DK))  # heads outer, householders inner
        v = y[:, 3072 + 9216 :].view(R, GDP_H, NH, GDP_DV)
        eg = torch.exp(-L["A"] * F.softplus(decay + L["dt_bias"]))  # compute_log_decay -> decay factor, fp32
        beta = torch.sigmoid(beta_logit.view(R, GDP_H, NH))  # fp32 (gdp._gates)
        o = torch.empty(R, GDP_H, GDP_DV)
        t0 = 0
        # The per-token loop is many tiny ops: run it single-threaded (OpenMP fan-out per op collapses on a busy
        # host, ~3.5 ms/op at load 110 vs ~20 us single-threaded). Same math, threads only split independent rows.
        nthr = torch.get_num_threads()
        torch.set_num_threads(1)
        for T, st in zip(lens, sts):
            S = st["S"]
            for t in range(t0, t0 + T):
                S = S * eg[t].view(GDP_H, 1, 1)  # decay once per token (first householder step only)
                for i in range(NH):
                    ki = k[t, :, i]  # [24, 128]
                    u = beta[t, :, i, None] * (v[t, :, i] - torch.einsum("hvk,hk->hv", S, ki))
                    S = S + u.unsqueeze(-1) * ki.unsqueeze(1)
                o[t] = torch.einsum("hvk,hk->hv", S, q[t])  # read with q after the last householder
            st["S"] = S
            t0 += T
        torch.set_num_threads(nthr)
        o = self.r(o)
        # RMSNormGated(norm_before_gate=False, group 64, silu): norm(o * silu(z)) * w, per head
        gz = (o * F.silu(z).view(R, GDP_H, GDP_DV)).float()
        on = gz * torch.rsqrt(gz.pow(2).mean(-1, keepdim=True) + EPS)
        on = self.r(on.reshape(R, -1) * L["o_norm"])
        return self.lin(on, L["wo"])

    # ------------------------------------------------------------------------------------------- DSA / MQA
    def dsa_proj(self, L, x, kv_fp8):
        """Projections of sparse_mqa.py MistralSparseMQAAttention + indexer.py MistralLarge5Indexer.forward."""
        T = x.shape[0]
        mx = self.p.dense == "mxfp8"
        q = self.lin(x, L["wq"], fp8_in=mx).view(T, ATT_H, ATT_HD)
        k = self.lin(x, L["wk"], fp8_in=mx)
        v = self.lin(x, L["wv"], fp8_in=mx)
        # indexer (reads the same normed hidden): q = wq_b(LayerNorm(x)), k = LayerNorm(wk(x)), w = weights_proj(x)
        qi = self.r(layer_norm(x, L["iq_norm_w"], L["iq_norm_b"]))
        qi = self.lin(qi, L["iwq"], fp8_in=mx).view(T, IDX_H, IDX_HD)
        ki = self.r(layer_norm(self.lin(x, L["iwk"]), L["ik_norm_w"], L["ik_norm_b"]))
        wts = self.lin(x, L["iw_proj"]).float() * (IDX_HD**-0.5 * IDX_H**-0.5)  # weights_scale
        if self.p.idx_fp8:
            # per (token, head) q and per token k, power-of-two scales; the kernel folds q's scale into the
            # head weight, which equals scoring with the dequantised values (relu is positively homogeneous)
            qi, _ = nx.fp8_rowwise(qi, IDX_HD, 1e-10)
            ki, _ = nx.fp8_rowwise(ki, IDX_HD, 1e-10)
        if kv_fp8:  # sparse_mqa_fp8_cache.py: e4m3 rows, one power-of-two scale per 128 values
            k, _ = nx.fp8_rowwise(k, 128)
            v, _ = nx.fp8_rowwise(v, 128)
        return q, k, v, qi, ki, wts

    def attend(self, q, qi, wts, K, V, IK, allowed):
        """Indexer top-2048 within `allowed` [T, S] keys, then softmax attention over the selected keys.

        Rows with <= 2048 allowed keys keep all of them (top-k of fewer candidates), i.e. exact dense attention.
        Score: sum_h relu(q_h . k_s) * w_h in fp32 (DeepGEMM fp8_mqa_logits semantics); exact top-k.
        """
        T = q.shape[0]
        out = torch.empty(T, ATT_H, ATT_HD)
        force = self.p.extra.get("force_index", False)
        for c0 in range(0, T, 512):  # query chunks bound the [heads, T, S] score memory
            c1 = min(T, c0 + 512)
            cm = allowed[c0:c1]
            nvalid = cm.sum(-1)
            if int(nvalid.max()) > IDX_TOPK or force:
                sc = torch.einsum("thd,sd->ths", qi[c0:c1].float(), IK.float()).relu()
                sc = torch.einsum("ths,th->ts", sc, wts[c0:c1]).masked_fill(~cm, float("-inf"))
                top = sc.topk(min(IDX_TOPK, cm.shape[1]), dim=-1).indices
                sel = torch.zeros_like(cm).scatter_(1, top, True) & cm
                if not force:
                    sel = torch.where((nvalid <= IDX_TOPK).unsqueeze(1), cm, sel)
                if self.sel_log is not None:
                    self.sel_log.append((int(nvalid.max()), int(sel.sum()), int(cm.sum())))
            else:
                sel = cm
            a = torch.einsum("thd,sd->hts", q[c0:c1].float(), K.float()) * ATT_HD**-0.5
            a = a.masked_fill(~sel.unsqueeze(0), float("-inf")).softmax(-1)
            out[c0:c1] = torch.einsum("hts,sd->thd", a, V.float())
        return self.r(out.reshape(T, -1))

    def dsa(self, L, x, sts, lens, kv_fp8):
        """DSA block mixer over segments; per state {"k": [S,256], "v": [S,256], "ik": [S,128]} KV caches."""
        q, k, v, qi, ki, wts = self.dsa_proj(L, x, kv_fp8)
        cat = lambda old, new: new if old is None else torch.cat([old, new])  # noqa: E731
        outs, t0 = [], 0
        for T, st in zip(lens, sts):
            sl = slice(t0, t0 + T)
            st["k"], st["v"], st["ik"] = cat(st["k"], k[sl]), cat(st["v"], v[sl]), cat(st["ik"], ki[sl])
            Sk = st["k"].shape[0]
            qpos = Sk - T + torch.arange(T)
            causal = torch.arange(Sk).unsqueeze(0) <= qpos.unsqueeze(1)  # [T, Sk]
            outs.append(self.attend(q[sl], qi[sl], wts[sl], st["k"], st["v"], st["ik"], causal))
            t0 += T
        return self.lin(torch.cat(outs), L["wo"], fp8_in=self.p.dense == "mxfp8")

    # -------------------------------------------------------------------------------------------------- FFN
    def dense_ffn(self, L, x):
        mx = self.p.dense == "mxfp8"
        h = self.r(clamped_relu2(self.lin(x, L["w1"], fp8_in=mx)))
        return self.lin(h, L["w2"], fp8_in=mx)

    def route(self, M, xs):
        """moe.py sigmoid_bias_routing: sigmoid scores, + bias in score space for selection only, renorm, x3.16."""
        logits = F.linear(xs.float(), M["gate"])  # fp32 compute
        scores = torch.sigmoid(logits)
        ids = torch.topk(scores + M["bias"], TOPK_E, dim=-1).indices
        w = scores.gather(1, ids)
        return ids, w / w.sum(-1, keepdim=True) * ROUTED_SCALE

    def moe(self, M, x_short, x_ffn, stats=None):
        """moe.py MistralLatentMoE.forward: routed = up(norm(experts(down(shortcut)))), shared on the ffn read."""
        mx = self.p.dense == "mxfp8"
        ids, wts = self.route(M, x_short)
        lat = self.lin(x_short, M["down"])  # bf16 GEMM in serving (latent projections have no qscale)
        T = lat.shape[0]
        acc = torch.zeros(T, LATENT)

        def one(e):
            rows, slot = (ids == e).nonzero(as_tuple=True)
            W1, W2 = self.expert(M["expert_prefix"], e)
            xi = lat[rows]
            if self.p.act_fp8:
                xi = nx.mxfp8_act(xi)
            h = self.r(clamped_relu2(self.r(F.linear(xi, W1))))
            if self.p.act_fp8:
                h = nx.mxfp8_act(h)
            return rows, wts[rows, slot].unsqueeze(1) * F.linear(h, W2)

        # Experts run in parallel worker threads with single-threaded torch ops (dequant + small GEMMs fan out
        # badly on a busy host); contributions are summed in expert-id order, so the result does not depend on
        # scheduling.
        if self._pool is None:  # torch's thread count is per thread: workers run single-threaded ops
            self._pool = ThreadPoolExecutor(
                max_workers=torch.get_num_threads(), initializer=torch.set_num_threads, initargs=(1,)
            )
        parts = list(self._pool.map(one, torch.unique(ids).tolist()))
        for rows, contrib in parts:
            acc.index_add_(0, rows, contrib)
        if stats is not None:
            stats.append(ids)
        routed = self.lin(self.r(rms_norm(self.r(acc), M["lnorm"])), M["up"])
        shared = self.lin(self.r(clamped_relu2(self.lin(x_ffn, M["sw1"], fp8_in=mx))), M["sw2"], fp8_in=mx)
        return routed + shared

    # ---------------------------------------------------------------------------------------------- forward
    def new_state(self):
        st = []
        for L in self.L:
            if L["kind"] == "gdp":
                st.append({"conv": torch.zeros(3, 3072 + 9216 + 4608), "S": torch.zeros(GDP_H, GDP_DV, GDP_DK)})
            else:
                st.append({"k": None, "v": None, "ik": None})
        return {"pos": 0, "layers": st, "mtp": {"k": None, "v": None, "ik": None}}

    def embed(self, tokens, images=None):
        """images: [n, D] rows of the image encoder (tools/nc95_vision_host.py) for the n [IMG] places in order."""
        x = self.emb[tokens].float()
        if images is not None:
            at = tokens == IMG
            assert images.shape == (int(at.sum()), D), (images.shape, int(at.sum()))
            x[at] = images.float()
        return x

    def forward(self, tokens, state, return_hidden=False, router_stats=None, images=None):
        """Process a chunk of tokens (prefill or single-token decode) and advance `state`. Returns fp32 logits
        [T, vocab] (and the final normed hidden [T, D] that feeds the LM head and the MTP drafter)."""
        h = self.forward_multi([(tokens, state, images)], router_stats=router_stats)[0]
        logits = F.linear(h.float(), self.head)
        return (logits, h) if return_hidden else logits

    def forward_multi(self, segs, router_stats=None):
        """Independent sequences in one pass: segs = [(tokens, state)] or [(tokens, state, images)] with the rows of
        the segment's own [IMG] places (see embed; None: the token's embedding). Dense parts run over all rows; the mixers
        run per sequence with its own state. Returns the final normed hidden [T_i, D] of each segment."""
        toks = [torch.as_tensor(s[0], dtype=torch.long).reshape(-1) for s in segs]
        lens = [t.shape[0] for t in toks]
        states = [s[1] for s in segs]
        x = self.r(torch.cat([self.embed(t, s[2] if len(s) > 2 else None) for t, s in zip(toks, segs)]))
        S = x.unsqueeze(1).repeat(1, 3, 1)  # hidden_states.repeat(1, num_residual_streams)
        for li, L in enumerate(self.L):
            sts = [st["layers"][li] for st in states]
            xm = self.read(S, L["conn_a"]["read"], L["attn_norm"])
            xs = self.read(S, L["short_read"], L["short_norm"]) if L["ffn"] == "moe" else None
            if L["kind"] == "gdp":
                y = self.gdp(L, xm, sts, lens)
            else:
                y = self.dsa(L, xm, sts, lens, self.p.kv_fp8)
            S = self.write(S, L["conn_a"], y)
            if L["ffn"] != "none":
                xf = self.read(S, L["conn_f"]["read"], L["ffn_norm"])
                y = self.dense_ffn(L, xf) if L["ffn"] == "dense" else self.moe(L, xs, xf, router_stats)
                S = self.write(S, L["conn_f"], self.r(y))
        h = self.read(S, self.readout, self.final_norm)
        for st, T in zip(states, lens):
            st["pos"] += T
        return list(h.split(lens))

    # ------------------------------------------------------------------------------------------------- MTP
    def _mtp_pre(self, next_tokens, hidden, images=None):
        """mtp.py MistralLarge5MTPModel.forward up to the attention input.

        x = mtp_linear(cat(norm_e(embed(token t+1)), norm_h(target hidden t)))  (megatron norm strategy).
        images: the rows of the [IMG] places among next_tokens (mtp.py:375 takes them as the target does)."""
        m = self.mtp
        e = self.r(rms_norm(self.embed(torch.as_tensor(next_tokens), images), m["norm_e"]))
        h = self.r(rms_norm(hidden, m["norm_h"]))
        x = self.lin(torch.cat([e, h], dim=-1), m["linear"], fp8_in=self.p.dense == "mxfp8")
        a = self.r(rms_norm(x, m["attn_norm"]))  # input_layernorm(x); residual = x
        short = self.r(rms_norm(x, m["short_norm"]))  # shortcut MoE reads the pre-attention residual
        return x, a, short

    def _mtp_post(self, x, att, short):
        """Single-stream residual: r = x + attn; y = routed(short) + shared(ffn_norm(r)); out = norm(y + r)."""
        m = self.mtp
        resid = self.r(att + x)
        f = self.r(rms_norm(resid, m["ffn_norm"]))
        y = self.r(self.moe(m, short, f))
        return self.r(rms_norm(y + resid, m["norm"]))

    def head_argmax(self, h, chunk=256):
        return torch.cat(
            [F.linear(h[i : i + chunk].float(), self.head).argmax(-1) for i in range(0, h.shape[0], chunk)]
        )

    def mtp_step(self, next_tokens, hidden, st, images=None):
        """One drafter pass over a chunk with the drafter's own KV cache (bf16 KV; fp8_kv_cache is false for MTP).
        Returns (logits, drafter hidden); the hidden feeds the next depth (vLLM sequential MTP)."""
        x, a, short = self._mtp_pre(next_tokens, hidden, images)
        att = self.dsa(self.mtp, a, [st], [x.shape[0]], False)
        out = self._mtp_post(x, att, short)
        return F.linear(out.float(), self.head), out

    def mtp_chain(self, tokens, hidden, depth=3, images=None):
        """Greedy chain drafts at every anchor of a teacher-forced sequence, with serving's KV layout.

        tokens [n], hidden [n, D] (target final normed hidden; h_i predicts token i+1). Anchor i (0..n-2): the
        target has emitted token i+1 from h_i; depth-1 input = (token i+1, h_i) at drafter position i; depth-k
        input = (draft k-1, drafter hidden k-1) at position i+k-1. Depth-1 entries of positions <= i are the
        drafter KV built from true tokens and target hiddens (what serving holds after verification); depth k
        attends to those plus its own chain entries. images: the rows of `tokens`' [IMG] places, as forward takes them;
        the depth-1 inputs are shifted by one token, and so are the rows. Returns drafts [n-1, depth] (draft k predicts token i+1+k).
        """
        m = self.mtp
        tokens = torch.as_tensor(tokens)
        P = tokens.shape[0] - 1
        if images is not None:
            images = images[int(tokens[0] == IMG) :]
        x, a, short = self._mtp_pre(tokens[1:], hidden[:P], images)
        q, k, v, qi, ki, wts = self.dsa_proj(m, a, False)
        Ks, Vs, IKs = [k], [v], [ki]
        tril = torch.ones(P, P, dtype=torch.bool).tril()
        eye = torch.eye(P, dtype=torch.bool)
        drafts = []
        for d in range(depth):
            if d > 0:
                x, a, short = self._mtp_pre(drafts[-1], g)
                q, k, v, qi, ki, wts = self.dsa_proj(m, a, False)
                Ks.append(k), Vs.append(v), IKs.append(ki)
            allowed = torch.cat([tril] + [eye] * d, dim=1)
            att = self.attend(q, qi, wts, torch.cat(Ks), torch.cat(Vs), torch.cat(IKs), allowed)
            g = self._mtp_post(x, self.lin(att, m["wo"], fp8_in=self.p.dense == "mxfp8"), short)
            drafts.append(self.head_argmax(g))
        return torch.stack(drafts, dim=1)


def chain_acceptance(drafts, tokens, start=0):
    """Greedy acceptance of drafts [n-1, depth] against the sequence `tokens` (n), anchors i >= start with all
    depth targets present. Returns mean accepted length, per-depth conditional rates, histogram."""
    tokens = torch.as_tensor(tokens)
    n, depth = tokens.shape[0], drafts.shape[1]
    idx = torch.arange(start, n - 1 - depth)
    if idx.numel() == 0:
        return None
    tgt = torch.stack([tokens[idx + 1 + k + 1] for k in range(depth)], dim=1)
    ok = (drafts[idx] == tgt).int().cumprod(dim=1)
    acc = ok.sum(1)
    cond = []
    for k in range(depth):
        prev = ok[:, k - 1] if k else torch.ones_like(acc)
        cond.append(float(ok[:, k].sum() / prev.sum().clamp_min(1)))
    return {
        "anchors": int(idx.numel()),
        "mean_accepted": float(acc.float().mean()),
        "tokens_per_pass": 1 + float(acc.float().mean()),
        "cond_accept": cond,
        "hist": torch.bincount(acc, minlength=depth + 1).tolist(),
    }
