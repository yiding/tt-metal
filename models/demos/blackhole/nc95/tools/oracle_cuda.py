# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The oracle (reference/model.py) on one CUDA card, for many sequences at once: the same fp32 math, about 20 times the
CPU's speed. Dense weights lie on the card in bf16, the type of the masters, and go into every product as fp32 (TF32
stays off). The experts stay in the page cache: a pass over many rows brings each one over once; while decoding, a pool
on the card keeps the ones used most often. Only where and in which order things are computed differs from the CPU:

    m = NC95Cuda()                                      # sets torch's default device to cuda for this process
    hs = m.forward_multi([(tokens, state, rows), ...])  # as reference/model.py
    m.pool(gb)                                          # before decoding: the experts' pool; m.pool(0) gives it back

    python -m models.demos.blackhole.nc95.tools.oracle_cuda --dir D    # against the CPU's logits of vision_oracle run
"""

import argparse
import glob
import heapq
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.nn.functional as F

from models.demos.blackhole.nc95.reference import model as R
from models.demos.blackhole.nc95.reference import numerics as nx

PARTS = ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")


@torch.jit.script
def _recur(S, eg, beta, v, k, q):
    """S [n, 64, 128], n = sequences x heads; eg [T, n, 1, 1], beta [T, 3, n, 1, 1], v [T, 3, n, 64, 1],
    k [T, 3, n, 128, 1], q [T, n, 128, 1]. Rows past a sequence's end have eg = 1 and beta = 0: S stays as it is."""
    out = []
    for t in range(eg.shape[0]):
        S = S * eg[t]
        for i in range(3):
            ki = k[t, i]
            u = beta[t, i] * torch.baddbmm(v[t, i], S, ki, alpha=-1.0)
            S.baddbmm_(u, ki.transpose(1, 2))
        out.append(torch.bmm(S, q[t]))
    return S, torch.stack(out)


class NC95Cuda(R.NC95):
    def __init__(self, ckpt=None, device="cuda"):  # another device: the test on machines without CUDA
        self.dev = device
        torch.set_default_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        super().__init__(ckpt, None, load_mtp=False)
        self.head = self.ck.get("output.weight").to(device)
        self._pair, self._pow2 = nx._PAIR.to(device), nx._POW2.to(device)
        self._io = ThreadPoolExecutor(12)
        self._pool_t = None

    # weights: bf16 on the card
    def _dense(self, name, kind="lin"):
        return self.ck.get(name + ".weight").to(self.dev)

    def _vec(self, name):
        return self.ck.f32(name).to(self.dev)

    def lin(self, x, w, fp8_in=False):
        return F.linear(x, w.float())

    def logits(self, h):
        return F.linear(h.float(), self.head.float())

    def embed(self, tokens, images=None):
        return super().embed(tokens.cpu(), None if images is None else images.cpu()).to(self.dev)

    def gdp(self, L, x, sts, lens):
        H, DK, DV, NH = R.GDP_H, R.GDP_DK, R.GDP_DV, R.NH
        B, T = len(lens), max(lens)

        def padded(rows, fill=0.0):
            if B == 1:
                return rows.unsqueeze(1)
            out = torch.full((T, B, *rows.shape[1:]), fill)
            for b, seg in enumerate(rows.split(lens)):
                out[: seg.shape[0], b] = seg
            return out

        conv, at, got = [st["conv"] for st in sts], 0, []
        for name in ("wq", "wk", "wv"):
            y = self.lin(x, L[name])
            n = y.shape[1]
            w, outs = L["conv"][at : at + n], []
            for b, seg in enumerate(y.split(lens)):
                xc = torch.cat([conv[b][:, at : at + n], seg])
                outs.append(F.silu(sum(xc[j : j + seg.shape[0]] * w[:, j] for j in range(4))))
                sts[b].setdefault("new", []).append(xc[-3:].clone())
            y = torch.cat(outs)
            if name == "wq":
                y = R.l2norm(y.view(-1, H, DK)) * DK**-0.5
                got.append(padded(y).view(T, B * H, DK, 1))
            else:
                d = DK if name == "wk" else DV
                y = y.view(-1, H, NH, d)
                y = R.l2norm(y) if name == "wk" else y
                got.append(padded(y).permute(0, 3, 1, 2, 4).reshape(T, NH, B * H, d, 1))
            at += n
        for st in sts:
            st["conv"] = torch.cat(st.pop("new"), dim=1)
        q, k, v = got
        eg = torch.exp(-L["A"] * F.softplus(self.lin(x, L["w_decay"]) + L["dt_bias"]))
        eg = padded(eg, 1.0).reshape(T, B * H, 1, 1)
        beta = torch.sigmoid(self.lin(x, L["w_beta"]).view(-1, H, NH))
        beta = padded(beta).permute(0, 3, 1, 2).reshape(T, NH, B * H, 1, 1)
        S = torch.stack([st["S"] for st in sts]).view(B * H, DV, DK)
        S, o = _recur(S, eg, beta, v, k, q)
        for st, s in zip(sts, S.view(B, H, DV, DK)):
            st["S"] = s.clone()
        o = o.view(T, B, H, DV)
        o = torch.cat([o[:n, b] for b, n in enumerate(lens)])
        gz = o * F.silu(self.lin(x, L["wo_gate"])).view(-1, H, DV)
        on = gz * torch.rsqrt(gz.pow(2).mean(-1, keepdim=True) + R.EPS)
        return self.lin(on.reshape(on.shape[0], -1) * L["o_norm"], L["wo"])

    # experts
    def _dequant(self, w, scale):
        """[..., N, K/2] and [..., N, K/32] bytes -> [..., N, K], as numerics.mxfp4_dequant"""
        q = F.embedding(w.int(), self._pair).view(*scale.shape, 32)
        return (q * self._pow2[scale.int()].unsqueeze(-1)).flatten(-2)

    def _packed(self, prefix, e):
        return [self.ck.get(f"{prefix}{e}.{p}") for p in PARTS]

    def pool(self, gb):
        self._pool_t, self._slots, self._used = None, {}, Counter()
        self.hits = self.misses = 0
        torch.cuda.empty_cache()
        if gb:
            one = self._packed(next(L["expert_prefix"] for L in self.L if L["ffn"] == "moe"), 0)
            n = int(gb * 1e9 / sum(t.numel() for t in one))
            self._pool_t = [torch.empty((n, *t.shape), dtype=torch.uint8) for t in one]
            pin = torch.device(self.dev).type == "cuda"
            self._stage = [
                torch.empty((R.N_EXPERTS, *t.shape), dtype=torch.uint8, device="cpu", pin_memory=pin) for t in one
            ]
            self._free = list(range(n))

    def _slots_of(self, prefix, experts):
        miss = [e for e in experts if (prefix, e) not in self._slots]
        self.hits, self.misses = self.hits + len(experts) - len(miss), self.misses + len(miss)
        for e in experts:
            self._used[prefix, e] += 1
        if miss:
            # A pass goes round all layers: with more experts than slots, the one used longest ago is the next one
            # needed. Out goes the one used least often.
            short, now = len(miss) - len(self._free), {(prefix, e) for e in experts}
            for key in heapq.nsmallest(short, (k for k in self._slots if k not in now), key=self._used.__getitem__):
                self._free.append(self._slots.pop(key))
            to = [self._free.pop() for _ in miss]

            def bring(j):
                for s, t in zip(self._stage, self._packed(prefix, miss[j])):
                    s[j].copy_(t)

            list(self._io.map(bring, range(len(miss))))
            at = torch.tensor(to)
            for pool, s in zip(self._pool_t, self._stage):
                pool.index_copy_(0, at, s[: len(miss)].to(self.dev))
            self._slots.update({(prefix, e): s for e, s in zip(miss, to)})
        return torch.tensor([self._slots[prefix, e] for e in experts])

    def moe(self, M, x_short, x_ffn, stats=None):
        ids, wts = self.route(M, x_short)
        lat = self.lin(x_short, M["down"])
        acc = torch.zeros(lat.shape[0], R.LATENT)
        flat, order = ids.flatten().sort(stable=True)
        rows, w = order // R.TOPK_E, wts.flatten()[order].unsqueeze(1)
        exp, count = flat.unique_consecutive(return_counts=True)
        exp, count = exp.tolist(), count.tolist()
        if self._pool_t is None:
            at = 0
            for e, n in zip(exp, count):
                p = [t.to(self.dev) for t in self._packed(M["expert_prefix"], e)]
                h = R.clamped_relu2(F.linear(lat[rows[at : at + n]], self._dequant(p[0], p[1])))
                acc.index_add_(0, rows[at : at + n], w[at : at + n] * F.linear(h, self._dequant(p[2], p[3])))
                at += n
        else:
            slots, most, at, c = self._slots_of(M["expert_prefix"], exp), max(count), 0, 48
            for j in range(0, len(exp), c):
                n = count[j : j + c]
                place = torch.cat([i * most + torch.arange(m) for i, m in enumerate(n)])
                r = rows[at : at + sum(n)]
                x = torch.zeros(len(n) * most, R.LATENT)
                x[place] = lat[r]
                p = [t[slots[j : j + c]] for t in self._pool_t]
                h = R.clamped_relu2(torch.bmm(x.view(len(n), most, -1), self._dequant(p[0], p[1]).transpose(1, 2)))
                y = torch.bmm(h, self._dequant(p[2], p[3]).transpose(1, 2)).flatten(0, 1)[place]
                acc.index_add_(0, r, w[at : at + sum(n)] * y)
                at += sum(n)
        routed = self.lin(R.rms_norm(acc, M["lnorm"]), M["up"])
        return routed + self.lin(R.clamped_relu2(self.lin(x_ffn, M["sw1"])), M["sw2"])

    def route(self, M, xs):
        return super().route({**M, "gate": M["gate"].to(self.dev)}, xs)


@torch.no_grad()
def check(args):
    """KL of this oracle to the CPU's on the finished cases, a few per pass; then token by token (the pool)"""
    m, dirs = NC95Cuda(), sorted(d for d in glob.glob(args.dir + "/*") if glob.glob(d + "/logits_fp32.pt"))
    segs, want = [], []
    for d in dirs:
        prompt, reply = (json.load(open(f"{d}/{n}.json"))[k] for n, k in (("prompt", "prompt"), ("reply", "tokens")))
        segs.append((prompt, reply, torch.load(d + "/rows_fp32.pt", map_location="cpu")))
        want.append(torch.load(d + "/logits_fp32.pt", map_location="cpu"))

    def show(name, d, a, b):
        a, b = a.double().cuda().log_softmax(-1), b.double().cuda().log_softmax(-1)
        k = (a.exp() * (a - b)).sum(-1)
        print(
            f"{name} {d.split('/')[-1]}: rows {len(k)}, KL mean {k.mean():.2e} max {k.max():.2e}, top token differs "
            f"{int((a.argmax(-1) != b.argmax(-1)).sum())}",
            flush=True,
        )

    t0, small = time.time(), []
    for i in range(0, len(dirs), args.batch):
        part = segs[i : i + args.batch]
        hs = m.forward_multi([(p + r[:-1], m.new_state(), x) for p, r, x in part])
        for d, (p, r, _), h, lg in zip(dirs[i:], part, hs, want[i:]):
            show("one pass", d, lg, m.logits(h[len(p) - 1 :]).cpu())
    rows = sum(len(p) + len(r) for p, r, _ in segs)
    print(f"{rows} rows in {time.time() - t0:.0f} s, peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    sts = [m.new_state() for _ in segs]
    n = args.steps
    hs = m.forward_multi([(p, st, x) for (p, _, x), st in zip(segs, sts)])
    got = [[m.logits(h[-1:]).cpu()] for h in hs]
    del hs
    m.pool(args.pool)
    t0 = time.time()
    for j in range(n):
        for g, h in zip(got, m.forward_multi([([r[j]], st) for (_, r, _), st in zip(segs, sts)])):
            g.append(m.logits(h).cpu())
    print(f"{n} steps of {len(segs)}: {(time.time() - t0) / n * 1e3:.0f} ms each, pool hits {m.hits} misses {m.misses}")
    for d, g, lg in zip(dirs, got, want):
        show("by token", d, lg[: n + 1], torch.cat(g))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="/data/q38fn-ws/validation/nc95-vis/oracle")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--pool", type=float, default=8.0)
    check(ap.parse_args())
