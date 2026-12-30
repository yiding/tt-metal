# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""References for the nc95 CPU expert kernel (N37), pure torch:

- ``pack_tiles`` / ``unpack_tiles``: a [K, N] matrix <-> bfp4_b or bfp8_b tiles in row-major TILE order (the device
  cache's byte format; blocks of 16 along N, ``numerics.bfp_round(x, 3 or 7)`` semantics);
- ``device_expert``: an expert's device bfp4 or bfp8 values from the checkpoint through nc95's own quantizer (the conversion
  ``tt/weights.py`` feeds to ``ttnn.from_torch``: exact MXFP4 dequant, transposed, ``bfp_round`` along N);
- ``routed_reference``: torch fp32 with the kernel's (= the device's) rounding points and quarter / slot sum order;
- ``routed_float64``: the same rounding points, everything else in float64;
- ``routed_dev_oracle``: the routed-expert sum of nc95's N1-N3 device-emulation oracle (``reference/model.py``
  ``NC95.moe`` under the ``dev_bf4`` precision arm of ``tools/n1_arms.py``, or the same with bfp8 experts).
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import replace

import torch
import torch.nn.functional as F

from models.demos.blackhole.nc95.config import tile_bytes
from models.demos.blackhole.nc95.reference import numerics as nx
from models.demos.blackhole.nc95.reference.model import NC95, Precision, clamped_relu2

LAT, HID, TOPK, QUARTERS = 768, 4096, 10, 4

# tools/n1_arms.py "dev_bf4" (the N2/N3 device emulation arm)
DEV_BF4 = Precision(name="dev_bf4", dense="bfp8", experts="bfp4", expert_axis="N", act_bf16=True, lm_head="bfp8")
DEV = {4: DEV_BF4, 8: replace(DEV_BF4, name="dev_bf8", experts="bfp8")}


def _faces(w: torch.Tensor) -> torch.Tensor:
    """[K, N] -> [K/32, N/32, 4 faces, 16 rows, 16 cols] (face f = (row half f // 2, column half f % 2))."""
    K, N = w.shape
    t = w.reshape(K // 32, 2, 16, N // 32, 2, 16)  # kt, rh, i, nt, ch, j
    return t.permute(0, 3, 1, 4, 2, 5).reshape(K // 32, N // 32, 4, 16, 16)


def pack_tiles(w: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """[K, N] fp32 -> uint8 tiles of block floats, row-major tile order: 64 exponents, then sign and magnitude of each number in
    ``bits`` bits, with 4 the first of two numbers in a byte's low half."""
    K, N = w.shape
    f = _faces(w.float())
    a = f.abs().amax(-1, keepdim=True)
    e = torch.floor(torch.log2(torch.where(a > 0, a, torch.ones_like(a))))
    m = torch.clamp(torch.round(f.abs() / torch.exp2(e - (bits - 2))), 0, (1 << (bits - 1)) - 1).to(torch.uint8)
    code = m | ((f < 0) & (m > 0)).to(torch.uint8) << (bits - 1)
    exp = torch.where(a > 0, e + 127, torch.zeros_like(e)).to(torch.uint8).reshape(K // 32, N // 32, 64)
    if bits == 4:
        code = code.reshape(K // 32, N // 32, 64, 8, 2)
        code = code[..., 0] | (code[..., 1] << 4)
    return torch.cat([exp, code.reshape(K // 32, N // 32, -1)], dim=-1).reshape(-1).contiguous()


def unpack_tiles(b: torch.Tensor, K: int, N: int, bits: int = 4) -> torch.Tensor:
    """uint8 row-major tiles of block floats -> [K, N] fp32 (value = magnitude * 2^(E - 125 - bits))."""
    t = b.reshape(K // 32, N // 32, tile_bytes(bits))
    exp = t[..., :64].to(torch.int32)
    code = t[..., 64:].reshape(K // 32, N // 32, 64, -1)
    if bits == 4:
        code = torch.stack([code & 15, code >> 4], dim=-1).reshape(K // 32, N // 32, 64, 16)
    top = 1 << (bits - 1)
    val = (code & (top - 1)).float() * torch.exp2((exp - 125 - bits).float()).unsqueeze(-1)
    val = torch.where((code & top) != 0, -val, val)
    val = torch.where(exp.unsqueeze(-1) == 0, torch.zeros_like(val), val)
    f = val.reshape(K // 32, N // 32, 2, 2, 16, 16)  # kt, nt, rh, ch, i, j
    return f.permute(0, 2, 4, 1, 3, 5).reshape(K, N).contiguous()


def device_expert(ck, prefix: str, e: int, bits: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """(W1t [768, 4096], W2t [4096, 768]) fp32: expert e's device values in the format of so many bits (tt/weights.py experts(): exact MXFP4
    dequant, W^T, then the conversion = numerics.bfp_round(x, bits - 1) along the last dim)."""
    out = []
    for wn in ("w1", "w2"):
        q = f"{prefix}{e}.{wn}"
        W = nx.mxfp4_dequant(ck.get(q + ".weight"), ck.get(q + ".weight_scale"))
        out.append(nx.bfp_round(W.t().contiguous(), bits - 1))
    return out[0], out[1]


def _slots(idx, miss):
    R = idx.shape[0]
    m = torch.ones(R, TOPK, dtype=torch.bool) if miss is None else miss.bool()
    return m


def routed_reference(lat, idx, w, miss, expert) -> torch.Tensor:
    """Torch fp32 with the kernel's rounding points: h = bf16(lat @ W1t), a = bf16(relu(16 tanh(h / 16))^2), o_q =
    a[q] @ W2t[q] per quarter (fp32), out = sum_q (sum_k w * o_q as mul then add in slot order). ``expert(e)`` ->
    (W1t, W2t). Missed-out slots (miss == 0) contribute nothing."""
    x = lat.float()
    R = x.shape[0]
    m = _slots(idx, miss)
    y = torch.zeros(R, TOPK, QUARTERS, LAT)
    for e in torch.unique(idx[m]).tolist():
        rows, ks = ((idx == e) & m).nonzero(as_tuple=True)
        W1t, W2t = expert(e)
        h = nx.bf16r(x[rows] @ W1t)
        a = nx.bf16r(clamped_relu2(h))
        for q in range(QUARTERS):
            s = slice(q * 1024, (q + 1) * 1024)
            y[rows, ks, q] = a[:, s] @ W2t[s]
    ww = torch.where(m, w.float(), torch.zeros(()))
    out = None
    for q in range(QUARTERS):
        acc = ww[:, 0:1] * y[:, 0, q]
        for k in range(1, TOPK):
            acc = acc + ww[:, k : k + 1] * y[:, k, q]
        out = acc if out is None else out + acc
    return out


def routed_float64(lat, idx, w, miss, expert) -> torch.Tensor:
    """routed_reference's rounding points (bf16 h and a) with every other operation in float64."""
    x = lat.double()
    R = x.shape[0]
    m = _slots(idx, miss)
    out = torch.zeros(R, LAT, dtype=torch.float64)
    for e in torch.unique(idx[m]).tolist():
        rows, ks = ((idx == e) & m).nonzero(as_tuple=True)
        W1t, W2t = (t.double() for t in expert(e))
        h = (x[rows] @ W1t).to(torch.bfloat16).double()
        a = (torch.relu(16.0 * torch.tanh(h / 16.0)) ** 2).to(torch.bfloat16).double()
        out.index_add_(0, rows, w.double()[rows, ks].unsqueeze(1) * (a @ W2t))
    return out


def routed_dev_oracle(ck, prefix: str, lat, idx, w, miss=None, bits: int = 4) -> torch.Tensor:
    """The routed-expert sum of ``reference/model.py NC95.moe`` (``acc`` before the latent norm) under the dev_bf4 arm, or that
    with bfp8 experts: weights via ``NC95._expert`` (block floats along N), per expert ``h = r(clamped_relu2(r(F.linear(xi, W1))))``, contribution
    ``wts * F.linear(h, W2)``, summed with ``index_add_`` in expert-id order (the oracle's code, single-threaded).
    Slots with miss == 0 get weight 0 (contribute +0)."""
    m = NC95.__new__(NC95)
    m.ck, m.p = ck, DEV[bits]
    m.ecache, m.ecache_cap, m._elock = OrderedDict(), 0, threading.Lock()
    ids = idx.long()
    wts = w.float() if miss is None else torch.where(miss.bool(), w.float(), torch.zeros(()))
    T = lat.shape[0]
    acc = torch.zeros(T, LAT)
    for e in torch.unique(ids).tolist():
        rows, slot = (ids == e).nonzero(as_tuple=True)
        W1, W2 = m.expert(prefix, e)
        xi = lat.float()[rows]
        h = m.r(clamped_relu2(m.r(F.linear(xi, W1))))
        acc.index_add_(0, rows, wts[rows, slot].unsqueeze(1) * F.linear(h, W2))
    return acc


def to_unit_major(b: torch.Tensor, kind: str, bits: int = 4) -> torch.Tensor:
    """One expert's row-major tiles -> the kernel's unit-major order (layout 1): w1 [32 groups][24 kt][4 tiles],
    w2 [4 quarters][6 groups][32 kt][4 tiles]. Works on [..., bytes of a matrix] uint8 (any leading dims)."""
    lead = b.shape[:-1]
    if kind == "w1":
        t = b.reshape(*lead, 24, 32, 4 * tile_bytes(bits))  # kt, group, run
        return t.transpose(-3, -2).reshape(*lead, -1).contiguous()
    t = b.reshape(*lead, 4, 32, 6, 4 * tile_bytes(bits))  # quarter, kt, group, run
    return t.transpose(-3, -2).reshape(*lead, -1).contiguous()
