# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 sampling (N23): request parameters, the device sampling law and its bit-exact host mirror, the exact float64
reference law, and the speculative (rejection-sampling) accept rule. Pure torch / numpy: no ttnn.

Reference semantics (vLLM, as in github.com/mistral/Mistral5-NemoChonk-Preview vllm/v1/worker/gpu/sample):
temperature first (logits / T), then min_p on the tempered logits (keep l/T >= max(l/T) + ln(min_p), i.e. p >= min_p *
p_max), then top_k / top_p on what is left, then a draw. Temperature 0 = greedy (argmax; not this module's device path).

Device law ("integer weights"). Per row, with m = the global maximum logit (the greedy head's max, gathered over the
cards), every token gets an integer weight
    y   = ((fx(m) - fx(l)) * c) >> 23               log2 units, Q.24 (fx(v) = floor(v * 2^20); c = round(log2(e)/T * 2^27))
    W   = 0 if y > Yth (min_p cut; Yth = -log2(min_p) * 2^24, capped below 29 * 2^24) else
          (T1[f >> 16] * T2(f & 0xffff)) >> (33 + (y >> 24)),   f = y & 0xffffff
so W(max) = 2^29, W ~= 2^29 * 2^(-(m - l)/T / ln 2) = 2^29 * p / p_max with a relative error < 2^-27. The sampled law
is W / S with S = sum W (exact integer sums, uint64). Every draw is an exact integer inverse-CDF draw:
  - each core draws a token of its column range from its own weights (U = floor(r64 * S_core / 2^64), r64 a
    counter-based hash of (seed, token position, tag)), the card's owner core picks a core by its S_core, and the
    card merge (spec_ctl on the device, or the host) picks a card by S_card: a mixture of exact conditionals = W / S.
  - The deviation from the float64 law is the weight rounding only (TV ~1e-7; see `law_check`).

Speculative accept (standard rejection sampling, Leviathan et al. / Chen et al.), per draft d with draft law q:
  accept iff u32 * Wq(d) * Sp < 2^32 * Wp(d) * Sq            (u = u32 / 2^32 < p(d) / q(d))
  first rejection at row j: draw from R_t = max(0, Wp_t * A' - Wq_t * B') >> sh  (A' = Sq >> s, B' = Sp >> s,
      s so that max(A', B') < 2^24, sh so that R_t < 2^32);  if every draft is accepted: the bonus draw of row k.
  "point-mass" drafts (q unknown: drafts written by the host, e.g. after start()): q = delta_d, accept iff
      u32 * Sp < 2^32 * Wp(d), residual R_t = Wp_t for t != d.
Both are the exact rejection rule on the integer laws, so the emitted tokens follow the non-speculative device law.

Random draws are keyed by the position of the token they decide (and a domain tag), not by a step counter: no draw that
influenced an emitted token or a kept draft is ever reused (see the N23 note), and a seeded request is deterministic.
N45: the key is (seed, token position, domain, key row, card, core) with key row = the row WITHIN the lane (verify row r
for target / accept / bonus draws, 0 for plain decode, prefill, draft and residual draws), never the lane: a request's
draws do not depend on which lane of a multi-lane decoder it runs on, nor on whether the other lane is busy (the B=1
decoder draws exactly as lane 0 or lane 1 of the two-lane decoder). Lane 0's keys are the pre-N45 keys. Two concurrent
requests with the same seed draw the same uniforms (as q38fn's per-request streams do).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

WBITS = 29  # W(max) = 2^WBITS
YCAP = 29 * (1 << 24) - 1  # n = y >> 24 <= 28: every kept weight >= 1
C_SHIFT = 27  # c = log2(e) / T in Q.27
FX = 20  # fx(v) = floor(v * 2^FX)
LN2_Q31 = 1488522236  # round(ln 2 * 2^31)
T1 = [int(math.floor((1 << 31) * 2.0 ** (-i / 256.0))) for i in range(256)]
T1[0] = 1 << 31

# domain tags (bits 28..31 of the hash tag word)
DOM_TGT, DOM_TGT_CORE, DOM_TGT_CARD = 1, 2, 3  # target draw (plain decode, prefill's first token, verify rows / bonus)
DOM_DRF, DOM_DRF_CORE, DOM_DRF_CARD = 4, 5, 6  # draft draws
DOM_RES, DOM_RES_CORE, DOM_RES_CARD = 7, 8, 9  # residual draw after a rejection
DOM_ACC = 10  # accept uniforms
M32 = 0xFFFFFFFF
M64 = (1 << 64) - 1


def tag(dom: int, row: int = 0, card: int = 0, core: int = 0) -> int:
    """hash tag word: domain (4 bits), key row (8; the row within the lane, see `key_row`), card (4), core (16)"""
    return ((dom & 0xF) << 28) | ((row & 0xFF) << 20) | ((card & 0xF) << 16) | (core & 0xFFFF)


def key_row(t: int, R: int) -> int:
    """N45: the draw-key row of row t of a lane-major [B * R] tile (lane t // R): the row within its lane. The lane is
    never part of a key; lane 0's key rows (t < R) are the pre-N45 ones."""
    return t % R


# ---------------------------------------------------------------------------------------------------- parameters
@dataclass(frozen=True)
class SamplingParams:
    temperature: float = 1.0
    top_p: float = 1.0
    min_p: float = 0.0
    top_k: int = 0  # 0 / -1 = off
    seed: int = 0

    @property
    def greedy(self) -> bool:
        return self.temperature <= 0.0 or self.top_k == 1

    @property
    def device_ok(self) -> bool:
        """the device sampler covers temperature + min_p (top_p 1, top_k off); else the host fallback"""
        return not self.greedy and self.top_p >= 1.0 and self.top_k <= 0 and self.temperature >= 0.05

    def c(self) -> int:
        return int(round(math.log2(math.e) / self.temperature * (1 << C_SHIFT)))

    def yth(self) -> int:
        if self.min_p <= 0.0:
            return YCAP
        return min(YCAP, int(math.floor(-math.log2(self.min_p) * (1 << 24))))

    def dmax(self) -> int:
        """the largest fx difference with ((d * c) >> 23) <= Yth"""
        return (((self.yth() + 1) << 23) - 1) // self.c()

    def words(self) -> list[int]:
        """the device parameter words of a lane (16 x uint32; see tt/fused/head_sample): mode, c, Yth, dmax lo/hi,
        seed lo/hi"""
        if self.greedy:
            return [0] * 16
        assert self.device_ok, self
        s = self.seed & M64
        d = self.dmax()
        return [1, self.c(), self.yth(), d & M32, d >> 32, s & M32, s >> 32] + [0] * 9


GREEDY = SamplingParams(temperature=0.0)
RECOMMENDED = SamplingParams(temperature=1.0, top_p=1.0, min_p=0.005)


# ---------------------------------------------------------------------------------------------------- hash (counter RNG)
def _mix(h: int, k: int) -> int:
    k = (k * 0xCC9E2D51) & M32
    k = ((k << 15) | (k >> 17)) & M32
    k = (k * 0x1B873593) & M32
    h ^= k
    h = ((h << 13) | (h >> 19)) & M32
    return (h * 5 + 0xE6546B64) & M32


def _fmix(h: int) -> int:
    h ^= h >> 16
    h = (h * 0x85EBCA6B) & M32
    h ^= h >> 13
    h = (h * 0xC2B2AE35) & M32
    return h ^ (h >> 16)


def hash32(seed: int, pos: int, tg: int, h0: int = 0x2F6B1E35) -> int:
    """murmur3-32 of the words (seed lo, seed hi, pos, tag) from initial state h0"""
    h = h0
    for w in (seed & M32, (seed >> 32) & M32, pos & M32, tg & M32):
        h = _mix(h, w)
    return _fmix(h ^ 16)


def hash64(seed: int, pos: int, tg: int) -> int:
    return (hash32(seed, pos, tg, 0x2F6B1E35) << 32) | hash32(seed, pos, tg, 0x6A09E667)


def draw(seed: int, pos: int, tg: int, S: int) -> int:
    """integer uniform in [0, S): floor(r64 * S / 2^64)"""
    return (hash64(seed, pos, tg) * S) >> 64


# ---------------------------------------------------------------------------------------------------- integer weights
def f32_bits(x) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(x, dtype=np.float32)).view(np.uint32)


def fx(bits: np.ndarray) -> np.ndarray:
    """floor(v * 2^FX) of fp32 bit patterns (int64; denormals -> 0 / -1; clamped to +-2^62)"""
    b = bits.astype(np.int64)
    neg = (b >> 31) & 1
    e = (b >> 23) & 0xFF
    M = (b & 0x7FFFFF) | 0x800000
    sh = e - (150 - FX)
    up = np.minimum(np.maximum(sh, 0), 38)
    dn = np.minimum(np.maximum(-sh, 0), 62)  # (63 would overflow below, and +1 come out for a negative number)
    pos = np.where(sh >= 0, M << up, M >> dn)
    negv = np.where(sh >= 0, -(M << up), -((M + (np.int64(1) << dn) - 1) >> dn))
    v = np.where(neg == 1, negv, pos)
    zero = (b & 0x7FFFFFFF) == 0
    den = (e == 0) & ~zero
    v = np.where(zero, 0, v)
    v = np.where(den, np.where(neg == 1, -1, 0), v)
    return v


def weights(lbits: np.ndarray, mbits: int, p: SamplingParams) -> np.ndarray:
    """integer weights W (int64) of the fp32 logits (bit patterns) under max mbits; non-finite logits -> 0"""
    lb = np.asarray(lbits, dtype=np.uint32)
    d = fx(np.array([mbits], dtype=np.uint32))[0] - fx(lb)
    finite = ((lb >> 23) & 0xFF) != 0xFF
    ok = finite & (d >= 0) & (d <= p.dmax())
    dd = np.where(ok, d, 0)
    y = (dd * p.c()) >> 23
    ok &= y <= p.yth()
    n = y >> 24
    f = y & 0xFFFFFF
    t1 = np.asarray(T1, dtype=np.int64)[f >> 16]
    z = ((f & 0xFFFF) * LN2_Q31) >> 24
    t2 = (np.int64(1) << 31) - z + ((z * z) >> 32)
    W = (t1 * t2) >> (33 + n)
    return np.where(ok, W, 0)


def weights_t(logits: torch.Tensor, p: SamplingParams, mbits: int | None = None) -> np.ndarray:
    lb = f32_bits(logits.detach().float().cpu().numpy())
    if mbits is None:
        mbits = int(f32_bits(np.array([logits.float().max().item()], dtype=np.float32))[0])
    return weights(lb, mbits, p)


# ---------------------------------------------------------------------------------------------------- reference laws
def exact_probs(logits: torch.Tensor, p: SamplingParams) -> torch.Tensor:
    """float64 vLLM-order law: temperature, min_p, top_k, top_p (sort order: probability, then index)"""
    l = logits.double() / p.temperature
    if p.min_p > 0:
        l = torch.where(l < l.max() + math.log(p.min_p), torch.tensor(float("-inf"), dtype=l.dtype), l)
    pr = torch.softmax(l, -1)
    if p.top_k > 0 or p.top_p < 1.0:
        order = torch.argsort(-pr, stable=True)
        ps = pr[order]
        keep = torch.ones_like(ps, dtype=torch.bool)
        if p.top_k > 0:
            keep[p.top_k :] = False
        if p.top_p < 1.0:
            cum = torch.cumsum(ps, 0) - ps  # mass before each token
            keep &= cum < p.top_p
        mask = torch.zeros_like(pr, dtype=torch.bool)
        mask[order[keep]] = True
        pr = torch.where(mask, pr, torch.zeros_like(pr))
        pr = pr / pr.sum()
    return pr


def device_probs(logits: torch.Tensor, p: SamplingParams) -> torch.Tensor:
    W = weights_t(logits, p)
    return torch.from_numpy(W.astype(np.float64) / float(W.sum()))


def law_check(logits: torch.Tensor, p: SamplingParams) -> dict:
    a, b = exact_probs(logits, p), device_probs(logits, p)
    return {"tv": 0.5 * float((a - b).abs().sum()), "kept_exact": int((a > 0).sum()), "kept_dev": int((b > 0).sum())}


def host_sample(logits: torch.Tensor, p: SamplingParams, pos: int) -> int:
    """host fallback (top_p < 1 / top_k): one draw from exact_probs, keyed like the device draws"""
    if p.greedy:
        return int(logits.float().argmax())
    pr = exact_probs(logits, p)
    u = hash64(p.seed, pos, tag(DOM_TGT)) / 2.0**64
    cdf = torch.cumsum(pr, 0)
    return int(min(int(torch.searchsorted(cdf, torch.tensor(u, dtype=cdf.dtype), right=True)), int((pr > 0).nonzero()[-1])))


# ---------------------------------------------------------------------------------------------------- draw mirrors
def split_cols(V: int, cores: int) -> list[tuple[int, int]]:
    """column ranges of the kernel's cores: tiles of 32 columns split as head_argmax (extra tiles to the first)"""
    G = V // 32
    per, extra = divmod(G, cores)
    out, g0 = [], 0
    for i in range(cores):
        ng = per + (1 if i < extra else 0)
        out.append((32 * g0, 32 * (g0 + ng)))
        g0 += ng
    return out


def inv_cdf(W: np.ndarray, U: int) -> int:
    """the index whose cumulative interval holds U (U < sum W)"""
    c = np.cumsum(W.astype(np.uint64))
    return int(np.searchsorted(c, np.uint64(U), side="right"))


def card_draw(W: np.ndarray, seed: int, pos: int, row: int, card: int, cores: int, dom_core: int, dom_card_core: int):
    """one card's (S, local column) for its weights W (the card's columns): per-core draws + the owner's core pick"""
    S_c, t_c = [], []
    for k, (a, b) in enumerate(split_cols(len(W), cores)):
        w = W[a:b]
        s = int(w.sum())
        S_c.append(s)
        t_c.append(a + inv_cdf(w, draw(seed, pos, tag(dom_core, row, card, k), s)) if s else 0)
    S = sum(S_c)
    if S == 0:
        return 0, 0
    k = inv_cdf(np.array(S_c, dtype=np.uint64), draw(seed, pos, tag(dom_card_core, row, card), S))
    return S, t_c[k]


def merge_cards(S: list[int], seed: int, pos: int, row: int, dom_card: int) -> int:
    """the card pick: card c with probability S_c / sum S"""
    return inv_cdf(np.array(S, dtype=np.uint64), draw(seed, pos, tag(dom_card, row), sum(S)))


DOMS = {"tgt": (DOM_TGT_CORE, DOM_TGT_CARD, DOM_TGT), "drf": (DOM_DRF_CORE, DOM_DRF_CARD, DOM_DRF),
        "res": (DOM_RES_CORE, DOM_RES_CARD, DOM_RES)}


def sample_mirror(W_full: np.ndarray, seed: int, pos: int, row: int, tp: int, cores: int, kind: str = "tgt"):
    """the device draw of a row from its full-vocabulary weights: (token, per-card S list, per-card local tokens)"""
    dc, dcc, dcard = DOMS[kind]
    Vc = len(W_full) // tp
    S, T = [], []
    for c in range(tp):
        s, t = card_draw(W_full[c * Vc : (c + 1) * Vc], seed, pos, row, c, cores, dc, dcc)
        S.append(s)
        T.append(c * Vc + t)
    return T[merge_cards(S, seed, pos, row, dcard)], S, T


def host_pick(st_host: torch.Tensor, row: int, seed: int, pos: int, dom_card: int, krow: int = 0) -> int:
    """the card merge on the host: st_host = the gathered head_sample rows (fp32 [tp, 1, O, 16]), `row` the tile row,
    `krow` its key row (`key_row`: 0 for plain decode / prefill rows, whatever the lane); returns the token"""
    h = st_host.reshape(st_host.shape[0], -1, 16).double()
    Sc = [int(h[c, row, 2]) + (int(h[c, row, 3]) << 24) for c in range(h.shape[0])]
    return int(h[merge_cards(Sc, seed, pos, krow, dom_card), row, 1])


def bitlen(x: int) -> int:
    return int(x).bit_length()


def residual_weights(Wp: np.ndarray, Wq: np.ndarray | None, Sp: int, Sq: int, d: int) -> np.ndarray:
    """R_t (int64) for a rejection at a row with target weights Wp (sum Sp) and draft weights Wq (sum Sq); Wq None =
    point-mass draft d"""
    if Wq is None:
        R = Wp.copy()
        R[d] = 0
        return R
    s = max(0, bitlen(max(Sp, Sq)) - 24)
    A, B = Sq >> s, Sp >> s
    sh = max(0, bitlen(A) - 3)
    R = Wp.astype(np.int64) * A - Wq.astype(np.int64) * B
    return np.where(R > 0, R >> sh, 0)


def accept_test(u32: int, Wp_d: int, Sp: int, Wq_d: int | None, Sq: int | None) -> bool:
    if Wq_d is None:  # point mass
        return u32 * Sp < (Wp_d << 32)
    return u32 * Wq_d * Sp < (Wp_d << 32) * Sq


def spec_mirror(Wps: list[np.ndarray], Wqs: list[np.ndarray | None], drafts: list[int], seed: int, p: int, tp: int,
                cores: int, lane: int = 0):
    """the device speculative step of lane `lane` on full-vocabulary weights: verify rows r = 0..k (row r decides the
    token at position p + r + 1; tile row lane*R + r, key row r), draft laws Wqs[r] for drafts[r] (None: point mass).
    Returns (emitted, a). N45: the lane only places the rows in the tile; no draw depends on it."""
    k = len(drafts)
    a = 0
    while a < k:
        d = drafts[a]
        Sp = int(Wps[a].sum())
        q = Wqs[a]
        ok = accept_test(hash32(seed, p + a + 1, tag(DOM_ACC, a)), int(Wps[a][d]), Sp,
                         None if q is None else int(q[d]), None if q is None else int(q.sum()))
        if not ok:
            break
        a += 1
    if a == k:
        t, _, _ = sample_mirror(Wps[k], seed, p + k + 1, k, tp, cores, "tgt")
    else:
        Sp = int(Wps[a].sum())
        q = Wqs[a]
        Rw = residual_weights(Wps[a], q, Sp, 0 if q is None else int(q.sum()), drafts[a])
        if Rw.sum() == 0:  # quantization corner: the target draw of the row
            t, _, _ = sample_mirror(Wps[a], seed, p + a + 1, a, tp, cores, "tgt")
        else:
            t, _, _ = sample_mirror(Rw, seed, p + a + 1, 0, tp, cores, "res")
    return list(drafts[:a]) + [t], a


def draft_mirror(Wq: np.ndarray, seed: int, tok_pos: int, lane: int, tp: int, cores: int):
    """a draft draw of lane `lane` deciding the token at tok_pos (the step's p + a + 2 + n): (token, S, W(token)); key
    row 0 whatever the lane (N45)"""
    t, Sc, _ = sample_mirror(Wq, seed, tok_pos, 0, tp, cores, "drf")
    return t, sum(Sc), int(Wq[t])
