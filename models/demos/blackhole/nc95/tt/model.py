# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 composed device model (N3): 40 blocks over the 3-stream wide residual, LM head, MTP drafter.

    mesh = runtime.open_mesh(2); m = NC95Device(mesh, max_ctx=8192)
    st = m.new_state(); h = m.forward(tokens, st)            # prefill (tile-aligned start) or one decode token
    logits = m.logits(h)                                       # torch fp32 [T, vocab]

Embeddings stay on the host (bf16 rows, uploaded per call). Streams are fp32 device tensors replicated on the cards.
"""

from __future__ import annotations

import os
import time

import torch
import ttnn

from models.demos.blackhole.nc95 import config as C
from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint
from models.demos.blackhole.nc95.tt import dsmm
from models.demos.blackhole.nc95.tt import expert_cache
from models.demos.blackhole.nc95.tt import prefill_join as PJ
from models.demos.blackhole.nc95.tt import residency as RS
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import weights as Wt
from models.demos.blackhole.nc95.tt.dsa import DevPos, DSALayer, MaskCache, PrefillPos
from models.demos.blackhole.nc95.tt.fused import resid
from models.demos.blackhole.nc95.tt.gdp import GDPLayer
from models.demos.blackhole.nc95.tt.image_ids import embed_rows
from models.demos.blackhole.nc95.tt.moe import DenseFFN, MoELayer
from models.demos.blackhole.nc95.tt import moe as moe_mod
from models.demos.blackhole.nc95.tt.ops import DRAM, Ops


# N6a: decode / verify rows (<= 16) run each block's stream write and the reads that follow it as one fused program
# (tt/fused/resid); "0" = the composed ops.write / ops.read chain.
RESID_FUSED = os.environ.get("NC95_RESID_FUSED", "1") != "0"
# fused forward: the block outputs stay as the all-gathered TP partials and the fused write sums them (the all-reduce's
# slices + adds folded in; same order, bitwise; N6a item 4); off when a trace records the block outputs
DS_ACT_CORES = 8  # N29: the activation shard cores of every K = dim DRAM-sharded linear (tt/dsmm PLANS)
RESID_FOLD = os.environ.get("NC95_RESID_FOLD", "1") != "0"
# greedy head: [max logit, global argmax] per card as one program (tt/fused/head_argmax, N6c item 3; exact); 0 = max,
# eq, where, min, concat
HEAD_ARGMAX_FUSED = os.environ.get("NC95_HEAD_ARGMAX_FUSED", "1") != "0"
# N9 (default on after the N1 TF gate): prefill rows (> 16) through the fused residual-stream program too
# (tt/fused/resid run_rows: one core per row tile, the TP all-reduce adds folded into the write); "0" = the composed
# ops.write / ops.read chain for prefill
RESID_PREFILL = os.environ.get("NC95_RESID_PREFILL", "1") != "0"
# N26 / N33: prefill segment rows (prefill() / LaneDriver default; bounds the activation workspace). Longer segments
# amortize the per-call weight reads (routed experts, linears' interleaved copies) over more rows (8k prefill: 2048 ->
# 4096 -8.6%, -> 8192 -14%). N33: fixed at PREFILL_SEG_FIXED (8192) in every config (fixed-shapes policy); the serving
# open checks that its worst-case transient fits PREFILL_SEG_FRAC of the largest free block (with the device embedding
# released if that is larger) and fails loudly otherwise. Overrides: NC95_PREFILL_SEG=<rows> fixes a smaller size;
# NC95_PREFILL_SEG=auto = the N26 free-DRAM choice (largest of PREFILL_SEG_CHOICES that fits, else PREFILL_SEG_MIN).
# More than 8192 is refused (check_seg): the grouped experts' dispatch has room for about 9,500 rows in a pass.
PREFILL_SEG_FIXED = 8192
_SEG_ENV = os.environ.get("NC95_PREFILL_SEG", "")
PREFILL_SEG_AUTO = _SEG_ENV == "auto"
PREFILL_SEG = int(_SEG_ENV) if _SEG_ENV and not PREFILL_SEG_AUTO else (None if PREFILL_SEG_AUTO else PREFILL_SEG_FIXED)
PREFILL_SEG_MIN = 2048
# N33: prefill (rows > resid.MAX_ROWS, no trace dict) frees its dead activations at their last use: the embedded rows
# after the stream fan-out, each replaced residual stream S, the mixer / FFN inputs, and each block output y after its
# stream write (Python references kept them alive across the next layer: ~600 MB of the seg-8192 peak). Bitwise.
PREFILL_FREE = os.environ.get("NC95_PREFILL_FREE", "1") != "0"  # always allowed (the 262k / 2x131k configs' segment before N26)
PREFILL_SEG_CHOICES = (8192, 4096)


def check_seg(seg: int) -> int:
    """the segment, if the kernels have it"""
    if not 0 < seg <= PREFILL_SEG_FIXED:
        raise ValueError(f"nc95: a prefill segment of {seg} rows: a prompt goes through the model in pieces of at most {PREFILL_SEG_FIXED} rows "
                         f"(NC95_PREFILL_SEG={_SEG_ENV or 'not set'})")
    return seg


# fraction of the largest free block a segment's worst-case transient may take: the rest absorbs fragmentation (262k
# seg 4096 died at an ~0.8 GB need with 1.09 GB free: 324 MB free but no 101 MB block) and the program-cache growth
PREFILL_SEG_FRAC = float(os.environ.get("NC95_PREFILL_SEG_FRAC", "0.6"))
# N33: release the device embedding table (N22 stage 2, ~0.8 GB / card) during a prefill whose own worst-case need is
# over the budget with the table resident, when releasing it gives a larger budget (open_serving places the table
# under the top free block, so its hole merges); uploaded again from the pinned host copy after the prefill (~18 ms).
# Decode traces are released before every prefill; a moved upload releases them again and checks none survives.
# "0" = never, "force" = every prefill (tests).
EMB_EVICT = os.environ.get("NC95_EMB_EVICT", "1") != "0"
EMB_EVICT_FORCE = os.environ.get("NC95_EMB_EVICT", "1") == "force"
# test only: a per-card blocker (MB) allocated while the table is released; -1 = a table-sized blocker in the released
# hole itself, so every evicting prefill moves the table
EMB_EVICT_BLOCK_MB = int(os.environ.get("NC95_EMB_EVICT_BLOCK_MB", "0"))


def prefill_need_mb(seg: int, max_ctx: int = 0) -> float:
    """Worst-case prefill DRAM transient per card (MB) of a `seg`-row pass: 0.128 MB per row, no key-count term.
    Calibration (N33, n26_seg_peak graph capture, prefill + drafter frees, N32 fixed forms, DSA select for every pass
    with more than topk keys, int 66cc81a3 + N33 frees; re-measured with NC95_DSA_PREFILL_SELECT=2 on 9911f97a + N33,
    qE e_peak262k, identical): seg 8192 at 262k peaks 1037.3 MB at pass 0 (incl. the first prefill's persistents;
    top items: the 302 MB resid output, five 100.7 MB fp32 temps of DSA.project's layer_norm), 895-954 MB at every
    later depth, drafter 919.7 MB; 0.128 x 8192 = 1048.6. A long prompt's passes take the select path under SELECT=1
    and =2 alike (pos + T > topk), so the flip does not change these peaks. SELECT=2 adds the select path for passes
    of <= topk keys (rows <= 2048: resid and layer_norm items scale with rows; score blocks bounded by
    PREFILL_SCORE_MB). That small-pass peak is not measured separately; it is bounded by the 8192-row peak above.
    max_ctx is kept for callers; it does not matter."""
    return 0.128 * seg
# N32: fixed-shape serving. Prefill passes run on a fixed set of row forms (the pass rows `seg` and the tail forms
# below it, `prefill_forms`); a tail of n rows is padded to the smallest form >= n with pad tokens whose rows never
# reach state (GDP identity updates, zero cache rows, no expert routes) and whose outputs are never read. The DSA key
# width of a pass rounds up to the pass rows. So every prefill runs programs from a set fixed at open, and the serving
# open (`open_serving`) warms them all and forbids program-cache misses. (forward() keeps the dynamic shapes: the
# teacher-forcing / oracle tools.)
PAD_TOKEN = 0
PREFILL_FORMS = tuple(int(v) for v in os.environ["NC95_PREFILL_FORMS"].split(",")) if os.environ.get(
    "NC95_PREFILL_FORMS") else None


def prefill_forms(pass_rows: int) -> tuple[int, ...]:
    """The row forms of a prefill pass of `pass_rows` rows (ascending, the last = pass_rows): 32 .. 512 by powers of
    two, 768, then steps of 512 (N32 cost table: pad cost avg ~36 ms, worst ~72 ms per prompt; N34: 32 is a regular
    form: a follow-up turn's first pass is often a few rows). NC95_PREFILL_FORMS overrides the forms below pass_rows."""
    assert pass_rows % 32 == 0
    base = PREFILL_FORMS or (32, 64, 128, 256, 512, 768) + tuple(range(1024, pass_rows, 512))
    return tuple(sorted({f for f in base if 0 < f < pass_rows and f % 32 == 0} | {pass_rows}))


# N32: the DSA prefill key-width granule of a pass of `seg` rows (the width rounds a pass's key count up to it): at
# least DSA_GRAN, so the 2048-row passes of the 262k / 2x131k configs compile 32 / 16 widths instead of 128 / 64
DSA_GRAN = int(os.environ.get("NC95_DSA_GRAN", "8192"))


def dsa_gran(seg: int) -> int:
    return max(seg, DSA_GRAN)


def plan_prefill(P: int, pass_rows: int, room: int, forms: tuple[int, ...] | None = None) -> list[tuple[int, int, int]]:
    """Passes (start, real rows, form rows) of a P-token prefill from 0: full passes of pass_rows, then the tail padded
    to the smallest form; a pass never reaches past `room` (the cache rows): a tail that does is split greedily into
    the largest forms that fit (the last 32 rows before the cache end: a 32-row form). plan_continue(P, 0)."""
    return [(a, n, F) for a, _, n, F in plan_continue(P, 0, pass_rows, room, forms)]


def plan_continue(P: int, start: int, pass_rows: int, room: int, forms: tuple[int, ...] | None = None,
                  cross_grid: bool = False) -> list[tuple[int, int, int, int]]:
    """N34: passes (a, front, n, F) of a prefill of positions [start, P) on a state that holds [0, start): pass rows
    a .. a+F-1 (a tile-aligned), of which rows front .. front+n-1 are the tokens a+front .. a+front+n-1; the first pass
    has front = start % 32 (rows before it: history, GDP identity rows, cache rows kept), every later pass front = 0.
    A pass ends at the next multiple of pass_rows (the grid; unless `cross_grid`), at P, or where its form ends; it
    never reaches past `room`. start 0: the cold plan (full passes, the tail on the smallest covering form, the greedy
    split near the cache end); start a grid point: that plan's suffix, so a state saved at a grid point continues
    with exactly the cold passes (tests/test_prefix_no_device)."""
    assert 0 <= start < P <= room, (start, P, room)
    forms = forms or prefill_forms(pass_rows)
    out = []
    a, front, pos = start // 32 * 32, start % 32, start
    while pos < P:
        limit = P if cross_grid else min(P, (a // pass_rows + 1) * pass_rows)
        n_max = min(limit - pos, pass_rows - front)
        fits = [f for f in forms if a + f <= room] or [32]  # (a tail within 64 rows of the cache end: one tile row)
        assert a + fits[0] <= room and front < fits[0], (a, front, room, forms)
        cover = [f for f in fits if f >= front + n_max]
        F = cover[0] if cover else fits[-1]
        n = min(n_max, F - front)
        out.append((a, front, n, F))
        pos += n
        a, front = pos // 32 * 32, pos % 32
        assert front == 0 or pos == P, ("a pass ended off the tile grid", out)
    return out


def chunk_passes(P: int, start: int, pass_rows: int, room: int, stop: int | None = None,
                 forms: tuple[int, ...] | None = None) -> list[tuple[int, int, int, int]]:
    """N54 S3a: the passes of plan_continue(P, start) that a chunk ending at `stop` runs: every pass ending at or below
    stop (all of them for stop None or >= P). The rest is plan_continue(P, last end): a later chunk resumes exactly
    the remaining plan, so chunked passes equal the unchunked ones (W18 option W)."""
    plan = plan_continue(P, start, pass_rows, room, forms)
    if stop is None or stop >= P:
        return plan
    return [p for p in plan if p[0] + p[1] + p[2] <= stop]


# N11 item 3: the MTP drafter's RMS norms as fused one-stream reads (tt/fused/resid; decode / draft rows <= 16; the
# drafter's prefill pass stays composed)
MTP_NORM_FUSED = os.environ.get("NC95_MTP_NORM_FUSED", "1") != "0"
MTP_NORM_MAX_ROWS = resid.MAX_ROWS  # (mtp_x's composed path has a local named resid)
# N49 (H2): the MTP layer's attention and MoE all-reduces as gathered parts (N39 rows form) summed inside the following
# one-stream norms with the residual add folded in (resid.run add=): bitwise the composed all-reduce + ttnn.add (TP > 1).
MTP_AR_FOLD = os.environ.get("NC95_MTP_AR_FOLD", "1") != "0"
# N13: concurrent sequences (lanes). Default 1; 2 = two sequences decoded together (tt/lanes.py), each at most
# LANE_MAX_CTX context. Per-lane state is a list of B new_state() dicts; forward_x / mtp_x take such a list with a
# lanes position (tt/lanes.LanePos) and run every row-wise op on all B x rows rows, the mixers per lane.
LANES = int(os.environ.get("NC95_LANES", "1"))
LANE_MAX_CTX = 131072


# SP1: short prompts of one vLLM step run their prefill in lockstep (NC95Device.prefill_group). 0 (default): never, and
# nothing is allocated for it.
JOIN = PJ.switch("NC95_PREFILL_JOIN")


def lane_layer(st, bi):
    """the block-bi mixer state of `st`: one dict (B=1) or the list of every lane's (st = list of lane states)"""
    return [s["layers"][bi] for s in st] if isinstance(st, list) else st["layers"][bi]


def lane_mtp(st):
    return [s["mtp"] for s in st] if isinstance(st, list) else st["mtp"]


def _has_snap(ls):
    return "snap" in (ls[0] if isinstance(ls, list) else ls)


def _lane_rows(pos, x):
    """rows per lane of x (all rows at B=1)"""
    T = int(tuple(x.shape)[-2])
    lanes = getattr(pos, "lanes", None)
    return T // len(lanes) if lanes else T


def _conn(ck, prefix, max_forget):
    s = torch.sigmoid
    return {
        "read": s(ck.f32(prefix + ".reader.read_logit")).tolist(),
        "write": (2.0 * s(ck.f32(prefix + ".writer.write_logit"))).tolist(),
        "ret": (1.0 - max_forget * s(-ck.f32(prefix + ".writer.discount.retention_logit"))).tolist(),
    }


def release_failed_pass(e: BaseException, masks=None) -> None:
    """N35: drop the device tensors a failed prefill pass still holds: the finished frames' locals in the exception's
    traceback (traceback.clear_frames; the running frames stay), the mask cache, then a collection for cycles."""
    import gc
    import traceback

    traceback.clear_frames(e.__traceback__)
    if masks is not None:
        masks.clear()
    gc.collect()


class NC95Device:
    load_parts = {}  # the seconds of the load's parts, for the serving open's log

    def __init__(self, mesh, max_ctx: int = 8192, blocks: list[int] | None = None, load_mtp: bool = True,
                 cache: str | None = None, load_head: bool | None = None,
                 lanes: int | None = None, paged_shared_blocks: int | None = None):
        """blocks: subset of block indices to build (None = all); used by the per-block tests. lanes: concurrent
        sequences (None = NC95_LANES, default 1); above 1 each lane's context is at most LANE_MAX_CTX (131072).
        paged_shared_blocks (N54 S2, with NC95_KV_PAGED=1): the lanes share one pool of that many usable blocks, so a
        lane's context may reach max_ctx up to the B=1 limit; memory is the pool's, not lanes x max_ctx."""
        t0 = time.time()
        self.lanes = LANES if lanes is None else int(lanes)
        if paged_shared_blocks:
            self.paged_shared_blocks = int(paged_shared_blocks)
        if self.lanes > 1 and max_ctx > LANE_MAX_CTX and not self.paged_shared_blocks:
            raise ValueError(f"nc95: {self.lanes} lanes allow at most {LANE_MAX_CTX} context per lane (asked {max_ctx})")
        self.mask_table = None  # N53 (open_masks)
        self.decoders = []  # traced decoders on this model (tt/decode.py); see release_traces
        self.evict_log = []  # N33: embedding release / upload records around prefills (addresses, moved, recaptured)
        self.mesh = mesh
        self.ops = ops = Ops(mesh)
        self.tp = ops.tp
        self.d = d = C.load_dims()
        self.ck = ck = Checkpoint(C.CHECKPOINT_DIR)
        self.cache_dir = cache or C.cache_dir(self.tp)  # of the weights
        self.max_ctx = max_ctx
        sel = set(range(len(d.blocks))) if blocks is None else set(blocks)
        experts = [bi for bi in sorted(sel) if d.blocks[bi]["ffn"] == "moe"]
        if self.tp != 2 and (experts or load_mtp):
            raise ValueError(f"nc95 needs two cards: each has half of every expert, and this mesh has {self.tp}. On one card only blocks "
                             f"without experts can be built, and no MTP block (asked: blocks {experts} with experts, load_mtp={load_mtp})")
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
        if blocks is None if load_head is None else load_head:
            names.append("head")
        if load_mtp:
            names += ["mtp.linear"] + [f"mtp.dsa{s}" for s in (".wqkv", ".iwq", ".iwp", ".wo")] + \
                [f"mtp.moe{s}" for s in (".gate", ".down", ".up", ".sw1", ".sw2", ".w1", ".w2")]
        from models.demos.blackhole.nc95.tt import head as head_mod

        # N31: the head is loaded and relaid first (chunks above it, then the interleaved head freed), so the other
        # weights fill its old place: relaid last it leaves a ~428 MB hole below the free block (q2b: 262k largest
        # free block 0.940 -> 0.748 GB, B=2 prefill segment 8192 -> 4096)
        # N38 S5: the streamed (cached) MoE layers' full expert weights stay on the host (tt/stream); never loaded
        self._xcfg = expert_cache.config_from_env()
        experts_format = C.expert_format()  # of the trunk's experts; the drafter's are always bf4
        streamed = expert_cache.streamed_blocks(self._xcfg, d.blocks)
        skip = {f"L{d.blocks[bi]['mixer_idx']}.moe{s}" for bi in streamed if bi in sel for s in (".w1", ".w2")}
        names = [n for n in names if n not in skip]
        t1 = time.time()
        W = {"head": head_mod.ChunkedHead(Wt.load(mesh, self.tp, ["head"], cache)["head"])} if "head" in names else {}
        W.update(Wt.load(mesh, self.tp, [n for n in names if n != "head"], cache, experts_format))
        self.W = W
        if dsmm.ENABLED:  # N8 item 2: the dense decode linears' weights DRAM-sharded (device relayout, cache unchanged)
            dense = (".wqkvz", ".wdb", ".wo", ".wqkv", ".iwq", ".iwp", ".gate", ".down", ".up", ".sw1", ".sw2")
            ops.ds.relayout(W, [n for n in names if n.endswith(dense) or (".ffn." in n and n.endswith((".w1", ".w2")))
                                or n == "mtp.linear"])
        self.load_parts = {"weights": time.time() - t1}
        self.layers = {}
        mf = d.max_forget
        for bi, b in enumerate(d.blocks):
            if bi not in sel:
                continue
            mi = b["mixer_idx"]
            pre = f"layers.{mi}."
            ca = _conn(ck, pre + "attention_connection", mf)
            L = {"kind": b["mixer"], "ffn": b["ffn"], "attn_norm": self._vec(pre + "attention_norm.weight"),
                 "conn_a": self._fac(ca), "conn_a_h": ca, "attn_norm_r": self._vec_r(pre + "attention_norm.weight")}
            if b["mixer"] == "gdp":
                L["mixer"] = GDPLayer(ops, W, f"L{mi}.gdp", ck, pre + "attention.", d)
            else:
                L["mixer"] = DSALayer(ops, W, f"L{mi}.dsa", ck, pre + "attention.", d, max_ctx)
            if b["ffn"] == "dense":
                fp = f"layers.{b['ffn_idx']}."
                L["ffn_norm"] = self._vec(fp + "ffn_norm.weight")
                L["ffn_norm_r"] = self._vec_r(fp + "ffn_norm.weight")
                L["conn_f_h"] = _conn(ck, fp + "ffn_connection", mf)
                L["conn_f"] = self._fac(L["conn_f_h"])
                L["ffn_mod"] = DenseFFN(ops, W, f"L{b['ffn_idx']}.ffn", d)
            elif b["ffn"] == "moe":
                L["ffn_norm"] = self._vec(pre + "ffn_norm.weight")
                L["ffn_norm_r"] = self._vec_r(pre + "ffn_norm.weight")
                L["conn_f_h"] = _conn(ck, pre + "ffn_connection", mf)
                L["conn_f"] = self._fac(L["conn_f_h"])
                L["short_read_h"] = torch.sigmoid(ck.f32(pre + "shortcut_moe_reader.read_logit")).tolist()
                L["short_read"] = ops.factors(L["short_read_h"])
                L["short_norm"] = self._vec(pre + "shortcut_moe_pre_norm.weight")
                L["short_norm_r"] = self._vec_r(pre + "shortcut_moe_pre_norm.weight")
                L["ffn_mod"] = MoELayer(ops, W, f"L{mi}.moe", ck, pre, d, streamed=bi in streamed)
            self.layers[bi] = L
        self.readout_h = torch.sigmoid(ck.f32("wide_residual_readout.read_logit")).tolist()
        self.readout = ops.factors(self.readout_h)
        self.ones3 = ops.factors([1.0, 1.0, 1.0])
        self.final_norm = self._vec("norm.weight")
        self.final_norm_r = self._vec_r("norm.weight")
        self.emb = ck.get("tok_embeddings.weight")
        self.mtp = None
        if load_mtp:
            p = "mtp_layers.0."
            self.mtp = {
                "norm_e": self._vec("mtp_norm_e.weight"), "norm_h": self._vec("mtp_norm_h.weight"),
                "norm": self._vec("mtp_norm.weight"), "attn_norm": self._vec(p + "attention_norm.weight"),
                "short_norm": self._vec(p + "shortcut_moe_pre_norm.weight"), "ffn_norm": self._vec(p + "ffn_norm.weight"),
                "dsa": DSALayer(ops, W, "mtp.dsa", ck, p + "attention.", d, max_ctx),
                "moe": MoELayer(ops, W, "mtp.moe", ck, p, d),
            }
            if MTP_NORM_FUSED:  # N11: the norm weights replicated on the 32 rows of a tile row (tt/fused/resid)
                for k, name in (("norm_e", "mtp_norm_e.weight"), ("norm_h", "mtp_norm_h.weight"), ("norm", "mtp_norm.weight"),
                                ("attn_norm", p + "attention_norm.weight"), ("short_norm", p + "shortcut_moe_pre_norm.weight"),
                                ("ffn_norm", p + "ffn_norm.weight")):
                    self.mtp[k + "_r"] = self._vec_r(name)
        self.masks = MaskCache(mesh)
        self.vocab_ar = self.vocab_arange() if "head" in W else None
        self._key_ar = {}
        # N38 expert cache (NC95_EXPERT_CACHE; off: None, the decoders' traces are plain ttnn traces)
        self.cache_path = None
        cfg = self._xcfg
        if cfg is not None:
            from models.demos.blackhole.nc95.tt.cache_path import CachePath

            self.cache_path = CachePath(self, cfg)
            self.load_parts = {**self.load_parts, **self.cache_path.load_parts}
        self.load_s = time.time() - t0

    def _vec_r(self, name):
        """the norm weight replicated on the 32 rows of its tile row (tt/fused/resid)"""
        return resid.replicate_rows(self.ck.f32(name), self.mesh)

    def _fac(self, conn):
        return {k: self.ops.factors(v) for k, v in conn.items()}

    def _vec(self, name):
        return ttnn.from_torch(
            self.ck.f32(name).reshape(1, 1, 1, -1).contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            device=self.mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh), memory_config=DRAM,
        )

    # ------------------------------------------------------------------------------------------------ state
    # N54 paged pools (nc95-internal; tt/paged.py). The class attributes let tests pick the block size and order.
    paged_bs = None  # None = paged.BLOCK_ROWS
    paged_order = "ascending"  # contiguous extents per lane (sparse_sdpa's L1 staging covers them)
    paged_lanes = None  # None = self.lanes; a tool holding two state sets (n13 smoke: on / off drivers) asks for more
    _pools = None
    # N54 S2: usable blocks of ONE pool the lanes share (paged_pool.SharedBlockPool: blocks handed out as streams grow,
    # by kv_grow before every pass / step). None = S1 (fixed max_ctx rows per lane). nc95-internal (tools / tests set
    # it); data structures for 1..4 lanes (packed slots, one table row each), enabled for paged_pool.ENABLED_LANES.
    paged_shared_blocks = None
    _paged_held = None
    # S2: callable(lane) -> rows | None, set by the serving backend: an idle lane's history to the host (the prefix
    # cache's N48 spill) before the shared pool takes its blocks back (SharedBlockPool._reclaim). It must not change
    # the pool (the pool finishes the lane after it). None: the history is dropped.
    kv_idle_release = None
    # S2: the serving open's warm (tt/serving.warm_blocks) maps every lane onto one block set and puts the pool back
    # after it: the hand-out below is off meanwhile
    _kv_warm = False

    def _paged_lane(self, lane):
        """S1: chain-owned fixed blocks, max_ctx rows per lane (self.lanes lanes); allocated on the first state.
        S2 (paged_shared_blocks): the lane's table row only; its blocks come from kv_grow."""
        from models.demos.blackhole.nc95.tt import paged

        shared = bool(self.paged_shared_blocks)
        nl = self.paged_lanes or self.lanes
        if self._pools is None:
            bs = self.paged_bs or paged.BLOCK_ROWS
            if shared:
                from models.demos.blackhole.nc95.tt import paged_pool

                if nl > paged_pool.ENABLED_LANES:
                    raise ValueError(f"nc95 paged: {nl} lanes on one shared pool (enabled: {paged_pool.ENABLED_LANES}; "
                                     "more wait for the user)")
                pool = paged_pool.SharedBlockPool(1 + int(self.paged_shared_blocks), bs, self.max_ctx, lanes=nl,
                                                  spill=None, release=self._kv_release_idle)
            else:
                per = -(-self.max_ctx // bs)
                pool = paged.BlockPool(1 + per * nl, bs, self.paged_order)
            dsa = [L["mixer"] for L in self.layers.values() if L["kind"] != "gdp"]
            self._dsa_slot = {id(x): i for i, x in enumerate(dsa + ([self.mtp["dsa"]] if self.mtp is not None else []))}
            t0 = time.time()
            self._pools = paged.Pools(self.mesh, len(self._dsa_slot), 2 * dsa[0].hd, dsa[0].ihd, pool, self.max_ctx)
            self.load_parts = {**self.load_parts, "KV pool": time.time() - t0}
            self._paged_held = set()
            if shared:
                print(f"nc95 paged: shared pool open lanes {nl} rows {self.max_ctx} blocks {pool.nblocks} bs {bs} "
                      f"states {len(self._dsa_slot)}", flush=True)
            else:
                print(f"nc95 paged: pool open lanes {nl} rows {self.max_ctx} blocks {pool.nblocks} "
                      f"bs {bs} states {len(self._dsa_slot)} order {self.paged_order}", flush=True)
        P = self._pools
        if lane is None:
            lane = next((l for l in range(nl) if l not in self._paged_held), None)
            if lane is None:
                raise ValueError(f"nc95 paged: every one of the {nl} lanes holds a state (release_state first)")
        if shared:
            if lane in self._paged_held:
                raise ValueError(f"nc95 paged: lane {lane} already holds a state")
        else:
            P.pool.assign(lane, self.max_ctx)
            P.sync()
        self._paged_held.add(lane)
        return P.view(lane)

    def release_state(self, st):
        """N54: give a paged state's lane back (its blocks return to the pool). No-op for flat states."""
        lane = st.pop("lane", None)
        if lane is not None:
            P = self._pools
            self._paged_held.discard(lane)
            if self.paged_shared_blocks:
                if lane in P.pool.lanes:
                    P.pool.finish(lane)
            else:
                P.pool.free = P.pool.lanes.pop(lane) + P.pool.free
            P.sync()

    # -- N54 S2: the shared pool's hand-out (no-ops unless paged_shared_blocks)
    def kv_grow(self, st, end: int):
        """the lane of `st` covers logical rows < end before a pass / step that writes them is enqueued (a lane with no
        stream starts one, cold); copies on write run, then the table is flushed (one upload if it changed)"""
        if self._kv_warm:
            return
        if not self.paged_shared_blocks or not isinstance(st, dict) or "lane" not in st:
            return
        P = self._pools
        lane = st["lane"]
        if lane not in P.pool.lanes:
            P.pool.admit(lane)
        P.pool.ensure(lane, int(end))
        copies = P.pool.take_copies()
        if copies:
            self._kv_copy_blocks(copies)
        P.sync()

    def _kv_release_idle(self, lane):
        hook = self.kv_idle_release
        return None if hook is None else hook(lane)

    def kv_idle(self, st):
        """the request on `st`'s lane ended; the lane keeps its blocks (its history) until the pool needs them"""
        if self._kv_warm:
            return
        if self.paged_shared_blocks and isinstance(st, dict) and st.get("lane") in self._pools.pool.lanes:
            self._pools.pool.set_idle(st["lane"])

    def kv_busy(self, st):
        """a request starts on `st`'s lane (from its prefill: never reclaimed while it runs or its prompt loads)"""
        if self._kv_warm:
            return
        if self.paged_shared_blocks and isinstance(st, dict) and "lane" in st:
            self._pools.pool.set_busy(st["lane"])

    def _kv_copy_blocks(self, copies):
        raise NotImplementedError(f"nc95 paged: {len(copies)} block copies on write: the device copy (copy_blocks) is "
                                  "not built yet (N54 S2 wiring, attach comes with the prefix cache)")

    def kv_finish(self, st, rows: int | None = None, clean_rows: int = 0):
        """the stream on `st`'s lane ended: rows None = nothing kept (its blocks go back), else its rows [0, rows) stay
        as a pool point (returned)"""
        if self._kv_warm:
            return None
        if not self.paged_shared_blocks or "lane" not in st:
            return None
        P = self._pools
        if st["lane"] not in P.pool.lanes:
            return None
        pt = P.pool.finish(st["lane"], rows, clean_rows)
        P.sync()
        return pt

    # -- N54 S3b: packed slots (live streams on states 0..n-1; a stream changes slot by a swap of the states' contents)
    def lane_tensors(self, st) -> list:
        """the fixed per-lane device tensors of `st` that a slot swap copies (the decoders' traces read them at their
        addresses, so the contents move, not the tensors): per GDP layer S and the conv window, the verify snapshots
        and input history once a speculative decoder allocated them; per DSA state (target layers, then the MTP
        drafter) its small dense K / V (the paged caches are the shared pool's: the lane's table row moves instead);
        the prefill's last-hidden buffer (N52). Flat (unpaged) caches are refused: swapping them would copy whole
        contexts."""
        from models.demos.blackhole.nc95.tt.prefix_store import dsa_states, gdp_states, gdp_tensors

        out = []
        for s in gdp_states(self, st):
            out += gdp_tensors(s)
            snap = dict.get(s, "snap")
            if snap is not None:
                out += list(snap) if isinstance(snap, list) else [snap]
                out.append(dict.get(s, "hist"))
        for s in dsa_states(self, st):
            if "pv" not in s:
                raise ValueError("nc95: a slot swap needs the shared paged pool (NC95_KV_PAGED=1, 3-4 streams)")
            out += [s["k"], s["v"]]
        if st.get("h_last_buf") is not None:
            out.append(st["h_last_buf"])
        return out

    def swap_lane_states(self, sa, sb, one_way: bool = False):
        """N54 S3b: the streams on states `sa` and `sb` trade slots: their fixed device tensors (lane_tensors) swap
        contents through one scratch tensor per shape (eager copies; the programs are warmed at the serving open, the
        scratch freed again: allocation-neutral), the shared pool's table rows swap (flushed here), and so do the host
        fields (position, the prefill's hidden). one_way: `sb`'s contents are copied into `sa` only (sb held nothing
        the caller keeps; it is left as a copy). No step may be in flight; a pending folded commit is settled first."""
        from models.demos.blackhole.nc95.tt.prefix_store import gdp_states, settle

        if sa is sb:
            return 0
        pooled = bool(self.paged_shared_blocks) and not self._kv_warm
        if pooled and one_way and sa["lane"] in self._pools.pool.lanes:
            raise ValueError(f"nc95: a one-way slot move onto lane {sa['lane']}, which still holds blocks")
        settle(gdp_states(self, sa) + gdp_states(self, sb))
        ta, tb = self.lane_tensors(sa), self.lane_tensors(sb)
        if len(ta) != len(tb):
            raise ValueError(f"nc95: slot swap of states with {len(ta)} / {len(tb)} tensors")
        scratch = {}
        try:
            for x, y in zip(ta, tb):
                if one_way:
                    ttnn.copy(y, x)
                    continue
                key = (tuple(x.shape), x.dtype, x.layout)
                t = scratch.get(key)
                if t is None:
                    t = scratch[key] = ttnn.allocate_tensor_on_device(ttnn.Shape(list(x.shape)), x.dtype, x.layout,
                                                                     self.mesh, x.memory_config())
                ttnn.copy(x, t)
                ttnn.copy(y, x)
                ttnn.copy(t, y)
        finally:
            for t in scratch.values():
                ttnn.deallocate(t)
        if pooled:
            self._pools.pool.swap(sa["lane"], sb["lane"])
            self._pools.sync()
        sa["pos"], sb["pos"] = sb["pos"], (sb["pos"] if one_way else sa["pos"])
        if "h_last_buf" not in sa:  # (with the buffer, h_last is that buffer: its contents moved above)
            ha, hb = sa.get("h_last"), sb.get("h_last")
            if one_way:  # sb keeps no reference (its next prefill would free the tensor sa now holds)
                if ha is not None and ha is not hb:
                    ttnn.deallocate(ha)
                sa["h_last"], sb["h_last"] = hb, None
            else:
                sa["h_last"], sb["h_last"] = hb, ha
        return len(ta) * (1 if one_way else 3)

    def new_state(self, mtp: bool = True, lane: int | None = None):
        from models.demos.blackhole.nc95.tt import paged

        if not paged.PAGED:
            st = {"pos": 0, "layers": {bi: L["mixer"].new_state() for bi, L in self.layers.items()}}
            if mtp and self.mtp is not None:
                st["mtp"] = self.mtp["dsa"].new_state()
            return self._residency_buffers(st)
        pv = self._paged_lane(lane)
        pg = lambda x: (self._pools, self._dsa_slot[id(x)], pv)  # noqa: E731
        st = {"pos": 0, "lane": pv.lane,
              "layers": {bi: (L["mixer"].new_state() if L["kind"] == "gdp" else L["mixer"].new_state(paged=pg(L["mixer"])))
                         for bi, L in self.layers.items()}}
        if mtp and self.mtp is not None:
            st["mtp"] = self.mtp["dsa"].new_state(paged=pg(self.mtp["dsa"]))
        return self._residency_buffers(st)

    def _residency_buffers(self, st):
        if RS.RESIDENT:  # N52: the prefill's last target hidden lives in one buffer per state (allocated before captures)
            st["h_last_buf"] = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, self.d.dim]), ttnn.bfloat16,
                                                              ttnn.TILE_LAYOUT, self.mesh, DRAM)
            if JOIN and self.lanes > 1:  # SP1: a group member's drafter hidden waits here for its decoder's start()
                st["g_last_buf"] = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, self.d.dim]), ttnn.bfloat16,
                                                                  ttnn.TILE_LAYOUT, self.mesh, DRAM)
        return st

    def reset_state(self, st):
        """Reuse `st` for a new sequence: zero the GDP states in place (KV rows past the position are masked).
        N54 S2: the lane's stream ends (its blocks go back to the shared pool)."""
        self.kv_finish(st)
        for bi, L in self.layers.items():
            if L["kind"] == "gdp":
                GDPLayer.reset_state(st["layers"][bi])
        st["pos"] = 0

    def embed(self, tokens):
        """the tokens' embeddings on the cards; at the places of an image (tt/image_ids) the image's rows (self.images)"""
        x = embed_rows(self.emb, tokens, getattr(self, "images", None))
        return ttnn.from_torch(
            x.view(1, 1, -1, self.d.dim), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.mesh,
            mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh), memory_config=DRAM,
        )

    # ------------------------------------------------------------------------------------------------ blocks
    def block(self, bi, S, st, pos, trace=None):
        """S: streams fp32 [1, 3, T, D]; pos: int (host masks) or DevPos."""
        ops, L = self.ops, self.layers[bi]
        real = getattr(pos, "nreal", None)
        xm = ops.read(S, L["conn_a"]["read"], L["attn_norm"])
        xs = ops.read(S, L["short_read"], L["short_norm"]) if L["ffn"] == "moe" else None
        ls = lane_layer(st, bi)
        if L["kind"] == "gdp":
            dev = not isinstance(pos, int)  # DevPos / LanePos: traced multi-row steps keep the per-token recurrence
            y = L["mixer"](xm, ls, verify=dev and _has_snap(ls) and _lane_rows(pos, xm) > 1, chunked=not dev, real=real,
                           front=getattr(pos, "front", 0))
        else:
            y = L["mixer"](xm, ls, pos, self.masks)
        if trace is not None:
            trace[(bi, "mixer")] = y
        S = ops.write(S, L["conn_a"]["ret"], L["conn_a"]["write"], y)
        if L["ffn"] != "none":
            xf = ops.read(S, L["conn_f"]["read"], L["ffn_norm"])
            y = L["ffn_mod"](xf) if L["ffn"] == "dense" else L["ffn_mod"](xs, xf, real=real, front=getattr(pos, "front", 0))
            if trace is not None:
                trace[(bi, "ffn")] = y
            S = ops.write(S, L["conn_f"]["ret"], L["conn_f"]["write"], y)
        return S

    def forward(self, tokens, st, trace=None):
        """Advance `st` by `tokens` (one decode token, or a prefill chunk starting tile-aligned).
        Returns the final normed hidden, bf16 [1, 1, T, 3072] replicated."""
        tokens = torch.as_tensor(tokens, dtype=torch.long).reshape(-1)
        T = tokens.numel()
        pos = st["pos"]
        assert pos + T <= self.max_ctx, (pos, T, self.max_ctx)
        h = self.forward_x(self.embed(tokens), st, pos, trace, own_x=True)
        st["pos"] = pos + T
        self.masks.clear()
        return h

    def prefill(self, tokens, st, seg: int | None = None, mtp: bool = False, params=None, hook=None, stop=None):
        """Prefill the prompt `tokens` (the whole sequence, history included) from the state's position st["pos"]
        (0: a cold prefill; N34: > 0, a continuation on a state that holds tokens[:st["pos"]]) in passes of `seg` rows
        (default PREFILL_SEG; plan_continue). Returns (next token: greedy, or sampled under `params` (N23), drafter output
        hidden of the last row or None). With mtp the drafter KV rows start..P-1 are written too (row j: token j+1,
        target hidden j); its row start-1 is the caller's (it holds token `start` if the state's last step wrote it with
        that token, else `mtp_row` rewrites it). The target's final hidden of row P-1 is kept as st["h_last"].
        hook(st, b) (N34: the prefix cache's grid points) runs after each pass (target and drafter) that ends at b < P.
        N54 S3a stop (a chunk of the prompt, vLLM chunked prefill): run only the passes of the whole prompt's plan that
        end at or below `stop` (< P) and return (None, None) with st["pos"] at the last such end; rows past it carry
        over to the next call (plan_continue's suffix from any pass end is the remaining plan, so the chunks together
        run exactly the unchunked passes). A stop below the first pass end computes nothing and touches nothing."""
        tokens = [int(t) for t in tokens]
        P = len(tokens)
        seg = seg or PREFILL_SEG or self.prefill_seg()
        assert 0 <= st["pos"] < P and seg % 32 == 0, (st["pos"], P)
        served = getattr(self, "serving", None)  # N32: open_serving warmed the passes of one segment size
        assert served is None or seg == served["seg"], ("prefill segment differs from the served one", seg, served["seg"])
        passes = chunk_passes(P, st["pos"], seg, self.cache_rows(), stop)
        if not passes:
            return None, None
        self.release_traces()  # prefill runs programs for new shapes: no captured trace may be alive (decode.py)
        if self.cache_path is not None:  # N38: a prompt starts (the cache's reset mode)
            self.cache_path.note_prompt()
        # N34: a continuation's passes are its plan's (the first one up to the next grid point): size the eviction
        # decision by its largest form, not min(P, seg) (a short follow-up on a long conversation keeps the table)
        rows = max(F for _, _, _, F in passes)
        if not self._prefill_evicts(P, seg, rows):
            return self._prefill_fixed(tokens, st, seg, mtp, params, hook, passes)
        emb, blk = self.emb_dev, None
        emb.release()
        rec = {"P": P, "release_addr": emb.released_addr}
        if EMB_EVICT_BLOCK_MB:  # test: a blocker in the hole forces the upload elsewhere
            from models.demos.blackhole.nc95.tt import fused as F

            if EMB_EVICT_BLOCK_MB < 0:  # table-sized blockers until one takes the released hole (first-fit fills
                blk = []                # every lower hole of that size first); only that one is kept, so the upload
                for _ in range(16):     # lands in another hole (lower ones free again): every evicting prefill moves
                    blk.append(F.allocate((1, 1, emb.V, emb.D // emb.tp), ttnn.bfloat16, ttnn.ROW_MAJOR_LAYOUT, self.mesh))
                    if blk[-1].buffer_address() >= emb.released_addr:
                        break
                keep = blk[-1] if blk[-1].buffer_address() == emb.released_addr else None
                for b in blk:
                    if b is not keep:
                        ttnn.deallocate(b)
                blk = [keep] if keep is not None else []
            else:
                blk = [F.allocate((1, 1, EMB_EVICT_BLOCK_MB * 256, 1024), ttnn.float32, ttnn.TILE_LAYOUT, self.mesh)]
        try:
            return self._prefill_fixed(tokens, st, seg, mtp, params, hook, passes)
        except BaseException as e:
            # N35: a failed pass's tensors are still referenced by the exception's frames; the table upload below
            # needs their DRAM back (post2 g_gate262 2026-12-22: OOM uploading the 805 MB table after a miss).
            # Their locals go (the traceback keeps the lines), then the masks; the caller resets the state.
            release_failed_pass(e, self.masks)
            raise
        finally:
            try:
                emb.upload()
            except RuntimeError:  # test blocker: no other table-sized hole, so the forced move is impossible
                if not blk:
                    raise
                for b in blk:
                    ttnn.deallocate(b)
                blk = None
                rec["blocker_dropped"] = True
                emb.upload()
            for b in blk or ():
                ttnn.deallocate(b)
            rec.update({"upload_addr": emb.w.buffer_address(), "moved": emb.moved, "recaptured": emb.moved})
            if emb.moved:  # every trace captured against the old address must go (all decoders, lanes, buckets)
                self.release_traces(force=True)
                held = [type(d).__name__ for d in self.decoders if getattr(d, "traces", None)]
                if held:
                    raise RuntimeError(f"nc95: embedding table moved but traces survive release: {held}")
            self.evict_log.append(rec)
            print(f"nc95: embedding evict {rec}", flush=True)

    def _prefill_evicts(self, P: int, seg: int, rows: int | None = None) -> bool:
        """(N33) release the device table for this prefill iff the prompt's own worst-case need (rows: the largest pass
        form of the prefill, N34; default min(P, seg), a cold prefill's) is
        over the largest free block with the table resident (fixed segment), or (NC95_PREFILL_SEG=auto) over the
        resident budget while releasing raises the budget (both from _budgets)."""
        emb = getattr(self, "emb_dev", None)
        if not EMB_EVICT or emb is None or not emb.resident:
            return False
        if EMB_EVICT_FORCE:
            return True
        rb, eb = self._budgets()
        if not PREFILL_SEG_AUTO:
            # N33 fixed segment: the open's fit proof (fit check (a)) is the form-seg warm with the table released, so
            # a prefill runs with the table resident only when its estimated peak fits in the largest free block with
            # the table resident. Not the budget gain of the auto rule below: the table's hole need not border the
            # largest block (qD 262k: gain 0 -> no eviction -> OOM in the first pass), yet the pass uses both.
            return prefill_need_mb(min(P, seg) if rows is None else rows) > rb / PREFILL_SEG_FRAC
        return eb > rb and prefill_need_mb(min(P, seg) if rows is None else rows, P) > rb

    def _budgets(self):
        """(N33) (resident, released) prefill budgets in MB: PREFILL_SEG_FRAC x the largest free DRAM block with the
        device table resident / released. Set by serving.open_serving at the end of the open; else measured once here
        (release, look, upload; call after every buffer is allocated)."""
        if getattr(self, "_budget_mb", None) is None:
            v = R.dram_view(self.mesh)
            rb = eb = PREFILL_SEG_FRAC * v["largest_free_gb"] * 1e3
            emb = getattr(self, "emb_dev", None)
            if emb is not None and emb.resident:
                emb.release()
                try:
                    eb = PREFILL_SEG_FRAC * R.dram_view(self.mesh)["largest_free_gb"] * 1e3
                finally:
                    emb.upload()
                    if emb.moved:
                        self.release_traces(force=True)
            self._budget_mb = (rb, eb)
        return self._budget_mb

    # ------------------------------------------------------------------------------------------------ N32 fixed forms
    def cache_rows(self) -> int:
        return (self.max_ctx + 31) // 32 * 32

    def row_mask(self, F: int, n: int, front: int = 0, slot: int = 0):
        """[1, 1, F, 1] bf16 device row mask (1 on rows front..n-1), one persistent buffer per form (values written per
        pass: no program); None when every row is real (n == F, front 0). slot (SP1): passes of one form that run in
        lockstep hold different values, so each has its own buffer (0: the one every single pass uses)."""
        if n == F and not front:
            return None
        masks = self.__dict__.setdefault("_rowmask", {})
        key = (F, slot) if slot else F
        if key not in masks:
            masks[key] = ttnn.from_torch(torch.zeros(1, 1, F, 1), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                       device=self.mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh),
                                       memory_config=DRAM)
        r = torch.arange(F)
        v = ((r >= front) & (r < n)).to(torch.float32).view(1, 1, F, 1)
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(v, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                                        mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh)), masks[key])
        return masks[key]

    def pass_pos(self, a: int, n: int, F: int, seg: int, front: int = 0, slot: int = 0) -> PrefillPos:
        """n: the pass's real end row (front rows included)"""
        return PrefillPos(a, n, dsa_gran(seg), self.row_mask(F, n, front, slot), front)

    def join_masks(self, forms, seg: int) -> int:
        """SP1: the row masks of a group's equal forms beyond the first, allocated at the open (a group's rows are at
        most `seg`). Returns how many."""
        n = 0
        for F in forms:
            for slot in range(1, self.lanes):
                if F * (slot + 1) <= seg:
                    self.row_mask(F, 0, slot=slot)
                    n += 1
        return n

    def _prefill_fixed(self, tokens, st, seg, mtp, params, hook=None, passes=None):
        """prefill() on the fixed row forms: passes from plan_prefill; pad rows carry PAD_TOKEN (target)
        and PAD_TOKEN drafter inputs, never reach state and are never read; the first token and the drafter's last
        hidden come from the last real row (tt/fused/row_pick: run-time row, one program per form)."""
        from models.demos.blackhole.nc95.tt.fused import row_pick

        P = len(tokens)
        t0 = g_last = None
        old = st.pop("h_last", None)
        if old is not None and old is not st.get("h_last_buf"):
            ttnn.deallocate(old)
        if passes is None:
            passes = plan_continue(P, st["pos"], seg, self.cache_rows())
        assert passes and passes[0][0] + passes[0][1] == st["pos"], ("passes do not start at the state", passes, st["pos"])
        for a, f, n, F in passes:
            s0, b = a + f, a + f + n  # the pass's tokens s0..b-1 on rows f..f+n-1 (N34: f front rows of history)
            pos = self.pass_pos(a, f + n, F, seg, f)
            pad_f, pad_t = [PAD_TOKEN] * f, [PAD_TOKEN] * (F - f - n)
            h = self.forward_x(self.embed(pad_f + tokens[s0:b] + pad_t), st, pos, own_x=True)  # N33: x freed once fanned out
            st["pos"] = b
            self.masks.clear()
            if b == P:
                t0 = self._first_token(h, f + n - 1, st, params, P)
            if mtp:
                nxt = tokens[s0 + 1 : b + 1] if b < P else tokens[s0 + 1 : P] + [t0]
                g = self.mtp_x(self.embed(pad_f + nxt + pad_t), h, st, pos, own_e=True)
                self.masks.clear()
                if b == P:
                    g_last = row_pick.run(g, f + n - 1)
                ttnn.deallocate(g)
            ttnn.deallocate(h)
            if hook is not None and b < P:
                hook(st, b)
        return t0, g_last

    def _first_token(self, h, row: int, st, params, P: int) -> int:
        """the prompt's first token from row `row` of its last pass's hidden; that hidden stays as st["h_last"]"""
        from models.demos.blackhole.nc95.tt.fused import row_pick

        hl = row_pick.run(h, row)
        if params is None or params.greedy:
            t0 = int(self.pick_top1(R.card_tensors(self.head_top1(hl, self.vocab_ar))[0])[0])
        else:  # N23: the first token sampled under `params` (keyed by P; pad rows never reach a draw)
            t0 = self.sample_first(hl, params, P)
        if "h_last_buf" in st:  # N52 residency: an exact copy into the state's buffer, the pick freed
            ttnn.copy(hl, st["h_last_buf"])
            ttnn.deallocate(hl)
            hl = st["h_last_buf"]
        st["h_last"] = hl  # N34: the target hidden of row P-1 (a prompt-end point's drafter-row input)
        return t0

    # ------------------------------------------------------------------------------------------------ SP1 lockstep
    def can_join(self) -> bool:
        """prompts may run in lockstep on this model as opened: the switch, resident traces (the per-state buffers),
        streamed experts (else there is no upload to share) and the fused prefill of the whole model"""
        return bool(JOIN and self.lanes > 1 and RS.active(self) and getattr(self, "cache_path", None) is not None
                    and self.cache_path.streamer is not None and RESID_FUSED and RESID_PREFILL
                    and len(self.layers) == len(self.d.blocks))

    def group_fits(self, rows: int, seg: int) -> bool:
        """`rows` (the forms of a round, summed) need no more memory than one served pass, with the embedding table
        where it is"""
        return rows <= seg and not self._prefill_evicts(rows, seg, rows)

    def prefill_group(self, jobs, seg: int, mtp: bool):
        """SP1: prefill several prompts in lockstep: every prompt runs block n before any runs block n + 1, so a streamed
        layer is uploaded once for all of them. Each prompt keeps its own passes (plan_continue), row forms, programs
        and state: the bits are those of `prefill` one after another. jobs: dicts with `tokens`, `st`, `params` and
        `hook` (as prefill's). Round r runs pass r of every prompt that has one; the grid hook of a pass runs after its
        round's blocks. Returns, per job, (first token, its place in the order the first tokens were taken). The drafter
        output of each last row is in st["g_last_buf"]: a loose tensor would lie in memory that a decoder's start()
        may overwrite (it replays a trace), so the starts come after all prompts, from the buffers (take_g_last)."""
        plans = []
        for j in jobs:
            P, st = len(j["tokens"]), j["st"]
            assert 0 <= st["pos"] < P and "h_last_buf" in st and "g_last_buf" in st, (st["pos"], P)
            plans.append(chunk_passes(P, st["pos"], seg, self.cache_rows()))
        rows = PJ.round_rows([[p[3] for p in plan] for plan in plans])
        assert self.can_join() and self.group_fits(rows, seg), ("the group may not run in lockstep", rows, seg)
        self.release_traces()
        self.cache_path.note_prompt()
        for j in jobs:
            j["st"].pop("h_last", None)  # (always the state's h_last_buf here)
        out: list = [None] * len(jobs)
        taken = 0
        for r in range(max(len(plan) for plan in plans)):
            members = [(i, plan[r]) for i, plan in enumerate(plans) if r < len(plan)]
            for i, t0 in self._group_round(jobs, members, seg, mtp):
                out[i] = (t0, taken)
                taken += 1
        return out

    def _group_round(self, jobs, members, seg, mtp):
        """one pass of each member (job index, (a, front, n, F)) in lockstep; [(job index, first token)] of the
        prompts that ended"""
        from models.demos.blackhole.nc95.tt.fused import row_pick

        if self.paged_shared_blocks:
            for i, (a, _, _, F) in members:  # every member's blocks before any pass is under way
                self.kv_grow(jobs[i]["st"], a + F)
        run, used = [], {}
        for i, (a, f, n, F) in members:
            pos = self.pass_pos(a, f + n, F, seg, f, slot=used.get(F, 0))
            used[F] = used.get(F, 0) + 1
            run.append({"i": i, "a": a, "f": f, "n": n, "F": F, "pos": pos})
        order = sorted(self.layers)
        try:
            for k, u in enumerate(run):
                s0 = u["a"] + u["f"]
                pad = [PAD_TOKEN] * u["f"], [PAD_TOKEN] * (u["F"] - u["f"] - u["n"])
                x = self.embed(pad[0] + jobs[u["i"]]["tokens"][s0 : s0 + u["n"]] + pad[1])
                u["S"] = ttnn.multiply(x, self.ones3)
                if k == 0:
                    self.cache_path.prompt_begin([(v["F"], v["f"], v["n"]) for v in run])
                if PREFILL_FREE:
                    ttnn.deallocate(x)
                del x
            for u in run:
                _, outs = resid.run(u["S"], reads=self._reads_of(order[0]), shards=None)
                u["outs"] = self._ds_att(outs)
                del outs
            for q, bi in enumerate(order):
                nxt = order[q + 1] if q + 1 < len(order) else None
                for u in run:
                    u["S"], u["outs"] = self._fused_block(bi, u["S"], u["outs"], jobs[u["i"]]["st"], u["pos"], nxt, None,
                                                          PREFILL_FREE, None)
        finally:
            self.ops.ds_drop()
        self.masks.clear()
        ended = []
        for u in run:
            u.pop("S")
        for u in run:
            h = u.pop("outs")[0]
            j = jobs[u["i"]]
            tokens, st, P = j["tokens"], j["st"], len(j["tokens"])
            f, n, s0 = u["f"], u["n"], u["a"] + u["f"]
            b = s0 + n
            st["pos"] = b
            t0 = None
            if b == P:
                t0 = self._first_token(h, f + n - 1, st, j["params"], P)
                ended.append((u["i"], t0))
            if mtp:
                nxt = tokens[s0 + 1 : b + 1] if b < P else tokens[s0 + 1 : P] + [t0]
                e = self.embed([PAD_TOKEN] * f + nxt + [PAD_TOKEN] * (u["F"] - f - n))
                g = self.mtp_x(e, h, st, u["pos"], own_e=True)
                self.masks.clear()
                if b == P:
                    self.keep_g_last(st, row_pick.run(g, f + n - 1))
                ttnn.deallocate(g)
            ttnn.deallocate(h)
        for u in run:
            j, b = jobs[u["i"]], u["a"] + u["f"] + u["n"]
            if j["hook"] is not None and b < len(j["tokens"]):
                j["hook"](j["st"], b)
        return ended

    def keep_g_last(self, st, g_last) -> None:
        """SP1: a prompt's drafter output of its last row into its state's buffer; the loose tensor is freed"""
        ttnn.copy(g_last, st["g_last_buf"])
        ttnn.deallocate(g_last)

    def take_g_last(self, st):
        """SP1: that output as a tensor of its own, for the decoder's start(), which frees what it is given"""
        t = ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, 1, self.d.dim]), ttnn.bfloat16, ttnn.TILE_LAYOUT, self.mesh,
                                           DRAM)
        ttnn.copy(st["g_last_buf"], t)
        return t

    def mtp_row(self, st, j: int, token: int, hidden, seg: int | None = None):
        """N34: rewrite the drafter KV row j = (token j+1 = `token`, target hidden j = `hidden`, bf16 [1, 1, 1, D]
        device or host [D]) as one 32-row drafter pass at the tile row of j (front j % 32, one real row). Cache rows
        after j in that tile are zeroed (as past any pass's real rows): only for a state whose position is j+1.
        Returns the drafter output hidden of row j [1, 1, 1, D]."""
        from models.demos.blackhole.nc95.tt.fused import row_pick

        seg = seg or getattr(self, "serve_seg", None) or PREFILL_SEG or self.prefill_seg()
        a, f, F = j // 32 * 32, j % 32, 32
        hid = hidden if isinstance(hidden, torch.Tensor) else ttnn.to_torch(ttnn.get_device_tensors(hidden)[0])
        rows = torch.zeros(1, 1, F, self.d.dim)
        rows[0, 0, f] = hid.reshape(-1).float()
        hx = ttnn.from_torch(rows, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=self.mesh,
                             mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh), memory_config=DRAM)
        pos = self.pass_pos(a, f + 1, F, seg, f)
        g = self.mtp_x(self.embed([PAD_TOKEN] * f + [int(token)] + [PAD_TOKEN] * (F - f - 1)), hx, st, pos, own_e=True)
        self.masks.clear()
        ttnn.deallocate(hx)
        out = row_pick.run(g, f)
        ttnn.deallocate(g)
        return out

    def prefill_seg(self) -> int:
        """The default prefill segment rows: PREFILL_SEG (8192, or NC95_PREFILL_SEG=<rows>); with NC95_PREFILL_SEG=auto
        chosen once (first call) as the largest of
        PREFILL_SEG_CHOICES whose worst-case transient at max_ctx fits PREFILL_SEG_FRAC of the largest free DRAM block,
        else PREFILL_SEG_MIN. Call it (or prefill) after the state, decoders and lanes buffers are allocated."""
        if PREFILL_SEG:
            return check_seg(PREFILL_SEG)
        if getattr(self, "_prefill_seg", None) is None:  # NC95_PREFILL_SEG=auto
            v = R.dram_view(self.mesh)
            budget = PREFILL_SEG_FRAC * v["largest_free_gb"] * 1e3
            seg = next((s for s in PREFILL_SEG_CHOICES if prefill_need_mb(s, self.max_ctx) <= budget), PREFILL_SEG_MIN)
            self._prefill_seg = seg
            self.prefill_seg_info = {"seg": seg, "max_ctx": self.max_ctx, "lanes": self.lanes, "free_gb": v["free_gb"],
                                     "largest_free_gb": v["largest_free_gb"], "budget_mb": round(budget, 1),
                                     "need_mb": {s: round(prefill_need_mb(s, self.max_ctx), 1)
                                                 for s in (*PREFILL_SEG_CHOICES, PREFILL_SEG_MIN)}}
            print(f"nc95: prefill segment {seg} rows ({self.prefill_seg_info})", flush=True)
        return self._prefill_seg

    def release_traces(self, force: bool = False):
        """Release every captured decode trace (decoders recapture after their next eager step). N52 residency
        (NC95_TRACE_RESIDENT=1, after open_serving): the policy releases (prefill, bucket change, first runs, lane
        switches) are skipped; force = a release that must happen (the embedding table moved, a residency check
        mismatch, close)."""
        if RS.active(self) and not force:
            return
        for d in self.decoders:
            d.release()

    def forward_x(self, x, st, pos, trace=None, own_x=False):
        """Blocks + final read on embedded rows x fp32 [1, 1, T, D] at pos (int or DevPos); does not touch st["pos"].
        own_x: x is this call's own temporary (forward's embedding), freed once fanned out (N33, prefill rows)."""
        rows = int(tuple(x.shape)[-2])
        if self.paged_shared_blocks and isinstance(pos, int):
            self.kv_grow(st, int(pos) + rows)  # N54 S2: host-position passes (prefill, warm, eager rows)
        S = ttnn.multiply(x, self.ones3)  # [1, 3, T, D]
        if rows > 16 and self.cache_path is not None:
            front = getattr(pos, "front", 0)
            self.cache_path.prompt_begin([(rows, front, getattr(pos, "nreal", rows) - front)])  # N38 S5: the pass's first streamed uploads, ahead of its first cached layer
        free = PREFILL_FREE and rows > resid.MAX_ROWS and trace is None
        if free and own_x:
            ttnn.deallocate(x)
        if RESID_FUSED and (rows <= resid.MAX_ROWS or RESID_PREFILL) and len(self.layers) == len(self.d.blocks):
            return self._forward_fused_resid(S, st, pos, trace, free=free)
        for bi in sorted(self.layers):
            S = self.block(bi, S, st, pos, trace)
        return self.ops.read(S, self.readout, self.final_norm)

    def _reads_of(self, bi):
        """the fused-resid reads that start block bi (None: the final readout)"""
        if bi is None:
            return [(self.readout_h, self.final_norm_r)]
        L = self.layers[bi]
        rd = [(L["conn_a_h"]["read"], L["attn_norm_r"])]
        if L["ffn"] == "moe":
            rd.append((L["short_read_h"], L["short_norm_r"]))
        return rd

    def rows_norms(self):
        """every norm weight the fused-resid rows form (tt/fused/resid.run_rows, prefill passes) reads: the block reads,
        the ffn reads, the final readout and the drafter's"""
        out = [nw for _, nw in self._reads_of(None)]
        for bi in sorted(self.layers):
            L = self.layers[bi]
            out += [nw for _, nw in self._reads_of(bi)]
            if L["ffn"] != "none":
                out.append(L["ffn_norm_r"])
        if self.mtp is not None and MTP_NORM_FUSED:
            out += [self.mtp[k] for k in ("attn_norm_r", "short_norm_r", "ffn_norm_r", "norm_r")]
        return out

    def make_constants(self) -> dict:
        """N52: allocate the lazily made device constants up front: the rows form's bf16 norm copies (resid._nw_bf16,
        one per norm read; the serving warm runs the block cover only, so the first long prompt made the rest: 84 x
        196,608 B/card at 6951871c) and gdp_step's taps (GDPLayer.step_taps, 96 KB per layer and card). Called by
        serving.open_serving before the prefill warm, so the fit check counts them and nothing the first served
        prompt allocates outlives it (they used to land in the gaps the prefill peak left: largest free 0.699 ->
        0.397 GB/card). Idempotent. Returns the counts and the DRAM MB/card they took."""
        v0 = R.dram_view(self.mesh)
        n_nw = 0
        if RESID_FUSED and RESID_PREFILL:
            for nw in self.rows_norms():
                resid._nw_bf16(nw)
                n_nw += 1
        taps = [self.layers[bi]["mixer"].step_taps() for bi in sorted(self.layers) if self.layers[bi]["kind"] == "gdp" and self.layers[bi]["mixer"].fused]
        if getattr(self, "cache_path", None) is not None:  # the buffers of the prompt passes without uploads
            self.cache_path.short.make(prefill_forms(getattr(self, "serve_seg", None) or self.prefill_seg()))
        v1 = R.dram_view(self.mesh)
        return {"norm_reads": n_nw, "step_taps": len(taps), "mb_per_card": round((v1["allocated_gb"] - v0["allocated_gb"]) * 1e3, 3)}

    def _forward_fused_resid(self, S, st, pos, trace=None, free=False):
        """forward_x's blocks with each stream write fused with the reads after it (tt/fused/resid); the same math as
        block() + ops.read up to the RMS statistic's summation order. free (N33, prefill): S (the caller's fan-out
        included), the mixer / FFN inputs and the block outputs are deallocated at their last use."""
        order = sorted(self.layers)
        xcfg = self._ds_xcfg(S)
        try:
            _, outs = self._start(xcfg, order[0], S)
            for n, bi in enumerate(order):
                S, outs = self._fused_block(bi, S, outs, st, pos, order[n + 1] if n + 1 < len(order) else None, trace,
                                            free, xcfg)
            return outs[0]
        finally:
            self.ops.ds_drop()

    def _ds_xcfg(self, S):
        """N29: the activation shard config the fused-resid reads feeding DRAM-sharded linears also write (None: off,
        or > resid.MAX_ROWS rows)"""
        rows = int(tuple(S.shape)[-2])
        if dsmm.ENABLED and dsmm.PRODUCER_SHARD and rows <= resid.MAX_ROWS and self.d.dim % (32 * DS_ACT_CORES) == 0:
            return dsmm.act_config(self.d.dim, DS_ACT_CORES)
        return None

    def _ds_sh(self, xcfg, bi):
        """the shards for the reads that start block bi (the final readout feeds the interleaved head: none)"""
        if xcfg is None or bi is None:
            return None
        return [xcfg] * len(self._reads_of(bi))

    def _ds_att(self, outs):
        """resid reads (dram, shard) -> dram with the shard attached (ops.ds_take hands it to the DS linear)"""
        return [self.ops.ds_attach(o[0], o[1], self.d.dim, DS_ACT_CORES) if isinstance(o, tuple) else o for o in outs]

    def _cut_first(self, L, x):
        """whether a cached MoE layer's route, with the cut of the recording after it, runs before the mixer (x: its input)"""
        return L["ffn"] == "moe" and moe_mod.CACHED_PRE_MIXER and L["ffn_mod"].cached_call(int(tuple(x.shape)[-2]))

    def _start(self, xcfg, bi, S, **kw):
        """resid.run with the reads that start block bi. A GDP mixer that is the next to run has its first two linears in the same program: they read their weights while the residual computes."""
        L = None if xcfg is None or bi is None else self.layers[bi]
        joined = L["mixer"].joined() if L is not None and L["kind"] == "gdp" and not self._cut_first(L, S) else None
        if joined is not None:
            kw["joined"] = joined
        S, outs = resid.run(S, reads=self._reads_of(bi), shards=self._ds_sh(xcfg, bi), **kw)
        outs = self._ds_att(outs)
        if joined is not None:
            self.ops.outs_attach(outs[0], joined.outs)
        return S, outs

    def _fused_block(self, bi, S, outs, st, pos, nxt, trace=None, free=False, xcfg=None):
        """one block of _forward_fused_resid on its reads `outs`; returns (S, the reads of block `nxt`, None: the final
        readout). free: N33's last-use deallocations (S when a write moves it, xm, xf / xs, the block outputs)."""

        def drop(*ts):
            if free:
                for t in ts:
                    if isinstance(t, ttnn.Tensor):
                        ttnn.deallocate(t)

        def written(S, y, Sn, outs):
            if free and Sn.buffer_address() != S.buffer_address():
                ttnn.deallocate(S)
            drop(y)
            return Sn, outs

        pp = RESID_FOLD and trace is None  # block outputs as the gathered TP partials (summed inside the write)
        real = getattr(pos, "nreal", None)  # N32: a fixed row form's real rows (PrefillPos)
        L = self.layers[bi]
        xm = outs[0]
        xs = outs[1] if L["ffn"] == "moe" else None
        ls = lane_layer(st, bi)
        ffn = L["ffn_mod"] if L["ffn"] == "moe" else None
        # N38 A: a cached layer's route + record + expert cut before the mixer (decided once here; never a pre without
        # its post: an exception aborts it, a debug run (trace dict) keeps today's order)
        pre = None
        if self._cut_first(L, xs):
            assert not free, "N38 A: the cached path never meets prefill's frees"
            if trace is None:
                pre = ffn.pre(xs)
        try:
            if L["kind"] == "gdp":
                dev = not isinstance(pos, int)
                y = L["mixer"](xm, ls, verify=dev and _has_snap(ls) and _lane_rows(pos, xm) > 1, chunked=not dev,
                               parts=pp, real=real, front=getattr(pos, "front", 0))
            else:
                y = L["mixer"](xm, ls, pos, self.masks, parts=pp)
            drop(xm)
            if trace is not None:
                trace[(bi, "mixer")] = y
            cr = L["conn_a_h"]
            if L["ffn"] != "none":
                sh = self._ds_sh(xcfg, bi)
                Sn, outs = resid.run(S, y=y, ret=cr["ret"], wr=cr["write"], reads=[(L["conn_f_h"]["read"], L["ffn_norm_r"])], shards=sh and sh[:1])
                S, (xf,) = written(S, y, Sn, self._ds_att(outs))
                if pre is not None:
                    y, pre = ffn.post(xf, pre, parts=pp), None
                elif L["ffn"] == "dense":
                    y = L["ffn_mod"](xf, parts=pp)
                else:
                    y = L["ffn_mod"](xs, xf, parts=pp, real=real, front=getattr(pos, "front", 0))
                drop(xf, xs)
                if trace is not None:
                    trace[(bi, "ffn")] = y
                cr = L["conn_f_h"]
        finally:
            if pre is not None:  # the mixer or its write raised after pre(): nothing of this layer runs on
                ffn.abort_pre()
        return written(S, y, *self._start(xcfg, nxt, S, y=y, ret=cr["ret"], wr=cr["write"]))

    def block_cover(self):
        """N32 warm-up: one block per program signature of the fused forward (mixer, ffn, reads in, reads after):
        [(bi, next bi)] in model order; runs the same programs as every block (the factors are runtime values).
        For passes of more than resid.MAX_ROWS rows: in the others the write also depends on the next block (`_start`)."""
        order = sorted(self.layers)
        seen = {}
        for n, bi in enumerate(order):
            nxt = order[n + 1] if n + 1 < len(order) else None
            L = self.layers[bi]
            sig = (L["kind"], L["ffn"], len(self._reads_of(bi)), len(self._reads_of(nxt)), nxt is None)
            seen.setdefault(sig, (bi, nxt))
        return sorted(seen.values())

    def warm_forward(self, x, st, pos, own_x=False):
        """forward_x's programs on the block cover only (N32 serving warm-up; state rows / values are junk: reset
        after). Returns the readout of the last block (the final read's program, the shape of forward_x's). N33: the
        prefill frees as forward_x (own_x: x freed once fanned out; each block's inputs / outputs at their last use,
        the unused reads of the next block), so a seg-8192 warm peaks as a seg-8192 prefill does."""
        rows = int(tuple(x.shape)[-2])
        if self.paged_shared_blocks and isinstance(pos, int):
            self.kv_grow(st, int(pos) + rows)
        if not (RESID_FUSED and (rows <= resid.MAX_ROWS or RESID_PREFILL) and len(self.layers) == len(self.d.blocks)):
            return self.forward_x(x, st, pos, own_x=own_x)
        free = PREFILL_FREE and rows > resid.MAX_ROWS
        S = ttnn.multiply(x, self.ones3)
        if free and own_x:
            ttnn.deallocate(x)
        h = None
        xcfg = self._ds_xcfg(S)  # N29: the same shard-writing program variants as forward_x
        try:
            for bi, nxt in self.block_cover():
                _, outs = self._start(xcfg, bi, S)
                S, outs = self._fused_block(bi, S, outs, st, pos, nxt, free=free, xcfg=xcfg)  # (S may move: junk values)
                if nxt is None:
                    h = outs[0]
                elif free:
                    for t in outs:
                        if isinstance(t, ttnn.Tensor):
                            ttnn.deallocate(t)
        finally:
            self.ops.ds_drop()
        if free:
            ttnn.deallocate(S)
        return h

    def head_top1(self, h, vocab_ar):
        """Greedy head on the device: per card [max logit, global argmax] of its vocab half, all-gathered:
        fp32 [tp, 1, T, 2] (card c's pair in row c; host picks the larger max, the lower card on ties).
        vocab_ar: fp32 [1, 1, 1, V] global vocab index, sharded on the last dim like the head."""
        lg = self.ops.linear(h, self.W["head"], dtype=ttnn.float32)  # [1, 1, T, V/tp]
        if HEAD_ARGMAX_FUSED and int(tuple(lg.shape)[-2]) <= 16:
            from models.demos.blackhole.nc95.tt.fused import head_argmax

            pair = head_argmax.run(lg, vocab_ar)
        else:
            mx = ttnn.max(lg, dim=-1, keepdim=True)
            idx = ttnn.min(ttnn.where(ttnn.eq(lg, mx), vocab_ar, 1e9), dim=-1, keepdim=True)
            pair = ttnn.concat([mx, idx], dim=-1)
        ttnn.deallocate(lg)
        if self.tp == 1:
            return pair
        return self.ops.cc.all_gather(pair, dim=0, memory_config=DRAM)

    # ------------------------------------------------------------------------------------------------ sampling (N23)
    def open_masks(self, slots: int | None = None):
        """N53: allocate the grammar mask table (tt/grammar.MaskTable) once, before any trace capture. From then on every
        sampled speculative step holds the mask program (tt/grammar.step_mask); a model that never calls this has no
        table and its steps are the plain ones."""
        from models.demos.blackhole.nc95.tt import grammar

        if self.mask_table is None:
            assert not any(getattr(d, "traces", None) for d in self.decoders), "open_masks: traces without the program"
            self.mask_table = grammar.MaskTable(self.mesh, self.d.vocab, self.tp, slots or grammar.SLOTS)
        return self.mask_table

    draft_head = None  # a bf4 copy of the head for the draft passes of a step, once open_serving has placed it (tt/draft_head.py)

    def head_pair(self, h, masked=False, draft=False):
        """the LM head logits fp32 [1, 1, T, V/tp] (kept for the sampler) and the gathered greedy pairs [tp, 1, T, 2]
        (head_top1's, same programs). masked (N53): the logits under the mask table's current row index. draft: of a
        step's draft pass"""
        lg = self.ops.linear(h, draft and self.draft_head or self.W["head"], dtype=ttnn.float32)
        if masked:
            self.mask_table.apply(lg)
        if HEAD_ARGMAX_FUSED and int(tuple(lg.shape)[-2]) <= 16:
            from models.demos.blackhole.nc95.tt.fused import head_argmax

            pair = head_argmax.run(lg, self.vocab_ar)
        else:
            mx = ttnn.max(lg, dim=-1, keepdim=True)
            idx = ttnn.min(ttnn.where(ttnn.eq(lg, mx), self.vocab_ar, 1e9), dim=-1, keepdim=True)
            pair = ttnn.concat([mx, idx], dim=-1)
        return lg, self.gather0(pair)

    def gather0(self, t):
        return t if self.tp == 1 else self.ops.cc.all_gather(t, dim=0, memory_config=DRAM)

    def sample_rows(self, h, sp, drafts, pos, B, R, K, draft=False, probe=False, qc=None, qbase=0,
                    masked=False):
        """head + head_sample.rows: (lg, gathered pairs, gathered sample rows [tp, 1, T, 16])"""
        from models.demos.blackhole.nc95.tt.fused import head_sample

        lg, pair = self.head_pair(h, masked, draft)
        st = head_sample.rows(lg, pair, sp, drafts, self.vocab_ar, pos, B=B, R=R, K=K, draft=draft, probe=probe, qc=qc,
                              qbase=qbase)
        return lg, pair, self.gather0(st)

    def samp_host(self):
        """small device buffers for eager host-merged draws (the prefill's first token); allocated on first use, which
        is in prefill (no trace alive)"""
        if getattr(self, "_samp_host", None) is None:
            rep = ttnn.ReplicateTensorToMesh(self.mesh)

            def u32(n):
                return ttnn.from_torch(torch.zeros(1, 1, 1, n, dtype=torch.int32), dtype=ttnn.uint32,
                                       layout=ttnn.ROW_MAJOR_LAYOUT, device=self.mesh, mesh_mapper=rep, memory_config=DRAM)

            pos = ttnn.from_torch(torch.zeros(1, dtype=torch.int32), dtype=ttnn.int32, device=self.mesh, mesh_mapper=rep)
            self._samp_host = {"sp": u32(64), "dr": u32(32), "pos": pos, "params": None}
        return self._samp_host

    def sample_first(self, hl, params, P):
        """the prefill's first token under `params` (the token at position P; draw keyed by P, as a plain decode
        step at P - 1 would be)"""
        from models.demos.blackhole.nc95.tt import sampling as SM
        from models.demos.blackhole.nc95.tt.fused.samp_ctl import words_tensor

        rep = ttnn.ReplicateTensorToMesh(self.mesh)
        sh = self.samp_host()
        if not params.device_ok:
            lg = self.ops.linear(hl, self.W["head"], dtype=ttnn.float32)
            out = SM.host_sample(R.to_host(lg, self.mesh, dim=-1).reshape(-1), params, P)
            ttnn.deallocate(lg)
            return out
        if sh["params"] != params:
            ttnn.copy_host_to_device_tensor(ttnn.from_torch(words_tensor(params.words(), 64), dtype=ttnn.uint32,
                                                            layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=rep), sh["sp"])
            sh["params"] = params
        ttnn.copy_host_to_device_tensor(ttnn.from_torch(torch.tensor([P - 1], dtype=torch.int32), dtype=ttnn.int32,
                                                        mesh_mapper=rep), sh["pos"])
        lg, _, st = self.sample_rows(hl, sh["sp"], sh["dr"], [sh["pos"]], 1, 1, 1)
        ttnn.deallocate(lg)
        return SM.host_pick(ttnn.to_torch(ttnn.get_device_tensors(st)[0]).float(), 0, params.seed, P, SM.DOM_TGT)

    def vocab_arange(self):
        V = self.d.vocab
        return ttnn.from_torch(
            torch.arange(V, dtype=torch.float32).view(1, 1, 1, V), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
            device=self.mesh, mesh_mapper=ttnn.ShardTensorToMesh(self.mesh, dim=3) if self.tp > 1 else None,
            memory_config=DRAM,
        )

    def key_arange(self, smax):
        """fp32 [1, 1, 1, smax] key positions (shared by every Decoder of this model; allocate before tracing)."""
        if smax not in self._key_ar:
            self._key_ar[smax] = ttnn.from_torch(
                torch.arange(smax, dtype=torch.float32).view(1, 1, 1, smax), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                device=self.mesh, mesh_mapper=ttnn.ReplicateTensorToMesh(self.mesh), memory_config=DRAM)
        return self._key_ar[smax]

    @staticmethod
    def pick_top1(pair_host):
        """pair_host: torch [tp, 1, T, 2] -> token ids [T] (first maximum over the full vocabulary)."""
        p = pair_host.reshape(pair_host.shape[0], -1, 2)
        best = p[0].clone()
        for c in range(1, p.shape[0]):
            take = p[c, :, 0] > best[:, 0]
            best[take] = p[c][take]
        return best[:, 1].long()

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
        out = self.mtp_x(self.embed(next_tokens), hidden, st, pos, own_e=True)
        self.masks.clear()
        return out

    def mtp_x(self, e, hidden, st, pos, own_e=False):
        """mtp_step on embedded rows e fp32 [1, 1, T, D]; pos int or DevPos. Prefill rows (N33, PREFILL_FREE): every
        intermediate is deallocated at its last use (own_e: e is the caller's temporary, freed after its norm)."""
        ops, m = self.ops, self.mtp
        rows = int(tuple(e.shape)[-2])
        if self.paged_shared_blocks and isinstance(pos, int):
            self.kv_grow(st, int(pos) + rows)
        if MTP_NORM_FUSED and rows <= MTP_NORM_MAX_ROWS:
            return self._mtp_x_fused(e, hidden, st, pos)
        free = PREFILL_FREE and rows > MTP_NORM_MAX_ROWS

        def drop(*ts):
            if free:
                for t in ts:
                    ttnn.deallocate(t)

        en = ops.bf16(ops.rms(e, m["norm_e"]))
        if own_e:
            drop(e)
        hh = ops.bf16(ops.rms(hidden, m["norm_h"]))
        cat = ttnn.concat([en, hh], dim=-1)
        drop(en, hh)
        x = ops.linear(cat, self.W["mtp.linear"], dtype=ttnn.float32)
        drop(cat)
        a = ops.bf16(ops.rms(x, m["attn_norm"]))
        short = ops.bf16(ops.rms(x, m["short_norm"]))
        att = m["dsa"](a, lane_mtp(st), pos, self.masks)
        drop(a)
        resid = ttnn.add(att, x)
        drop(att, x)
        f = ops.bf16(ops.rms(resid, m["ffn_norm"]))
        y = m["moe"](short, f, real=getattr(pos, "nreal", None))
        drop(short, f)
        z = ttnn.add(y, resid)
        drop(y, resid)
        out = ops.bf16(ops.rms(z, m["norm"]))
        drop(z)
        return out

    def _mtp_x_fused(self, e, hidden, st, pos):
        """mtp_x with every RMS norm as the fused one-stream read (tt/fused/resid.norm: bf16(rms(bf16(x)) * w)); the
        attention and shortcut norms of x share one program. N11 item 3 (not bitwise: x is rounded to bf16 before
        its statistic, as the residual reads of the target)."""
        ops, m = self.ops, self.mtp
        e = resid.norm(ops.f32(e), m["norm_e_r"])
        hh = resid.norm(ops.f32(hidden), m["norm_h_r"])
        x = ops.linear(ttnn.concat([e, hh], dim=-1), self.W["mtp.linear"], dtype=ttnn.float32)
        _, (a, short) = resid.run(x, reads=[((1.0,), m["attn_norm_r"]), ((1.0,), m["short_norm_r"])])
        if MTP_AR_FOLD and ops.tp > 1:  # N49: res = AR(att) + x and y = AR(moe) folded into the norms that read them
            g = m["dsa"](a, lane_mtp(st), pos, self.masks, parts=True)
            res, (f,) = resid.run(g, add=x, keep=True, reads=[((1.0,), m["ffn_norm_r"])])
            y = m["moe"](short, f, parts=True)
            return resid.run(y, add=res, reads=[((1.0,), m["norm_r"])])[1][0]
        att = m["dsa"](a, lane_mtp(st), pos, self.masks)
        res = ttnn.add(att, x)
        f = resid.norm(res, m["ffn_norm_r"])
        y = m["moe"](short, f)
        return resid.norm(ttnn.add(y, res), m["norm_r"])
