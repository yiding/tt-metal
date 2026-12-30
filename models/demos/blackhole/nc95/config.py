# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 (NemoChonk-Nano-95B-A7B-Preview) dims, block plan, TP placement and per-card memory budget.

Host-only (no ttnn import). Everything is derived from the checkpoint's params.json and safetensors header; nothing
here is shared with qwen38_flash_next's manifests (nc95 is its own family). See note `2026-12-18 - nc95 n2 config`.

Block plan: the 72-sublayer pattern (`M` GDP, `*` DSA, `E` MoE, `-` dense FFN) becomes 44 blocks = one mixer plus an
optional FFN; the checkpoint stores an `E` under its mixer's sublayer index (reference/checkpoint.parse_blocks).
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field

CHECKPOINT_DIR = "/data/models/NemoChonk-Nano-95B-A7B-Preview"
HUB_REVISION = "734979ee6f2e51b194a223139ce58b00f7a6dde2"
CACHE_ROOT = "/data/models/nc95-cache/caches"
# Bump when a weight conversion or on-device layout changes: part of every weight-cache key.
CONVERSION_VERSION = "n2-1"

# bytes per element on device (Blackhole block floats: 16-element blocks share one exponent byte)
BYTES = {"bf4": 0.5 + 1 / 16, "bf8": 1 + 1 / 16, "bf16": 2.0, "fp32": 4.0}
# The routed experts' format on the cards, in the streamed prompts and for the CPU's misses. The drafter's experts are always bf4
EXPERT_FORMAT_ENV = "NC95_EXPERT_FORMAT"  # bf4 (default) | bf8
EXPERT_BITS = {"bf4": 4, "bf8": 8}
DRAFTER_EXPERTS = "bf4"


def expert_format(environ=None) -> str:
    """The trunk's experts' format that NC95_EXPERT_FORMAT asks for"""
    value = (os.environ if environ is None else environ).get(EXPERT_FORMAT_ENV)
    value = "bf4" if value is None or not value.strip() else value.strip()
    if value not in EXPERT_BITS:
        raise ValueError(f"{EXPERT_FORMAT_ENV} must be bf4 or bf8, got {value!r}")
    return value


def tile_bytes(bits: int) -> int:
    """Bytes of a tile of block floats: 576 with 4 bits, 1088 with 8"""
    if bits not in EXPERT_BITS.values():
        raise ValueError(f"block floats of {bits!r} bits: 4 or 8")
    return 64 + 1024 * bits // 8


# usable DRAM per p150 card (32 GiB GDDR6 less firmware/dispatch reservations, as budgeted for q38fn)
CARD_DRAM_BYTES = 34.2e9


@dataclass(frozen=True)
class NC95Dims:
    dim: int = 3072
    vocab: int = 262144
    n_sublayers: int = 72
    pattern: str = ""
    norm_eps: float = 1e-5
    # GDP
    gdp_heads: int = 24
    gdp_dk: int = 128
    gdp_dv: int = 64
    householders: int = 3
    conv_k: int = 4
    # DSA (sparse MQA)
    att_heads: int = 16
    att_head_dim: int = 256
    kv_heads: int = 1
    idx_heads: int = 4
    idx_head_dim: int = 128
    idx_topk: int = 2048
    idx_eps: float = 1e-6
    # MoE
    n_experts: int = 512
    topk_experts: int = 10
    expert_hidden: int = 4096
    latent: int = 768
    routed_scale: float = 3.16
    shared_hidden: int = 4096
    dense_hidden: int = 12288
    relu2_clamp: float = 16.0
    residual_streams: int = 3
    max_forget: float = 0.1
    mtp_depth: int = 3
    blocks: tuple = field(default_factory=tuple)

    @property
    def gdp_conv_channels(self) -> int:  # q | k (x3 householders) | v (x3)
        return self.gdp_heads * (self.gdp_dk + self.householders * self.gdp_dk + self.householders * self.gdp_dv)

    @property
    def n_gdp(self) -> int:
        return sum(b["mixer"] == "gdp" for b in self.blocks)

    @property
    def n_dsa(self) -> int:
        return sum(b["mixer"] == "dsa" for b in self.blocks)

    @property
    def n_moe(self) -> int:
        return sum(b["ffn"] == "moe" for b in self.blocks)

    @property
    def n_dense(self) -> int:
        return sum(b["ffn"] == "dense" for b in self.blocks)


def parse_blocks(pattern: str) -> tuple:
    """Sublayer pattern -> blocks {mixer: gdp|dsa, mixer_idx, ffn: none|moe|dense, ffn_idx} (= checkpoint layer
    indices; an `E` lives under its mixer's index, a `-` under its own)."""
    out = []
    for i, ch in enumerate(pattern):
        if ch in "M*":
            out.append({"mixer": "gdp" if ch == "M" else "dsa", "mixer_idx": i, "ffn": "none", "ffn_idx": None})
        elif ch == "E":
            assert out and out[-1]["ffn"] == "none", f"E at {i} without a free mixer"
            out[-1]["ffn"], out[-1]["ffn_idx"] = "moe", out[-1]["mixer_idx"]
        elif ch == "-":
            assert out and out[-1]["ffn"] == "none", f"- at {i} without a free mixer"
            out[-1]["ffn"], out[-1]["ffn_idx"] = "dense", i
        else:
            raise ValueError(f"unknown sublayer {ch!r} at {i}")
    return tuple(out)


def load_dims(path: str = CHECKPOINT_DIR) -> NC95Dims:
    with open(os.path.join(path, "params.json")) as f:
        p = json.load(f)
    g, a, m = p["gdp"], p["dsa"], p["moe"]
    d = NC95Dims(
        dim=p["dim"],
        vocab=p["vocab_size"],
        n_sublayers=p["n_layers"],
        pattern=p["hybrid_layer_pattern"],
        norm_eps=p["norm_eps"],
        gdp_heads=g["n_qk_heads"],
        gdp_dk=g["qk_head_dim"],
        gdp_dv=g["v_head_dim"],
        householders=g["num_householder"],
        conv_k=g["conv_kernel_size"],
        att_heads=p["n_heads"],
        att_head_dim=p["head_dim"],
        kv_heads=p["n_kv_heads"],
        idx_heads=a["n_heads"],
        idx_head_dim=a["head_dim"],
        idx_topk=a["topk"],
        idx_eps=a["norm_eps"],
        n_experts=m["num_experts"],
        topk_experts=m["num_experts_per_tok"],
        expert_hidden=m["expert_hidden_dim"],
        latent=m["expert_latent_dim"],
        routed_scale=m["routed_scale"],
        dense_hidden=p["hidden_dim"],
        relu2_clamp=p["squared_relu_tanh_clamp_scale"],
        mtp_depth=p["mtp"]["depth"],
        blocks=parse_blocks(p["hybrid_layer_pattern"]),
    )
    # fail closed on anything the device code hard-codes
    assert len(d.pattern) == d.n_sublayers and g["n_v_heads"] == d.gdp_heads and g["decay"]["lower_bound"] is None
    assert d.kv_heads == 1 and p["nope"] == "nope" and a["rope_head_dim"] == 0
    assert g["output_gate"] == "mamba2" and m["renorm_strategy"] == "NORMALIZED_SIGMOID" and m["router_bias_space"] == "score"
    assert m["num_shared_experts"] == 1 and m["expert_latent_rms_norm"] and m["shortcut_moe_pos1"]
    sharing = a["sharing"].split(",")
    assert all(sharing[b["mixer_idx"]] == "full" for b in d.blocks if b["mixer"] == "dsa")
    return d


# ------------------------------------------------------------------------------------------------- TP placement
@dataclass(frozen=True)
class TPPlacement:
    """How each weight family is laid out over the 1 x tp mesh (tp 1 or 2)."""

    tp: int = 2

    def experts_per_card(self, d: NC95Dims) -> int:  # expert parallel; routed outputs combined at the latent
        return d.n_experts // self.tp

    def gdp_heads_per_card(self, d: NC95Dims) -> int:  # head parallel, wo row parallel + all-reduce
        return d.gdp_heads // self.tp

    def att_heads_per_card(self, d: NC95Dims) -> int:  # q heads split; K/V/indexer replicated (one KV head)
        return d.att_heads // self.tp


def weight_placement(name: str, experts: str = "bf4") -> tuple[str, str]:
    """(device dtype, placement) for a checkpoint tensor; placement in {col, row, rep, ep, host, none}.

    col = output dim split over cards, row = input dim split (partial sums all-reduced), rep = replicated,
    ep = expert parallel (whole experts per card), host = kept on the host, none = not loaded (vision).
    experts: the trunk's routed experts' format (:func:`expert_format`)."""
    if name.startswith(("vision_", "patch_merger", "pre_mm_projector")):
        return "none", "none"
    if name == "tok_embeddings.weight":
        return "bf16", "host"
    if name == "output.weight":
        return "bf8", "col"  # vocab split
    if ".experts." in name:
        if not name.endswith(".weight"):
            return "none", "none"  # MXFP4 scales fold into the block floats
        return DRAFTER_EXPERTS if name.startswith("mtp_layers.") else experts, "ep"
    if name.endswith(".qscale_weight"):
        return "none", "none"  # runtime MXFP8 scales of the reference serving path: unused on device
    leaf = name.split(".")
    if ".attention.indexer." in name:
        return ("bf8" if leaf[-2] in ("wq_b", "wk") else "bf16"), "rep"
    if ".attention." in name:
        if leaf[-2] in ("wq", "wk", "wv", "wo_gate"):
            # GDP q/k/v/z and DSA q: head (output) split; DSA k/v (one KV head): replicated
            dsa_kv = leaf[-2] in ("wk", "wv") and _is_dsa_name(name)
            return "bf8", "rep" if dsa_kv else "col"
        if leaf[-2] == "wo":
            return "bf8", "row"
        if leaf[-2] in ("w_decay", "w_beta"):
            return "bf16", "col"  # tiny (24 / 72 rows): bf16, head split
        if leaf[-1] == "weight" and leaf[-2].endswith("conv1d"):
            return "bf16", "col"
        if leaf[-2] == "decay":
            return "fp32", "col"
        if leaf[-2] == "o_norm":
            return "bf16", "rep"
    if leaf[-2] in ("w1",) and ("shared_experts" in name or ".ffn." in name):
        return "bf8", "col"
    if leaf[-2] in ("w2",) and ("shared_experts" in name or ".ffn." in name):
        return "bf8", "row"
    if leaf[-2] in ("routed_expert_down_proj", "routed_expert_up_proj"):
        return "bf8", "rep"
    if leaf[-2] == "gate":
        return "bf16", "rep"  # router GEMM runs with fp32 activations and fp32 accumulation
    if name == "mtp_linear.weight":
        return "bf8", "rep"
    return "fp32" if name.endswith(("read_logit", "retention_logit", "write_logit", "router_biases")) else "bf16", "rep"


_DSA_LAYERS: set[int] = set()


def _is_dsa_name(name: str) -> bool:
    if name.startswith("mtp_layers."):
        return True
    if not name.startswith("layers."):
        return False
    return int(name.split(".")[1]) in _DSA_LAYERS


def _init_dsa_layers(d: NC95Dims) -> None:
    _DSA_LAYERS.clear()
    _DSA_LAYERS.update(b["mixer_idx"] for b in d.blocks if b["mixer"] == "dsa")


# ------------------------------------------------------------------------------------------------- memory budget
def per_card_weight_bytes(header: dict, d: NC95Dims, tp: int = 2, experts: str = "bf4") -> dict[str, float]:
    """Per-card device bytes by family, from tensor shapes in the safetensors header ({name: shape})."""
    _init_dsa_layers(d)
    fam: dict[str, float] = {}
    for name, shape in header.items():
        dtype, place = weight_placement(name, experts)
        if place in ("none", "host"):
            continue
        n = 1
        for s in shape:
            n *= s
        if ".experts." in name:
            n *= 2  # packed MXFP4: 2 values per byte
        share = 1.0 if place == "rep" else 1.0 / tp
        key = (
            "mtp experts"
            if name.startswith("mtp_layers") and ".experts." in name
            else "routed experts"
            if ".experts." in name
            else "mtp dense"
            if name.startswith("mtp")
            else "lm head"
            if name == "output.weight"
            else "gdp"
            if ".attention." in name and not _is_dsa_name(name)
            else "dsa"
            if ".attention." in name
            else "moe dense (router, latent, shared)"
            if any(k in name for k in ("gate.", "routed_expert", "shared_experts", "router_biases", "shortcut"))
            else "dense ffn"
            if ".ffn.ffn." in name
            else "norms / residual scalars"
        )
        fam[key] = fam.get(key, 0.0) + n * BYTES[dtype] * share
        if key == "lm head":
            fam["lm head of the draft passes"] = n * BYTES["bf4"] * share  # a bf4 copy (tt/draft_head.py)
    return fam


def kv_bytes_per_token(d: NC95Dims, kv_dtype: str = "bf16", mtp: bool = True) -> float:
    """Per card (K, V, indexer K replicated: one KV head): (256 + 256 + 128) x DSA layers (+ the MTP layer)."""
    layers = d.n_dsa + (1 if mtp else 0)
    return layers * (2 * d.att_head_dim + d.idx_head_dim) * BYTES[kv_dtype]


def gdp_state_bytes(d: NC95Dims, tp: int = 2) -> float:
    """Per card per sequence: fp32 recurrent state + bf16 conv state (last 3 inputs)."""
    heads = d.gdp_heads // tp
    state = heads * d.gdp_dv * d.gdp_dk * 4
    conv = (d.conv_k - 1) * d.gdp_conv_channels // tp * 2
    return d.n_gdp * (state + conv)


def read_header(path: str = CHECKPOINT_DIR) -> dict:
    import struct

    out = {}
    for shard in sorted(p for p in os.listdir(path) if p.startswith("consolidated-")):
        with open(os.path.join(path, shard), "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            h = json.loads(f.read(n))
        h.pop("__metadata__", None)
        out.update({k: v["shape"] for k, v in h.items()})
    return out


def budget_table(contexts=(32768, 131072, 262144), seqs=(1, 2), tp: int = 2, workspace_gb: float = 1.5, experts: str = "bf4"):
    """Per-card budget rows: weights (fixed) + KV + GDP state + activation workspace, vs CARD_DRAM_BYTES."""
    d = load_dims()
    fam = per_card_weight_bytes(read_header(), d, tp, experts)
    weights = sum(fam.values())
    rows = []
    for ctx in contexts:
        for s in seqs:
            kv = kv_bytes_per_token(d) * ctx * s
            st = gdp_state_bytes(d, tp) * s
            tot = weights + kv + st + workspace_gb * 1e9
            rows.append({"ctx": ctx, "seqs": s, "weights_gb": weights / 1e9, "kv_gb": kv / 1e9, "gdp_state_gb": st / 1e9,
                         "total_gb": tot / 1e9, "free_gb": (CARD_DRAM_BYTES - tot) / 1e9})
    return {"families_gb": {k: v / 1e9 for k, v in sorted(fam.items())}, "rows": rows}


# ------------------------------------------------------------------------------------------------- cache keys
def weight_cache_key(tp: int, extra: str = "") -> str:
    """Keyed cache directory name: checkpoint revision + conversion version + TP (+ extra)."""
    h = hashlib.sha256(f"{HUB_REVISION}|{CONVERSION_VERSION}|tp{tp}|{extra}".encode()).hexdigest()[:12]
    return f"{CONVERSION_VERSION}-tp{tp}-{h}"


def cache_dir(tp: int, extra: str = "") -> str:
    return os.path.join(CACHE_ROOT, weight_cache_key(tp, extra))


def expert_cache_dir(tp: int, experts: str) -> str:
    """The cache directory with the trunk's experts in this format. bf4: they are with all other weights. bf8: a directory of its own,
    with nothing else, so neither can be read as the other"""
    return cache_dir(tp, extra="" if experts == "bf4" else f"experts-{experts}")


def is_trunk_expert(name: str) -> bool:
    """Of a tensor in the weight cache, such as L18.moe.w1 (the drafter's are mtp.moe.w1 and .w2)"""
    return name.startswith("L") and name.endswith((".moe.w1", ".moe.w2"))


if __name__ == "__main__":
    print(json.dumps(budget_table(), indent=1))
