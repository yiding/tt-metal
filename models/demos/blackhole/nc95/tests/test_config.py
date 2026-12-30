# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""No-device checks of the nc95 config: dims, block plan, TP placement, budget and cache keys."""

import os

import pytest

from models.demos.blackhole.nc95 import config as C

HAVE_CKPT = os.path.exists(os.path.join(C.CHECKPOINT_DIR, "params.json"))
need_ckpt = pytest.mark.skipif(not HAVE_CKPT, reason="nc95 checkpoint not present")


def test_parse_blocks_small():
    b = C.parse_blocks("M-M*EME")
    assert [x["mixer"] for x in b] == ["gdp", "gdp", "dsa", "gdp"]
    assert [x["ffn"] for x in b] == ["dense", "none", "moe", "moe"]
    assert b[0]["ffn_idx"] == 1 and b[2]["ffn_idx"] == 3 and b[3]["ffn_idx"] == 5
    with pytest.raises(AssertionError):
        C.parse_blocks("M--")
    with pytest.raises(ValueError):
        C.parse_blocks("MX")


@need_ckpt
def test_dims_and_plan():
    d = C.load_dims()
    assert (d.dim, d.vocab, d.n_sublayers) == (3072, 262144, 72)
    assert len(d.blocks) == 40 and (d.n_gdp, d.n_dsa, d.n_moe, d.n_dense) == (32, 8, 28, 4)
    assert [b["mixer_idx"] for b in d.blocks if b["mixer"] == "dsa"] == [5, 12, 21, 30, 39, 48, 57, 64]
    assert [b["ffn_idx"] for b in d.blocks if b["ffn"] == "dense"] == [1, 3, 69, 71]
    assert d.n_moe == 28 and d.n_dense == 4
    assert d.gdp_conv_channels == 3072 + 9216 + 4608
    p = C.TPPlacement(2)
    assert (p.experts_per_card(d), p.gdp_heads_per_card(d), p.att_heads_per_card(d)) == (256, 12, 8)


@need_ckpt
def test_placement_covers_every_tensor():
    d = C.load_dims()
    C._init_dsa_layers(d)
    hdr = C.read_header()
    seen = {}
    for name in hdr:
        dt, pl = C.weight_placement(name)
        assert pl in ("col", "row", "rep", "ep", "host", "none"), name
        assert dt in ("bf4", "bf8", "bf16", "fp32", "none"), name
        seen.setdefault((dt, pl), []).append(name)
        if ".experts." in name and name.endswith(".weight"):
            assert (dt, pl) == ("bf4", "ep")
    # GDP never below bf8 (gdn-no-lower-precision)
    for name in hdr:
        if name.startswith("layers.") and ".attention." in name and not C._is_dsa_name(name):
            assert C.weight_placement(name)[0] in ("bf8", "bf16", "fp32", "none"), name
    dsa = d.blocks[[b["mixer"] for b in d.blocks].index("dsa")]["mixer_idx"]
    assert C.weight_placement(f"layers.{dsa}.attention.wk.weight") == ("bf8", "rep")
    assert C.weight_placement(f"layers.{dsa}.attention.wv.weight") == ("bf8", "rep")
    assert C.weight_placement(f"layers.{dsa}.attention.wq.weight") == ("bf8", "col")
    assert C.weight_placement("layers.0.attention.wk.weight") == ("bf8", "col")
    assert C.weight_placement("output.weight") == ("bf8", "col")
    assert C.weight_placement("tok_embeddings.weight") == ("bf16", "host")


@need_ckpt
def test_budget_fits_262k_one_seq():
    t = C.budget_table(contexts=(262144,), seqs=(1, 2))
    fam = t["families_gb"]
    assert 25.0 < fam["routed experts"] < 25.7
    assert 0.2264 < fam["lm head of the draft passes"] < 0.2266 and fam["lm head"] > 1.8 * fam["lm head of the draft passes"]
    r1, r2 = t["rows"]
    assert r1["free_gb"] > 0.5  # 262k x 1 fits
    assert r2["free_gb"] < 0  # 262k x 2 does not at bf16 KV


def test_cache_key_stable():
    k = C.weight_cache_key(2)
    assert k.startswith(f"{C.CONVERSION_VERSION}-tp2-") and len(k.split("-")[-1]) == 12
    assert k == C.weight_cache_key(2) and k != C.weight_cache_key(1)
    assert C.cache_dir(2).startswith(C.CACHE_ROOT)
