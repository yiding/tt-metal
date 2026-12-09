# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Static pins for the per-model manifests and the model dims object (``manifests.py``, ``config.ModelDims``).

* The first model's derived module constants equal the literals they replaced, at TP1, TP2 and TP4
  (``tests/model_dims_pins_q38fn.json``, dumped from the code before the dims object).
* The first model's cache identities (checkpoint hashes, routed BF4 group / pair / TP4 keys, the model-I/O and
  live-build keys, the converter-source digests, the cache layout) are byte-identical to before
  (``tests/model_cache_identities_q38fn.json``), so none of its caches is reconverted or invalidated.
* The same routed BF4 group / pair keys computed with every converter source at its real digest (tt-metal's
  moe_compute layout packer and host block-float encoders included) equal today's on-disk keys.
* The second model's dims parse from its checked-in config, its caches are keyed, every fused kernel is refused for
  it, and the device sites that are not re-parameterized for it fail loudly.

Each TP width (and the second model) is a fresh process: the TP width and the model are fixed at import."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from models.demos.blackhole.qwen38_flash_next import manifests
from models.demos.blackhole.qwen38_flash_next.config import model_dims

TESTS = Path(__file__).resolve().parent
PINS = json.loads((TESTS / "model_dims_pins_q38fn.json").read_text())
IDENTITIES = json.loads((TESTS / "model_cache_identities_q38fn.json").read_text())
HELPER = "models.demos.blackhole.qwen38_flash_next.tests.helpers.model_dims_pins"
SECOND = manifests.QWEN4_35B_A3B.key


def _environment(tp: int, model: str | None = None) -> dict[str, str]:
    environ = {key: value for key, value in os.environ.items() if not key.startswith("QWEN38_FUSED")}
    environ.pop(manifests.MODEL_ENV, None)
    environ["QWEN38_TP"] = str(tp)
    if model is not None:
        environ[manifests.MODEL_ENV] = model
    environ["PYTHONPATH"] = os.pathsep.join(filter(None, (os.getcwd(), environ.get("PYTHONPATH"))))
    return environ


def _run(arguments: list[str], environ: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, *arguments], env=environ, capture_output=True, text=True, timeout=600)


def _helper(tmp_path: Path, tp: int, first: str) -> dict[str, str]:
    out = tmp_path / f"out-tp{tp}.json"
    result = _run(["-m", HELPER, first, str(out)], _environment(tp))
    assert result.returncode == 0, result.stderr[-4000:]
    return json.loads(out.read_text())


@pytest.mark.parametrize("tp", (1, 2, 4))
def test_first_model_derived_constants_equal_the_literals_static(tmp_path, tp):
    expected = PINS["tp"][str(tp)]
    names = tmp_path / "names.json"
    names.write_text(json.dumps(sorted(expected)))
    actual = _helper(tmp_path, tp, str(names))
    differing = {name: (expected[name], actual[name]) for name in expected if actual[name] != expected[name]}
    assert not differing, f"TP{tp}: derived constants differ from the first model's literals: {differing}"


@pytest.mark.parametrize("tp", (1, 2, 4))
def test_first_model_cache_identities_unchanged_static(tmp_path, tp):
    expected = IDENTITIES["tp"][str(tp)]
    actual = _helper(tmp_path, tp, "--identities")
    differing = {name: (expected.get(name), actual.get(name)) for name in expected.keys() | actual.keys()}
    differing = {name: pair for name, pair in differing.items() if pair[0] != pair[1]}
    assert not differing, (
        f"TP{tp}: the first model's cache identities changed (its caches would be reconverted or invalidated; "
        f"ttnn/bf4.py, bf4_pack.py and bf4_pair_pack.py are part of the routed BF4 identity): {differing}"
    )


# The first model's routed BF4 group and pair cache keys as they are on disk today (bf4-groups/<ring8 key> and
# bf4-pairs/<ring8 key> under /data/models/qwen38-cache/caches; ring 7 computed the same day), with every converter
# source they hash at its real digest: the model's packers, tt-metal's moe_compute layout packer
# (ttnn/ttnn/_experimental/moe_compute_utils.py) and tt-metal's host block-float encoders. The identity test above fixes
# the source digests to stand-ins, so it does not see a change to a tt-metal converter source; this one does. The
# digests of the tt-metal sources here also cover the TP4 BF4 identity (bf4.CONVERTER_SOURCES is bf4.py plus the same
# tt-metal files). Computed from the ttnn package the process imports (the tree whose caches it would read).
ROUTED_BF4_LIVE_KEYS = {
    "bf4.groups.ring7": "7f700cc67b46da7cbc76579d017c636f9613eca16a655bc16eb2c7be7097536d",
    "bf4.groups.ring8": "14b84e343f0769b67394e78cf19029fbef32f886fc63e4af7fecd8b8bb2c0d2d",
    "bf4.pairs.ring7": "c4657e62e9cdd566d8b90f0936b7bff19f142831440b973475c98591c7b4c706",
    "bf4.pairs.ring8": "16734777e25681e34d99f240ec684618b16cc93f71749215832aa6929c3f078a",
    "source:models/demos/blackhole/qwen38_flash_next/ttnn/bf4_pack.py": (
        "5d2578d289e7bcaa5523cfe11dc594438b2c8f0f34e373dbc122890c0ca3e4a5"
    ),
    "source:models/demos/blackhole/qwen38_flash_next/ttnn/bf4_pair_pack.py": (
        "9d12044899c9cb43c82fed8fe4ce738026a8fc55110924b8a38cdf1f469abdc1"
    ),
    "source:tt_metal/impl/data_format/bfloat4.cpp": "555512d30e4c3a05228f7954b0ef520b1de62adefc62851dd7cca4c19f554c84",
    "source:tt_metal/impl/data_format/bfp_simd.hpp": "a6dadf193cf8e8cd78cdea30c32cfa8decabf6a1445ac7eab3a19f69de929db9",
    "source:tt_metal/impl/data_format/bfp_tile_encode.hpp": (
        "750c8babae3a245f9da0ac590cf41377aa2f427c4f49fe6aeb8d86ab5483f5f3"
    ),
    "source:tt_metal/impl/data_format/blockfloat_common.cpp": (
        "65e00dd2823532b1fd4254f0801cce1ea5c48ed41a6a2ba43cb7bb2ad193a020"
    ),
    "source:tt_metal/impl/data_format/blockfloat_common.hpp": (
        "9d8d9d2f11427c4ccaf7b5c68e1e4e27e5f9a808d3f5c4b565f3b7c3de82a82b"
    ),
    "source:tt_metal/impl/tensor/host_tensor_factory.cpp": (
        "bcbac3cb398ef000a6f5f3aeecf2e359c5cbcc7098f65b2134ec3c173fd4cad0"
    ),
    "source:ttnn/ttnn/_experimental/moe_compute_utils.py": (
        "80630a25afdd553b9cdd635c43fa9782332b4b44c25b7105cde33d8a966198fc"
    ),
}

ROUTED_BF4_LIVE_PROCESS = textwrap.dedent("""
    import json
    from models.demos.blackhole.qwen38_flash_next.ttnn import bf4, bf4_pack, bf4_pair_pack

    keys = {}
    for ring in bf4_pack.BLACKHOLE_RING_SIZES:
        keys[f"bf4.groups.ring{ring}"] = bf4.BF4GroupCacheIdentity.for_ring(ring).key
        keys[f"bf4.pairs.ring{ring}"] = bf4.BF4PairCacheIdentity.for_ring(ring).key
    # the pair sources are the group sources plus bf4_pair_pack.py
    for path, digest in bf4_pair_pack.pair_converter_source_identity():
        keys[f"source:{path}"] = digest
    print("KEYS " + json.dumps(keys, sort_keys=True))
    """)


def test_first_model_routed_bf4_live_keys_unchanged_static():
    result = _run(["-c", ROUTED_BF4_LIVE_PROCESS], _environment(2))
    assert result.returncode == 0, result.stderr[-4000:]
    line = next(line for line in result.stdout.splitlines() if line.startswith("KEYS "))
    actual = json.loads(line[len("KEYS ") :])
    expected = ROUTED_BF4_LIVE_KEYS
    differing = {name: (expected.get(name), actual.get(name)) for name in expected.keys() | actual.keys()}
    differing = {name: pair for name, pair in differing.items() if pair[0] != pair[1]}
    assert not differing, (
        "the first model's routed BF4 group / pair cache keys or their converter sources changed (its 65 GB caches "
        f"would no longer be found and would be reconverted; tt-metal's converter sources are part of them): {differing}"
    )


# The dims-derived core grids (ttnn/grids.py and the fused sites re-parameterized with it): at the first model's dims
# each equals the literal it replaced (storage cores 5 on (x, 0), the LM head's 40 K cores, the MTP mixer's 10-row
# rectangles, the PLE lanes conv's 1 / 2 / 4 / 5 / 10 / 20-tile blocks tried first, qk_tail's 12-head header default,
# moe_grouped as the TP2 routed default, BF4 experts only), at every TP width.
_FIRST_GRIDS = {
    "ttnn.grids:MOE_STORAGE_CORES": "5",
    "ttnn.grids:FLAT_STORAGE_CORES": "5",
    "ttnn.grids:LM_HEAD_STORAGE_CORES": "40",
    "ttnn.fused.shared_expert:STORAGE_CORES": "5",
    "ttnn.fused.placement:STORAGE_CORES": "tuple(tuple(0, 0), tuple(1, 0), tuple(2, 0), tuple(3, 0), tuple(4, 0))",
    "ttnn.fused.mtp_mixer:RECT_ROWS": "10",
    "ttnn.fused.qsa_prefill:REFERENCE_LOCAL_HEADS": "12",
    "ttnn.moe:ROUTED_ROWS_DEFAULT": "{2: 'moe_grouped'}",
    "ttnn.moe:ROUTED_EXPERT_DTYPES": "tuple(DataType.BFLOAT4_B)",
    # gr_rows' partial row (rank + injection + zero tile) and its norm_down N subblock, derived from the rank
    "ttnn.fused.gr_rows:PARTIAL_WIDTH": "384",
    "ttnn.fused.gr_rows:PARTIAL_TILES": "12",
    "ttnn.fused.gr_rows:ND_SUB_W": "4",
    # gr_read's decode partial row and its normalize-down / low-rank / gate rectangles, derived from the rank and hidden
    "ttnn.fused.gr_read:PARTIAL_WIDTH": "384",
    "ttnn.fused.gr_read:DOWN_COLUMNS": "6",
    "ttnn.fused.gr_read:LOW_RANK_CORES": "4",
    "ttnn.fused.gr_read:GATE_COLUMNS": "5",
    # gr_recip_last's TP2 split front: a branch's down workers and the write-front cores, from the same widths
    "ttnn.fused.gr_recip_last:SPLIT_WIDTH": "6",
    # moe_grouped's core plan: 10-core grid columns, 320 gate/up + 160 down weight tiles per core per expert
    "ttnn.fused.moe_grouped:COLUMN_CORES": "10",
    "ttnn.fused.moe_grouped:W01_CORE_TILES": "320",
    "ttnn.fused.moe_grouped:W2_CORE_TILES": "160",
    # the chain-open layer counts (chat session target-graph check, resident cache loads, GDN state count)
    "tools.qwen38_chat_session:TARGET_LAYERS": "48",
    "tools.qwen38_chat_session:GDN_LAYERS": "36",
    "tools.resident_decode:EXPECTED_CACHE_LOADS": "48",
    "tools.resident_decode:PLE_EMBEDDING_WIDTH": "2560",
    "tools.resident_decode:PLE_EMBEDDING_UPLOAD_BYTES": "5120",
}
FIRST_MODEL_GRIDS = {
    tp: {
        **_FIRST_GRIDS,
        "ttnn.fused.ple:CONV_LANES_BLOCKS": blocks,
        # the write-front cores (TP2's; 5 x 8 = the literal they replaced)
        **({"ttnn.fused.gr_recip_last:WRITE_CORES": "tuple(6, 1, 5, 8)"} if tp == 2 else {}),
    }
    for tp, blocks in (
        (1, "tuple(1, 2, 4, 5, 10, 20, 8, 16)"),
        (2, "tuple(1, 2, 4, 5, 10, 20, 8)"),
        (4, "tuple(1, 2, 4, 5, 10, 20)"),
    )
}
# The second model's at TP2 (its served width): four storage cores, 32 LM-head K cores, 8-row mixer rectangles,
# power-of-two lanes-conv blocks, moe_grouped as the TP2 routed default (8-core columns), BF4 or BF8 experts.
SECOND_MODEL_GRIDS_TP2 = {
    "ttnn.grids:MOE_STORAGE_CORES": "4",
    "ttnn.grids:FLAT_STORAGE_CORES": "4",
    "ttnn.grids:LM_HEAD_STORAGE_CORES": "32",
    "ttnn.fused.shared_expert:STORAGE_CORES": "4",
    "ttnn.fused.placement:STORAGE_CORES": "tuple(tuple(0, 0), tuple(1, 0), tuple(2, 0), tuple(3, 0))",
    "ttnn.fused.mtp_mixer:RECT_ROWS": "8",
    "ttnn.fused.ple:CONV_LANES_BLOCKS": "tuple(1, 2, 4, 8, 16, 32)",
    "ttnn.qsa:QUERY_HEADS_PER_DEVICE": "8",
    "ttnn.moe:ROUTED_ROWS_DEFAULT": "{2: 'moe_grouped'}",
    "ttnn.moe:ROUTED_EXPERT_DTYPES": "tuple(DataType.BFLOAT4_B, DataType.BFLOAT8_B)",
    "ttnn.fused.gr_rows:PARTIAL_WIDTH": "320",
    "ttnn.fused.gr_rows:PARTIAL_TILES": "10",
    "ttnn.fused.gr_rows:ND_SUB_W": "2",
    "ttnn.fused.gr_read:PARTIAL_WIDTH": "320",
    "ttnn.fused.gr_read:DOWN_COLUMNS": "5",
    "ttnn.fused.gr_read:LOW_RANK_CORES": "5",
    "ttnn.fused.gr_read:GATE_COLUMNS": "4",
    "ttnn.fused.gr_recip_last:SPLIT_WIDTH": "5",
    "ttnn.fused.gr_recip_last:WRITE_CORES": "tuple(6, 1, 4, 8)",
    "ttnn.fused.moe_grouped:COLUMN_CORES": "8",
    "ttnn.fused.moe_grouped:W01_CORE_TILES": "256",
    "ttnn.fused.moe_grouped:W2_CORE_TILES": "128",
    "tools.qwen38_chat_session:TARGET_LAYERS": "40",
    "tools.qwen38_chat_session:GDN_LAYERS": "30",
    "tools.resident_decode:EXPECTED_CACHE_LOADS": "40",
    "tools.resident_decode:PLE_EMBEDDING_WIDTH": "2048",
    "tools.resident_decode:PLE_EMBEDDING_UPLOAD_BYTES": "4096",
}


def _dump(tmp_path: Path, tp: int, entries: dict[str, str], model: str | None = None) -> dict[str, str]:
    names = tmp_path / f"grid-names-{tp}.json"
    names.write_text(json.dumps(sorted(entries)))
    out = tmp_path / f"grid-out-{tp}.json"
    result = _run(["-m", HELPER, str(names), str(out)], _environment(tp, model))
    assert result.returncode == 0, result.stderr[-4000:]
    return json.loads(out.read_text())


@pytest.mark.parametrize("tp", (1, 2, 4))
def test_first_model_grids_equal_the_literals_static(tmp_path, tp):
    expected = FIRST_MODEL_GRIDS[tp]
    actual = _dump(tmp_path, tp, expected)
    differing = {name: (expected[name], actual[name]) for name in expected if actual[name] != expected[name]}
    assert not differing, f"TP{tp}: the first model's core grids differ from the literals they replaced: {differing}"


def test_second_model_grids_static(tmp_path):
    expected = SECOND_MODEL_GRIDS_TP2
    actual = _dump(tmp_path, 2, expected, SECOND)
    differing = {name: (expected[name], actual[name]) for name in expected if actual[name] != expected[name]}
    assert not differing, f"the second model's TP2 core grids: {differing}"


def test_first_model_cache_layout_unchanged_static():
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_build import cache_layout

    first = manifests.QWEN38_FLASH_NEXT
    root = Path("/data/models/qwen38-cache")
    assert cache_layout(root, "c32768-p150-x2-tp2", first) == {
        "component_cache_root": root / "caches/c32768-p150-x2-tp2/components",
        "routed_bf4_scratch_root": root / "caches/bf4-experts",
        "model_io_cache_root": root / "caches/c32768-p150-x2-tp2/model-io",
    }
    assert first.cache_key is None
    assert manifests.keyed_cache_root(root / "caches", first) == root / "caches"
    assert manifests.keyed_cache_label("c32768-p150-x2-tp2", first) == "c32768-p150-x2-tp2"
    second = manifests.MANIFESTS[SECOND]
    assert manifests.keyed_cache_root(root / "caches", second) == root / "caches" / SECOND
    assert manifests.keyed_cache_label("c32768-p150-x2-tp2", second) == f"{SECOND}-c32768-p150-x2-tp2"
    assert len({manifest.cache_key for manifest in manifests.MANIFESTS.values()}) == len(manifests.MANIFESTS)

    launcher = (TESTS.parent / "tools" / "run_qwen38_chat_server.sh").read_text()
    assert 'label="c$allocated_context-$hardware_profile"' in launcher
    assert 'model_caches="$cache_root/caches"\n' in launcher
    assert '"$QWEN38_MODEL" != qwen38-flash-next' in launcher


def test_first_model_manifest_pins_static():
    first = manifests.QWEN38_FLASH_NEXT
    assert manifests.DEFAULT_MODEL == first.key == "qwen38-flash-next"
    assert first.reference_dims and first.cache_key is None
    assert (first.architectures, first.model_type) == (("Qwen4ExpForConditionalGeneration",), "qwen4_exp")
    assert first.config_sha256 == "889658f2508e8c61d409b02e70e0d78d8d4452ec65aaafbe129805d213d2e74b"
    assert first.checkpoint == manifests.CheckpointManifest(
        revision="f5d08274bafd880402bd16f5e3e6c514136ec06c",
        index_sha256="99e815241ef03325536b0aaa4441deea45174c17fae31e10f0bb456410c590de",
        file_manifest_sha256="13c88f393ffbe4f5e9733d8e48a59f21c77e69a5f02b76bb073835d9a1ca0ea9",
        tensor_manifest_sha256="ebf4de2015233c20e21ff1e7e388e871208158ed350fea42964dbd52ca69359b",
        shards=131,
        tensors=1658,
        tensor_bytes=359_999_963_128,
        file_bytes=360_000_192_888,
        int64_elements=35,
        vision_tensor_count=333,
        vision_tensor_bytes=897_862_112,
        vision_shards=("model-00001-of-00131.safetensors",),
    )


@pytest.mark.parametrize("key", sorted(manifests.MANIFESTS))
def test_checked_in_configs_hash_to_their_manifests_static(key):
    manifest = manifests.MANIFESTS[key]
    raw = manifest.config_path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == manifest.config_sha256
    assert manifests.manifest_for_document(json.loads(raw)) is manifest
    checkpoint = os.environ.get("QWEN38_CHECKPOINT")
    if key == manifests.DEFAULT_MODEL and checkpoint and (Path(checkpoint) / "config.json").is_file():
        assert (Path(checkpoint) / "config.json").read_bytes() == raw


def test_unknown_model_and_config_are_refused_static():
    with pytest.raises(ValueError, match=manifests.MODEL_ENV):
        manifests.model_key_from_env({manifests.MODEL_ENV: "no-such-model"})
    assert manifests.model_key_from_env({}) == manifests.DEFAULT_MODEL
    with pytest.raises(ValueError, match="no manifest pins"):
        manifests.manifest_for_document({"architectures": ["Other"], "model_type": "other"})


def test_first_model_dims_static():
    dims = model_dims(manifests.DEFAULT_MODEL)
    assert (dims.hidden_size, dims.layers, dims.gdn_layers, dims.qsa_layers) == (2560, 48, 36, 12)
    assert (dims.num_experts, dims.top_k, dims.expert_groups, dims.hidden_tiles) == (512, 10, 4, 80)
    assert dims.qsa_layer_indices == tuple(range(3, 48, 4))
    manifests.require_reference_dims("test site", manifest=dims.manifest)
    manifests.require_tiles_divide("test site", dims.hidden_tiles, 5)


def test_second_model_dims_static():
    dims = model_dims(SECOND)
    assert dims.manifest is manifests.MANIFESTS[SECOND] and not dims.manifest.reference_dims
    assert (dims.hidden_size, dims.layers, dims.gdn_layers, dims.qsa_layers) == (2048, 40, 30, 10)
    assert (dims.num_experts, dims.top_k, dims.expert_groups, dims.hidden_tiles) == (256, 8, 2, 64)
    assert dims.qsa_layer_indices == tuple(range(3, 40, 4))
    assert dims.vision.out_hidden_size == 2048
    with pytest.raises(manifests.UnsupportedModelDims, match="test site"):
        manifests.require_reference_dims("test site", manifest=dims.manifest)
    with pytest.raises(manifests.UnsupportedModelDims, match="64 tiles do not split over 5"):
        manifests.require_tiles_divide("test site", dims.hidden_tiles, 5)


SECOND_MODEL_PROCESS = textwrap.dedent("""
    import pytest
    from models.demos.blackhole.qwen38_flash_next import config, manifests
    from models.demos.blackhole.qwen38_flash_next import ttnn as model_ttnn  # registers every fused kernel
    from models.demos.blackhole.qwen38_flash_next.ttnn import builder
    from models.demos.blackhole.qwen38_flash_next.ttnn.fused import registry
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_build import cache_layout

    assert manifests.ACTIVE_MANIFEST.key == SECOND and config.DIMS.key == SECOND
    assert config.DIMS.hidden_size == 2048 and len(config.LAYER_PATTERN) == 40
    names = sorted(registry.kernels())
    assert names, "no fused kernel registered"
    # Only the kernels proven at these shapes serve, at TP2 only; every other kernel is refused at every width.
    proven = {"qsa_prefill_gate", "qsa_prefill_qk_tail", "qsa_prefill_row_group", "mtp_mixer", "mtp_mixer_fast", "ple"}
    proven |= {  # Q3b (prefill)
        "moe_slab_reduce", "gr_slab", "gdn_slab_rows", "gdn_body", "qsa_slab", "qsa_slab_score", "qsa_score_block",
        "gr_rows", "line_gather", "ple_slab",
    }
    proven |= {  # Q4a (decode)
        "router_tail", "shared_expert", "moe_post", "moe_dense", "qsa_index_tail", "qsa_main_tail",
        "qsa_post_attention", "qsa_widen_partial", "qsa_selection_row", "qsa_score_merge", "qsa_rows",
        "qsa_rows_post_attention", "qsa_rows_index_tail", "greedy_tail", "candidate_row", "position_derive",
        "gr_read", "gr_write", "sampler_tail", "sampler_greedy_from_row", "mtp_sampler_merge",
        "mtp_lm_head_chunks", "mtp_tail_row_a", "mtp_final_post_2d", "mtp_tail_reuse_inputs", "mtp_draft_derive",
        "mtp_verify_derive", "mtp_accept", "mtp_mixer_ds",
    }
    proven |= {"gdn_step", "gdn_rows_scan", "gdn_rows_wrap", "gr_recip_last"}  # Q4a, off the chain (against the oracle)
    assert {name: set(tps) for name, tps in registry.TP_ADMITTED.items()} == {name: {2} for name in proven}
    refused = [name for name in names if name not in proven]
    for tp in (1, 2, 4):
        assert registry.enabled_names({}, tp=tp) <= (frozenset(proven) if tp == 2 else frozenset()), tp
        with pytest.raises(ValueError, match="not admitted"):
            registry.enabled_names({registry.ENV: refused[0]}, tp=tp)
    assert cache_layout("/r", "c1-p")["routed_bf4_scratch_root"].as_posix() == f"/r/caches/{SECOND}/bf4-experts"
    with pytest.raises(manifests.UnsupportedModelDims, match="Qwen38TTNNBuilder"):
        builder.Qwen38TTNNBuilder(
            checkpoint=None, placement=None, mesh_device=None, mesh_contract=None, provenance=None,
            cache_roots=None, collective_topology=None,
        )
    with pytest.raises(manifests.UnsupportedModelDims, match="bf4_group_cache"):
        from models.demos.blackhole.qwen38_flash_next.tools import bf4_group_cache
        bf4_group_cache.main(["info"])
    print("ok")
    """)


def test_second_model_is_keyed_refused_and_fails_closed_static():
    result = _run(["-c", f"SECOND = {SECOND!r}\n" + SECOND_MODEL_PROCESS], _environment(2, SECOND))
    assert result.returncode == 0 and result.stdout.strip().endswith("ok"), result.stderr[-4000:]
