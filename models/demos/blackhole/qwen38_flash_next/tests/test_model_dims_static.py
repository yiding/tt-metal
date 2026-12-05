# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Static pins for the per-model manifests and the model dims object (``manifests.py``, ``config.ModelDims``).

* The first model's derived module constants equal the literals they replaced, at TP1, TP2 and TP4
  (``tests/model_dims_pins_q38fn.json``, dumped from the code before the dims object).
* The first model's cache identities (checkpoint hashes, routed BF4 group / pair / TP4 keys, the model-I/O and
  live-build keys, the converter-source digests, the cache layout) are byte-identical to before
  (``tests/model_cache_identities_q38fn.json``), so none of its caches is reconverted or invalidated.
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
}
FIRST_MODEL_GRIDS = {
    tp: {**_FIRST_GRIDS, "ttnn.fused.ple:CONV_LANES_BLOCKS": blocks}
    for tp, blocks in (
        (1, "tuple(1, 2, 4, 5, 10, 20, 8, 16)"),
        (2, "tuple(1, 2, 4, 5, 10, 20, 8)"),
        (4, "tuple(1, 2, 4, 5, 10, 20)"),
    )
}
# The second model's at TP2 (its served width): four storage cores, 32 LM-head K cores, 8-row mixer rectangles,
# power-of-two lanes-conv blocks, moe_compute at every width, BF4 or BF8 experts.
SECOND_MODEL_GRIDS_TP2 = {
    "ttnn.grids:MOE_STORAGE_CORES": "4",
    "ttnn.grids:FLAT_STORAGE_CORES": "4",
    "ttnn.grids:LM_HEAD_STORAGE_CORES": "32",
    "ttnn.fused.shared_expert:STORAGE_CORES": "4",
    "ttnn.fused.placement:STORAGE_CORES": "tuple(tuple(0, 0), tuple(1, 0), tuple(2, 0), tuple(3, 0))",
    "ttnn.fused.mtp_mixer:RECT_ROWS": "8",
    "ttnn.fused.ple:CONV_LANES_BLOCKS": "tuple(1, 2, 4, 8, 16, 32)",
    "ttnn.qsa:QUERY_HEADS_PER_DEVICE": "8",
    "ttnn.moe:ROUTED_ROWS_DEFAULT": "{}",
    "ttnn.moe:ROUTED_EXPERT_DTYPES": "tuple(DataType.BFLOAT4_B, DataType.BFLOAT8_B)",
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
    assert cache_layout(root, "c32768-p150-x2-tp2") == {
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


SECOND_MODEL_PROCESS = textwrap.dedent(
    """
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
    """
)


def test_second_model_is_keyed_refused_and_fails_closed_static():
    result = _run(["-c", f"SECOND = {SECOND!r}\n" + SECOND_MODEL_PROCESS], _environment(2, SECOND))
    assert result.returncode == 0 and result.stdout.strip().endswith("ok"), result.stderr[-4000:]
