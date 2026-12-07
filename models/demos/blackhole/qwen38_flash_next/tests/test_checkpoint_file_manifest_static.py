# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The checkpoint file-manifest guard (``checkpoint.verify_hub_file_manifest``): a second-model checkpoint directory
whose hub download records disagree with the pinned file manifest is refused, so no converted cache keyed by the
pinned manifest can be filled from another revision's weights (the MTP-only update keeps index and headers)."""

import dataclasses
import hashlib
import json
import os
import shutil
from pathlib import Path

import pytest
from loguru import logger

from models.demos.blackhole.qwen38_flash_next import manifests
from models.demos.blackhole.qwen38_flash_next.checkpoint import (
    HUB_RECORD_DIRECTORY,
    Qwen38Checkpoint,
    hub_record_sha256,
    verify_hub_file_manifest,
)

SHARDS = tuple(f"model-{i:05d}-of-00003.safetensors" for i in range(1, 4))
OLD_COMMIT = "849378c8db0d4537b7c6731738147378729d8920"
NEW_COMMIT = "e45bb9529f2e6c3f4c2c91984926a3e1619f296d"


def _sha(seed: str) -> str:
    return hashlib.sha256(seed.encode()).hexdigest()


def _write_records(root: Path, shas: dict[str, str], commit: str = NEW_COMMIT) -> None:
    records = root / HUB_RECORD_DIRECTORY
    records.mkdir(parents=True, exist_ok=True)
    for name, sha in shas.items():
        (records / f"{name}.metadata").write_text(f"{commit}\n{sha}\n1796459219.5\n")


def _manifest(shas: dict[str, str]) -> str:
    return hashlib.sha256("\n".join(sorted(f"{sha}  {name}" for name, sha in shas.items())).encode()).hexdigest()


def _pins(file_manifest: str, *, from_records: bool = True) -> manifests.CheckpointManifest:
    return dataclasses.replace(
        manifests.QWEN4_35B_A3B.checkpoint,
        file_manifest_sha256=file_manifest,
        file_manifest_from_hub_records=from_records,
    )


def test_only_the_second_model_measures_its_file_manifest_from_records_static():
    assert manifests.QWEN4_35B_A3B.checkpoint.file_manifest_from_hub_records
    assert not manifests.QWEN38_FLASH_NEXT.checkpoint.file_manifest_from_hub_records


def test_matching_records_pass_and_the_commit_line_is_ignored_static(tmp_path):
    shas = {name: _sha(name) for name in SHARDS}
    # Shards unchanged across revisions keep the commit of their first download (the copied records of the new dir).
    _write_records(tmp_path, {SHARDS[0]: shas[SHARDS[0]]}, commit=OLD_COMMIT)
    _write_records(tmp_path, {name: shas[name] for name in SHARDS[1:]}, commit=NEW_COMMIT)
    assert hub_record_sha256(tmp_path, SHARDS[0]) == shas[SHARDS[0]]
    assert verify_hub_file_manifest(tmp_path, SHARDS, _pins(_manifest(shas))) == _manifest(shas)


def test_mismatching_records_are_refused_with_both_manifests_static(tmp_path):
    shas = {name: _sha(name) for name in SHARDS}
    pinned = _manifest(shas)
    edited = dict(shas, **{SHARDS[-1]: _sha("the other revision's MTP shard")})
    _write_records(tmp_path, edited)
    with pytest.raises(ValueError) as error:
        verify_hub_file_manifest(tmp_path, SHARDS, _pins(pinned))
    message = str(error.value)
    assert str(tmp_path) in message and _manifest(edited) in message and pinned in message
    assert "QWEN38_CHECKPOINT" in message and manifests.QWEN4_35B_A3B.checkpoint.revision in message


def test_mismatch_is_not_checked_for_a_release_manifest_pin_static(tmp_path):
    shas = {name: _sha(name) for name in SHARDS}
    _write_records(tmp_path, shas)
    assert verify_hub_file_manifest(tmp_path, SHARDS, _pins("0" * 64, from_records=False)) is None


@pytest.mark.parametrize("missing", ["all", "one"])
def test_missing_records_skip_with_a_logged_note_static(tmp_path, missing):
    shas = {name: _sha(name) for name in SHARDS}
    if missing == "one":
        _write_records(tmp_path, {name: shas[name] for name in SHARDS[:-1]})
    notes: list[str] = []
    sink = logger.add(lambda message: notes.append(str(message)), level="INFO")
    try:
        assert verify_hub_file_manifest(tmp_path, SHARDS, _pins("0" * 64)) is None
    finally:
        logger.remove(sink)
    assert any("no hub download record" in note and "not verified" in note for note in notes)


def _second_model_checkpoint() -> Path:
    root = os.environ.get("QWEN38_CHECKPOINT")
    if not root or not (Path(root) / "config.json").is_file():
        pytest.skip("QWEN38_CHECKPOINT is not set to a checkpoint")
    document = json.loads((Path(root) / "config.json").read_text())
    if manifests.manifest_for_document(document) is not manifests.QWEN4_35B_A3B:
        pytest.skip("QWEN38_CHECKPOINT is not a second-model checkpoint")
    return Path(root)


def test_checkpoint_construction_runs_the_guard_static(tmp_path):
    """Only the small files of the real checkpoint are copied: config, index and the hub records."""

    source = _second_model_checkpoint()
    for name in ("config.json", "model.safetensors.index.json"):
        shutil.copyfile(source / name, tmp_path / name)
    shutil.copytree(source / HUB_RECORD_DIRECTORY, tmp_path / HUB_RECORD_DIRECTORY)
    pins = manifests.QWEN4_35B_A3B.checkpoint
    checkpoint = Qwen38Checkpoint(tmp_path)
    assert checkpoint.pins == pins and len(checkpoint.shards) == pins.shards

    record = tmp_path / HUB_RECORD_DIRECTORY / f"{checkpoint.shards[-1]}.metadata"
    commit, _, *rest = record.read_text().split("\n")
    record.write_text("\n".join([commit, _sha("another revision"), *rest]))
    with pytest.raises(ValueError, match="point QWEN38_CHECKPOINT at a checkpoint of revision"):
        Qwen38Checkpoint(tmp_path)

    shutil.rmtree(tmp_path / ".cache")
    assert Qwen38Checkpoint(tmp_path).pins == pins
