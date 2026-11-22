# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import json
import os
import re
from contextlib import contextmanager
from pathlib import Path

import pytest

# Test modules of the features that serve only on the TP4 (1x4) mesh (``contracts.require_tp4``: the concurrent lanes,
# the prefill slab) or whose fixtures are TP4-shaped (the MTP pass's candidate distributions / speculative sampling /
# device acceptance, built on the 4-shard 256-lane candidate row): skipped when the process runs QWEN38_TP=1 or 2.
# MTP drafting itself serves at every TP (U6): its verify / draft / rows / long-chunk modules run at every width.
TP4_ONLY_TEST_MODULES = frozenset(
    {
        "test_candidate_distributions_no_device",
        # the MTP lanes' verify rows (5 rows per lane, the lane rows state): the MTP lanes stay TP4 only (W14a lifts
        # the plain lanes); at TP2 this device test did not finish within 30 min
        "test_gdn_lanes_device",
        "test_mtp_lanes_no_device",
        "test_mtp_sampled_session_no_device",
        "test_qwen38_lanes_server_no_device",
        "test_qwen38_mtp_device_accept_no_device",
        "test_speculative_sampling_no_device",
        "test_ttnn_prefill_slab_no_device",
    }
)


def pytest_collection_modifyitems(config, items):
    from models.demos.blackhole.qwen38_flash_next.config import tp_size_from_env

    tp = tp_size_from_env()
    if tp == 4:
        return
    skip = pytest.mark.skip(
        reason=f"a TP4-only feature or fixture (lanes, the prefill slab, TP4-shaped MTP sampling); QWEN38_TP={tp}"
    )
    for item in items:
        if Path(str(item.fspath)).stem in TP4_ONLY_TEST_MODULES:
            item.add_marker(skip)


@contextmanager
def _expect_error(expected_exception, match=None):
    try:
        yield
    except expected_exception as exception:
        if match is not None and re.search(match, str(exception)) is None:
            raise AssertionError(f"Exception message did not match {match!r}: {exception}") from exception
    else:
        raise AssertionError(f"Expected {expected_exception} to be raised")


@pytest.fixture
def expect_error():
    return _expect_error


@pytest.fixture
def pcc_thresholds():
    """The PCC floors of the tiered unit tests, keyed by test function name (pcc_thresholds.json)."""

    return json.loads(Path(__file__).with_name("pcc_thresholds.json").read_text())


def _checkpoint_root(unset) -> Path:
    """The checkpoint directory ``MODEL_WEIGHTS_DIR`` or ``QWEN38_CHECKPOINT`` names, or ``HF_MODEL``'s snapshot at the
    pinned revision in the local Hugging Face cache (offline).  A named path that is not a directory fails the test;
    with no variable set, ``unset`` (``pytest.skip`` or ``pytest.fail``) gets the message."""

    for name in ("MODEL_WEIGHTS_DIR", "QWEN38_CHECKPOINT"):
        if os.environ.get(name):
            root = Path(os.environ[name])
            if not root.is_dir():
                pytest.fail(f"{name}={os.environ[name]} is not a checkpoint directory")
            return root
    if os.environ.get("HF_MODEL"):
        from huggingface_hub import snapshot_download

        from models.demos.blackhole.qwen38_flash_next.checkpoint import PINNED_CHECKPOINT_REVISION

        return Path(
            snapshot_download(os.environ["HF_MODEL"], revision=PINNED_CHECKPOINT_REVISION, local_files_only=True)
        )
    unset("set QWEN38_CHECKPOINT (or MODEL_WEIGHTS_DIR) to the checkpoint directory, or HF_MODEL to its id")


@pytest.fixture(scope="session")
def checkpoint_dir() -> Path:
    """The checkpoint of the no-device tests that read one: skipped when no variable names it."""

    return _checkpoint_root(pytest.skip)


@pytest.fixture(scope="session")
def device_checkpoint_dir() -> Path:
    """The checkpoint of the device tests: failed when no variable names it."""

    return _checkpoint_root(pytest.fail)


@pytest.fixture(scope="module")
def release_checkpoint(checkpoint_dir):
    from models.demos.blackhole.qwen38_flash_next.checkpoint import Qwen38Checkpoint

    return Qwen38Checkpoint(checkpoint_dir)


@pytest.fixture(scope="module")
def release_placement(release_checkpoint):
    from models.demos.blackhole.qwen38_flash_next.config import Qwen38Placement

    return Qwen38Placement(release_checkpoint.config, mesh_shape=(1, 4), physical_ids=(0, 1, 2, 3))


@pytest.fixture(scope="module")
def chat_template(checkpoint_dir):
    from models.demos.blackhole.qwen38_flash_next.chat import Qwen38OfficialChatTemplate

    return Qwen38OfficialChatTemplate(checkpoint_dir)


@pytest.fixture
def rows_fake(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import install_rows_fake

    return install_rows_fake(monkeypatch)


@pytest.fixture
def verify_fake(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import install_verify_fake

    return install_verify_fake(monkeypatch)


@pytest.fixture(scope="module")
def gdn_weights():
    """The oracle GDN weights and their device form (helpers/torch_ttnn.py)."""

    from models.demos.blackhole.qwen38_flash_next.tests.helpers.torch_ttnn import device_gdn_weights, gdn_oracle_weights

    oracle = gdn_oracle_weights()
    return oracle, device_gdn_weights(oracle)


@pytest.fixture
def prefill_fakes(monkeypatch):
    from models.demos.blackhole.qwen38_flash_next.tests.helpers.prefill import install_prefill_fakes

    return install_prefill_fakes(monkeypatch)


@pytest.fixture
def tp_harness(mesh_device, tmp_path, device_checkpoint_dir):
    """The device-side harness on the root ``mesh_device`` fixture; imported here so no-device tests load without ttnn."""

    from models.demos.blackhole.qwen38_flash_next.tests.helpers.tp_harness import Qwen38TPHarness

    return Qwen38TPHarness(mesh_device, tmp_path, device_checkpoint_dir)
