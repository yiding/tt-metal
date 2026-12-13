# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""The public launcher without a device: ``--help`` and ``--validate-only`` behave the same from the model directory
and from an unrelated directory, the interpreter it starts runs from the repository root (so the model's own ``ttnn/``
package never shadows ttnn), relative path arguments are the caller's, a tree without git history starts only
with its head declared, and p150-line exports the device indices the server derives from the host's device nodes."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

from models.demos.blackhole.qwen38_flash_next.tests.helpers.chat import skip_without_git_checkout
from models.demos.blackhole.qwen38_flash_next.tools.hardware_profiles import P150_LINE

MODEL_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = MODEL_DIR.parents[3]
LAUNCHER = MODEL_DIR / "tools" / "run_qwen38_chat_server.sh"
# a stand-in for the venv interpreter: the extension probe (``-c``) answers with a file under the checkout, the server
# run reports its working directory and its arguments
STUB_PYTHON = f"""#!/usr/bin/env bash
if [[ "$1" == -c ]]; then printf '%s\\n' "{REPO_ROOT}/ttnn/ttnn/__init__.py"; exit 0; fi
printf 'cwd=%s\\n' "$PWD"
printf 'arg=%s\\n' "$@"
"""


def run_launcher(cwd: Path, *args: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "TT_METAL_HOME": str(REPO_ROOT)}  # the launcher refuses another checkout's TT_METAL_HOME
    return subprocess.run(
        ["bash", str(LAUNCHER), *args],
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=120,
    )


@pytest.fixture
def stub_python(tmp_path) -> Path:
    """The stand-in interpreter (the launcher records the checkout's head: a git checkout only)."""

    skip_without_git_checkout(REPO_ROOT)
    stub = tmp_path / "python"
    stub.write_text(STUB_PYTHON)
    stub.chmod(0o755)
    (tmp_path / "checkpoint").mkdir()
    return stub


def test_help_is_the_same_from_the_model_directory_and_from_elsewhere(tmp_path) -> None:
    runs = [run_launcher(cwd, "--help") for cwd in (MODEL_DIR, tmp_path)]
    for run in runs:
        assert run.returncode == 2 and run.stdout == ""
        assert run.stderr.startswith("Start the Qwen3.8-Flash-Next chat server")
        assert "--validate-only" in run.stderr and "set -euo pipefail" not in run.stderr
    assert runs[0].stderr == runs[1].stderr


def test_validate_only_runs_the_interpreter_from_the_repository_root_wherever_it_is_started(
    tmp_path, stub_python
) -> None:
    checkpoint, cache_root, elsewhere = tmp_path / "checkpoint", tmp_path / "cache", tmp_path / "elsewhere"
    elsewhere.mkdir()
    paths = {"--checkpoint": checkpoint, "--cache-root": cache_root, "--python": stub_python}
    reports = []
    for cwd in (MODEL_DIR, elsewhere):
        relative = [value for flag, path in paths.items() for value in (flag, os.path.relpath(path, cwd))]
        run = run_launcher(cwd, "--profile", "p150-line", *relative, "--validate-only")
        assert run.returncode == 0, run.stderr
        lines = run.stdout.splitlines()
        assert lines[0] == f"cwd={REPO_ROOT}", lines[0]
        args = [line[len("arg=") :] for line in lines[1:]]
        assert args[0] == str(MODEL_DIR / "tools" / "qwen38_chat_server.py") and args[-1] == "--validate-only"
        # path arguments are the caller's, resolved before the launcher changes directory; the run directory is
        # time-stamped and differs between the two runs
        assert Path(args[args.index("--checkpoint") + 1]).resolve() == checkpoint.resolve()
        assert Path(args[args.index("--component-cache-root") + 1]).resolve().is_relative_to(cache_root.resolve())
        reports.append(
            [
                "<run-dir>" if Path(value).resolve().is_relative_to(cache_root.resolve() / "runs") else value
                for value in (str(Path(value).resolve()) if value.startswith((".", "/")) else value for value in args)
            ]
        )
    assert reports[0] == reports[1]


def test_long_chunks_and_a_slab_combine_with_mtp(tmp_path, stub_python) -> None:
    """The MTP chain prefills in 128-row chunks and in slabs: both flag pairs reach the server. A slab above the
    2048-row cap is refused."""

    checkpoint, cache_root = tmp_path / "checkpoint", tmp_path / "cache"
    common = ("--profile", "p150-line", "--checkpoint", str(checkpoint), "--cache-root", str(cache_root))
    common += ("--python", str(stub_python))
    run = run_launcher(tmp_path, *common, "--long-chunks", "--mtp", "4", "--validate-only")
    assert run.returncode == 0, run.stderr
    args = [line[len("arg=") :] for line in run.stdout.splitlines()[1:]]
    assert "--long-chunks" in args and args[args.index("--mtp") + 1] == "4"
    slab = run_launcher(tmp_path, *common, "--prefill-slab", "256", "--mtp", "4", "--validate-only")
    assert slab.returncode == 0, slab.stderr
    args = [line[len("arg=") :] for line in slab.stdout.splitlines()[1:]]
    assert args[args.index("--prefill-slab") + 1] == "256" and args[args.index("--mtp") + 1] == "4"
    capped = run_launcher(tmp_path, *common, "--prefill-slab", "4096", "--validate-only")
    assert capped.returncode == 2 and "256..2048" in capped.stderr, (capped.returncode, capped.stderr)
    acceptance = run_launcher(tmp_path, *common, "--acceptance", "--acceptance-only", "--require-json-96")
    assert acceptance.returncode == 0, acceptance.stderr
    assert "arg=--acceptance-only" in acceptance.stdout and "arg=--acceptance-prompts" in acceptance.stdout
    launcher = LAUNCHER.read_text(encoding="utf-8")
    assert "--long-chunks and --mtp are alternatives" not in launcher
    assert "--prefill-slab and --mtp are alternatives" not in launcher
    assert "accepted for compatibility: the 128-row chunks are the server's default (combines with --mtp)" in launcher


def test_mtp_is_on_by_default_at_tp1_and_tp2_and_off_on_four_devices(tmp_path, stub_python) -> None:
    """The two-card profiles (p150-x2-tp2 / p150-x2-tp1) serve with MTP depth 4 unless told otherwise; ``--mtp 0`` and
    ``--no-mtp`` turn it off, ``--mtp K`` picks the depth. The four-device profiles keep MTP opt-in."""

    base = ("--checkpoint", str(tmp_path / "checkpoint"), "--cache-root", str(tmp_path / "cache"))
    base += ("--python", str(stub_python), "--validate-only")

    def server_args(*args: str) -> list[str]:
        run = run_launcher(tmp_path, *base, *args)
        assert run.returncode == 0, run.stderr
        return [line[len("arg=") :] for line in run.stdout.splitlines()[1:]]

    for profile in ("p150-x2-tp2", "p150-x2-tp1"):
        args = server_args("--profile", profile)
        assert args[args.index("--mtp") + 1] == "4", args
        assert "--mtp" not in server_args("--profile", profile, "--mtp", "0")
        assert "--mtp" not in server_args("--profile", profile, "--no-mtp")
        args = server_args("--profile", profile, "--mtp", "3")
        assert args[args.index("--mtp") + 1] == "3", args
    assert "--mtp" not in server_args("--profile", "p150-line")
    args = server_args("--profile", "p150-line", "--mtp", "4")
    assert args[args.index("--mtp") + 1] == "4", args
    refused = run_launcher(tmp_path, *base, "--profile", "p150-x2-tp2", "--mtp", "2")
    assert refused.returncode == 2 and "--mtp takes 3, 4 or 5" in refused.stderr, refused.stderr
    help_text = run_launcher(tmp_path, "--help").stderr
    assert "--no-mtp" in help_text and "default 4 on p150-x2-tp2 / p150-x2-tp1" in help_text, help_text


def test_the_p150_x2_profiles_listen_on_loopback_unless_told_otherwise(tmp_path, stub_python) -> None:
    """The two-card profiles do not serve the LAN (the server refuses a non-loopback --host on them), so the launcher
    defaults them to 127.0.0.1; an explicit --host still reaches the server, and the four-device profiles keep 0.0.0.0."""

    base = ("--checkpoint", str(tmp_path / "checkpoint"), "--cache-root", str(tmp_path / "cache"))
    base += ("--python", str(stub_python), "--validate-only")

    def server_host(*args: str) -> str:
        run = run_launcher(tmp_path, *base, *args)
        assert run.returncode == 0, run.stderr
        server_args = [line[len("arg=") :] for line in run.stdout.splitlines()[1:]]
        return server_args[server_args.index("--host") + 1]

    for profile in ("p150-x2-tp2", "p150-x2-tp1"):
        assert server_host("--profile", profile) == "127.0.0.1"
        assert server_host("--profile", profile, "--host", "::1") == "::1"
    assert server_host("--profile", "p150-line") == "0.0.0.0"
    assert "both listen on 127.0.0.1 unless --host" in run_launcher(tmp_path, "--help").stderr


def test_lanes_and_their_stall_budget_reach_the_server(tmp_path, stub_python) -> None:
    common = ("--profile", "p150-line", "--checkpoint", str(tmp_path / "checkpoint"), "--cache-root", str(tmp_path))
    common += ("--python", str(stub_python), "--mtp", "4", "--no-sampling", "--validate-only")
    run = run_launcher(tmp_path, *common, "--lanes", "4", "--lanes-stall-budget", "off")
    assert run.returncode == 0, run.stderr
    args = [line[len("arg=") :] for line in run.stdout.splitlines()[1:]]
    assert args[args.index("--lanes") + 1] == "4" and args[args.index("--lanes-stall-budget") + 1] == "off"
    assert "--sampling" not in args
    refused = run_launcher(tmp_path, *common, "--lanes", "0")
    assert refused.returncode == 2 and "--lanes must be a positive integer" in refused.stderr, refused.stderr


def test_the_stream_cutoff_reaches_the_server_and_is_validated(tmp_path, stub_python, monkeypatch) -> None:
    """U21: ``--stream-min-rows N`` reaches the server (an integer >= 0); ``QWEN38_STREAM_MIN_ROWS`` passes through
    the environment and is printed."""

    common = ("--profile", "p150-x2-tp2", "--checkpoint", str(tmp_path / "checkpoint"), "--cache-root", str(tmp_path))
    common += ("--python", str(stub_python), "--validate-only")
    run = run_launcher(tmp_path, *common)
    assert run.returncode == 0, run.stderr
    assert "arg=--stream-min-rows" not in run.stdout and "QWEN38_STREAM_MIN_ROWS" not in run.stderr
    run = run_launcher(tmp_path, *common, "--stream-min-rows", "512")
    assert run.returncode == 0, run.stderr
    args = [line[len("arg=") :] for line in run.stdout.splitlines()[1:]]
    assert args[args.index("--stream-min-rows") + 1] == "512"
    refused = run_launcher(tmp_path, *common, "--stream-min-rows", "-1")
    assert refused.returncode == 2 and "--stream-min-rows takes an integer >= 0" in refused.stderr, refused.stderr
    monkeypatch.setenv("QWEN38_STREAM_MIN_ROWS", "768")
    run = run_launcher(tmp_path, *common)
    assert run.returncode == 0 and "QWEN38_STREAM_MIN_ROWS=768" in run.stderr, run.stderr


def test_a_tree_without_git_history_starts_only_with_its_declared_head(tmp_path) -> None:
    """A tree without git history (such as a CI image) takes its head from QWEN38_TT_METAL_SHA, as the server's
    runtime admission does; without a 40-hex value the launcher refuses before it probes the interpreter."""

    tree = tmp_path / "tree"
    launcher = tree / LAUNCHER.relative_to(REPO_ROOT)
    launcher.parent.mkdir(parents=True)
    launcher.write_text(LAUNCHER.read_text(encoding="utf-8"), encoding="utf-8")
    (tree / "ttnn" / "ttnn").mkdir(parents=True)
    (tree / "ttnn" / "ttnn" / "__init__.py").touch()
    stub = tmp_path / "python"
    stub.write_text(STUB_PYTHON.replace(str(REPO_ROOT), str(tree)))
    stub.chmod(0o755)
    (tmp_path / "checkpoint").mkdir()
    head = "0123456789abcdef0123456789abcdef01234567"
    runs = {}
    for declared in (None, head[:12], head):
        env = {name: value for name, value in os.environ.items() if name != "QWEN38_TT_METAL_SHA"}
        env["TT_METAL_HOME"] = str(tree)
        if declared is not None:
            env["QWEN38_TT_METAL_SHA"] = declared
        runs[declared] = subprocess.run(
            ["bash", str(launcher), "--profile", "p150-line", "--checkpoint", str(tmp_path / "checkpoint")]
            + ["--cache-root", str(tmp_path / "cache"), "--python", str(stub), "--validate-only"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=120,
        )
    for declared in (None, head[:12]):
        run = runs[declared]
        assert run.returncode == 2 and "set QWEN38_TT_METAL_SHA" in run.stderr, (declared, run.returncode, run.stderr)
    run = runs[head]
    assert run.returncode == 0, run.stderr
    assert f"head {head}" in run.stderr and run.stdout.splitlines()[-1] == "arg=--validate-only", run.stdout


@pytest.mark.parametrize(
    ("present", "devices", "nodes", "visible"),
    (
        ((4, 5, 6, 7), None, "4,5,6,7", "0,1,2,3"),  # a container scoped to four chips other than 0-3
        ((4, 5, 6, 7), "4,5,6,7", "4,5,6,7", "0,1,2,3"),
        (tuple(range(8)), "4,5,6,7", "4,5,6,7", "4,5,6,7"),  # four chips of a larger host
        (tuple(range(8)), None, None, "0,1,2,3"),
        ((0, 1, 2, 3), None, None, "0,1,2,3"),
    ),
)
def test_p150_line_takes_umd_indices_when_its_chips_are_all_the_host_presents(
    tmp_path, present, devices, nodes, visible
) -> None:
    """The launcher exports the TT_VISIBLE_DEVICES the server derives (``with_device_nodes``) from a fake device
    listing, and a host that presents exactly four nodes runs p150-line on them without --devices."""

    tree = tmp_path / "tree"
    launcher = tree / LAUNCHER.relative_to(REPO_ROOT)
    launcher.parent.mkdir(parents=True)
    device_root = tmp_path / "dev-tenstorrent"
    device_root.mkdir()
    for node in present:
        (device_root / str(node)).touch()
    source = LAUNCHER.read_text(encoding="utf-8")
    assert source.count("readonly DEVICE_ROOT=/dev/tenstorrent\n") == 1
    launcher.write_text(source.replace("DEVICE_ROOT=/dev/tenstorrent\n", f"DEVICE_ROOT={device_root}\n"))
    (tree / "ttnn" / "ttnn").mkdir(parents=True)
    (tree / "ttnn" / "ttnn" / "__init__.py").touch()
    stub = tmp_path / "python"
    stub.write_text(STUB_PYTHON.replace(str(REPO_ROOT), str(tree)) + 'printf "visible=%s\\n" "$TT_VISIBLE_DEVICES"\n')
    stub.chmod(0o755)
    (tmp_path / "checkpoint").mkdir()
    env = {**os.environ, "TT_METAL_HOME": str(tree), "QWEN38_TT_METAL_SHA": "0123456789abcdef0123456789abcdef01234567"}
    command = ["bash", str(launcher), "--profile", "p150-line", "--checkpoint", str(tmp_path / "checkpoint")]
    command += ["--cache-root", str(tmp_path / "cache"), "--python", str(stub), "--validate-only"]
    command += [] if devices is None else ["--devices", devices]
    run = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    lines = run.stdout.splitlines()
    args = [line[len("arg=") :] for line in lines if line.startswith("arg=")]
    assert lines[-1] == f"visible={visible}", lines
    assert (args[args.index("--device-nodes") + 1] if "--device-nodes" in args else None) == nodes
    if nodes is not None:
        moved = P150_LINE.with_device_nodes(tuple(int(node) for node in nodes.split(",")), present=present)
        assert moved.visible_devices == visible


def test_the_launcher_changes_directory_before_the_interpreter_runs() -> None:
    launcher = LAUNCHER.read_text(encoding="utf-8")
    change = launcher.index('cd "$REPO_ROOT"')
    assert launcher.index('[[ -d "$checkpoint" ]]') < change < launcher.index("import ttnn._ttnn")
    assert change < launcher.index('exec "$python" "$SERVER"')
    assert "Start it from any directory, the model directory included" in launcher


@pytest.mark.parametrize(
    ("profile", "tp", "visible", "descriptor"),
    (
        ("p150-x2-tp2", "2", "0,1", "p150_x2_400g_1x2_line_mesh_graph_descriptor.textproto"),
        ("p150-x2-tp1", "1", "0", ""),
    ),
)
def test_the_p150_x2_profiles_export_their_width_and_descriptor(tmp_path, profile, tp, visible, descriptor) -> None:
    """The hybrid profiles: QWEN38_TP is the profile's chip count, TP2 exports the shipped 1x2 descriptor and TP1
    unsets an inherited one (the two-card descriptor cannot embed into one chip). A ttnn built in another checkout is
    admitted through QWEN38_TTNN_CHECKOUT (a model workspace sharing one tt-metal build)."""

    tree = tmp_path / "tree"
    launcher = tree / LAUNCHER.relative_to(REPO_ROOT)
    launcher.parent.mkdir(parents=True)
    launcher.write_text(LAUNCHER.read_text(encoding="utf-8"))
    # the launcher sources its sibling for the pinned-cache default (W39)
    helper = LAUNCHER.parent / "qwen38_pinned_cache.sh"
    (launcher.parent / helper.name).write_text(helper.read_text(encoding="utf-8"))
    build = tmp_path / "build"
    (build / "ttnn" / "ttnn").mkdir(parents=True)
    (build / "ttnn" / "ttnn" / "__init__.py").touch()
    stub = tmp_path / "python"
    stub.write_text(
        STUB_PYTHON.replace(str(REPO_ROOT), str(build))
        + 'printf "tp=%s\\nvisible=%s\\ndescriptor=%s\\n" "$QWEN38_TP" "$TT_VISIBLE_DEVICES" "${TT_MESH_GRAPH_DESC_PATH-}"\n'
    )
    stub.chmod(0o755)
    (tmp_path / "checkpoint").mkdir()
    env = {
        **os.environ,
        "TT_METAL_HOME": str(build),
        "QWEN38_TTNN_CHECKOUT": str(build),
        "QWEN38_TT_METAL_SHA": "0123456789abcdef0123456789abcdef01234567",
        "TT_MESH_GRAPH_DESC_PATH": "/inherited/two-card.textproto",
    }
    command = ["bash", str(launcher), "--profile", profile, "--checkpoint", str(tmp_path / "checkpoint")]
    command += ["--cache-root", str(tmp_path / "cache"), "--python", str(stub), "--validate-only"]
    run = subprocess.run(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=120)
    assert run.returncode == 0, run.stderr
    lines = run.stdout.splitlines()
    assert f"tp={tp}" in lines and f"visible={visible}" in lines, lines
    expected = "" if not descriptor else str(launcher.parent / descriptor)
    assert f"descriptor={expected}" in lines, lines
    assert f"TP{tp}" in run.stderr
    refused = subprocess.run(
        command + ["--devices", "0,1,2,3"], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    assert refused.returncode == 2 and "do not apply" in refused.stderr, refused.stderr
