# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N37 (copy of qwen38_flash_next/cpu/build.py, nc95 names, -ffp-contract=off). Build ``nc95_moe.cpp`` into a small shared library on first use and cache it.

Plain C ABI + ctypes: no torch headers, no pybind, no OpenMP (the kernel has its own thread pool, so it never shares
or fights over torch's libgomp). The cache key covers the source, the compiler identity, the flags and the host CPU
model/flags (``-march=native``). Concurrent first builds are serialized with a file lock and published atomically.

Environment:
    NC95_CPU_MOE_CXX        compiler (default: ``g++``)
    NC95_CPU_MOE_BUILD_DIR  cache directory (default: ``$XDG_CACHE_HOME/nc95_cpu_moe`` or ``~/.cache/...``)
"""

from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

SOURCE = Path(__file__).with_name("nc95_moe.cpp")
CXX_FLAGS = ("-O3", "-march=native", "-std=c++20", "-fPIC", "-shared", "-pthread", "-fno-math-errno", "-ffp-contract=off", "-Wall")
LIBRARY_NAME = "libnc95_cpu_moe.so"


def _compiler() -> str:
    cxx = os.environ.get("NC95_CPU_MOE_CXX", "g++")
    path = shutil.which(cxx)
    if path is None:
        raise RuntimeError(f"C++ compiler {cxx!r} not found (set NC95_CPU_MOE_CXX)")
    return path


def _build_dir() -> Path:
    if os.environ.get("NC95_CPU_MOE_BUILD_DIR"):
        return Path(os.environ["NC95_CPU_MOE_BUILD_DIR"])
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return base / "nc95_cpu_moe"


def _cpu_identity() -> str:
    model, flags = "", ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if not model and line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
            elif not flags and line.startswith("flags"):
                flags = line.split(":", 1)[1].strip()
            if model and flags:
                break
    except OSError:
        pass
    return f"{model}|{flags}"


def library_path(flags: tuple[str, ...] = ()) -> Path:
    """Return the path of the built library, compiling it first if needed. ``flags``: more compiler flags (tests), a
    library of its own."""

    cxx = _compiler()
    flags = (*CXX_FLAGS, *flags)
    version = subprocess.run([cxx, "--version"], check=True, capture_output=True, text=True).stdout
    source = SOURCE.read_bytes()
    key = hashlib.sha256(
        b"\0".join([source, version.encode(), " ".join(flags).encode(), _cpu_identity().encode()])
    ).hexdigest()[:20]
    out_dir = _build_dir() / key
    lib = out_dir / LIBRARY_NAME
    if lib.exists():
        return lib
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if lib.exists():
            return lib
        with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
            tmp_lib = Path(tmp) / LIBRARY_NAME
            result = subprocess.run(
                [cxx, *flags, str(SOURCE), "-o", str(tmp_lib)], capture_output=True, text=True
            )
            if result.returncode != 0:
                raise RuntimeError(f"building {SOURCE.name} failed:\n{result.stderr}")
            os.replace(tmp_lib, lib)
    return lib
