# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tt-metal's toolchain for kernels in safe Rust, which nc95 always needs: most of its own kernels have no other version.

TT_METAL_RUST_TOOLCHAIN names its folder, and the folder's python/ is in PYTHONPATH. tools/nc95_vllm_serve.sh sets both and also looks
whether the library is new enough."""

from __future__ import annotations

import os

VARIABLE = "TT_METAL_RUST_TOOLCHAIN"
_found = set()  # folders that were looked at and are one: this runs before each launch
_kernels = {}  # (the library, source, constants): its Kernel


def helper():
    """The toolchain's Python module ttnn_rust. Imported only here, at the first launch, so that all that needs no kernel works without it."""
    root = os.environ.get(VARIABLE)
    if root not in _found:
        if not root or not os.path.isfile(os.path.join(root, "bin", "tt-rust-kernel")):
            raise RuntimeError(f"nc95's kernels are in Rust: {VARIABLE} has to name tt-metal's toolchain for Rust kernels (a folder with "
                               f"bin/tt-rust-kernel), it is {root!r}")
        _found.add(root)
    try:
        import ttnn_rust
    except ImportError as e:
        raise RuntimeError(f"nc95's kernels are in Rust: put {root}/python into PYTHONPATH, for the module ttnn_rust of {VARIABLE} ({e})") from e
    return ttnn_rust


def kernel_of(rust, source: str, **constants):
    """The library's Kernel of this source and these constants (rust: helper()). Kept here: the library's own `kernel` also gives the same object
    again, but looks on the disk for the source first, at each launch. source: an absolute path"""
    key = (rust, source, *constants.items())
    k = _kernels.get(key)
    if k is None:
        k = _kernels[key] = rust.kernel(source, **constants)
    return k


def refuse(kernel: str, why: str | None) -> None:
    """Stops a call that the kernel isn't written for. why: what the call has that the kernel hasn't, or None"""
    if why:
        raise ValueError(f"{kernel}: there is no kernel for this form: {why}")
