# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The argument words of a program with Rust kernels, for tools and tests: a new library says itself where they are (safe_program.words_of, common_of and
rewrite), as it writes them for one kernel instead of three; with an older one they are in each kernel's descriptor. The model never needs them:
it renews programs with ttnn_rust.kept."""


def _library():
    try:
        import ttnn_rust
    except ImportError:
        return None
    return ttnn_rust.safe_program if hasattr(ttnn_rust.safe_program, "words_of") else None


def is_rust(program, i: int) -> bool:
    return str(program.kernels[i].kernel_source).endswith(".rs")


def words_of(program, i: int, core) -> list:
    """the own arguments of a core that kernel number i of the program reads"""
    lib = _library()
    if lib and is_rust(program, i):
        return list(lib.words_of(program, i, core))
    return list(program.kernels[i].runtime_args[core[0]][core[1]])


def common_of(program, i: int) -> list:
    """the common arguments that kernel number i of the program reads"""
    lib = _library()
    return list(lib.common_of(program, i)) if lib and is_rust(program, i) else list(program.kernels[i].common_runtime_args)


def set_common(program, part: int, words: list) -> None:
    """other common arguments, as many as before, for the three kernels of a part"""
    lib = _library()
    if lib:
        lib.rewrite(program, part, common=words)
    else:
        for i in range(3 * part, 3 * part + 3):
            program.kernels[i].common_runtime_args = words
