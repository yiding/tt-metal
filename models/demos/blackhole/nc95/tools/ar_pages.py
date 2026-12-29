# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The order of the numbers in ar_rows.pages, on the host, for the checks. Written down a second time on purpose: the kernels take it from the
library's `place`, and this says independently where each number has to be."""

import torch

LEFT_AND_RIGHT = 2  # halves of a tile, 16 numbers wide


def order(rows: int, width: int) -> torch.Tensor:
    """[pages, numbers of a page]: for each number of a part's pages, which one of the row-major [rows, width] it is.

    Tile t of a row is in page t / 6 % h, h = width / 384, as the tile t / (6 h) * 6 + t % 6 there: pieces 0 to h - 1 are the first halves of the
    h pages, the others the second ones. A tile is the rows of its left half, then those of its right half."""
    h, tiles = width // 384, width // 32
    assert h * 384 == width, width
    at = torch.full((h, 384 * rows), -1, dtype=torch.int64)
    of = torch.arange(rows * width).reshape(rows, width)
    for t in range(tiles):
        start = (t // (6 * h) * 6 + t % 6) * 32 * rows
        for half in range(LEFT_AND_RIGHT):
            first = start + half * 16 * rows
            at[t // 6 % h, first:first + 16 * rows] = of[:, 32 * t + 16 * half:32 * t + 16 * half + 16].reshape(-1)
    assert at.min() == 0 and at.unique().numel() == rows * width  # each number once
    return at


def to_pages(x: torch.Tensor) -> torch.Tensor:
    """parts [P, 1, rows, width] -> [P, 1, h, 384 * rows]"""
    p, _, rows, width = x.shape
    at = order(rows, width)
    return x.reshape(p, -1)[:, at.reshape(-1)].reshape(p, 1, *at.shape)


def from_pages(x: torch.Tensor, rows: int) -> torch.Tensor:
    """the way back"""
    p, _, h, numbers = x.shape
    assert numbers == 384 * rows, (tuple(x.shape), rows)
    at, y = order(rows, 384 * h).reshape(-1), torch.empty(p, rows * 384 * h, dtype=x.dtype)
    y[:, at] = x.reshape(p, -1)
    return y.reshape(p, 1, rows, 384 * h)
