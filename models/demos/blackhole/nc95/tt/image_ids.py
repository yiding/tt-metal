# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Images inside a token list (note `2026-12-29 - nc95 images in the server`). Host only, no ttnn.

The tokenizer writes the same id, [IMG] = 10, at every place that an image fills. Inside this port such a place gets an
id of its own instead:

    bit 62 | number of the image (48 bits) | place in the image (14 bits)

so whatever compares or hashes tokens (prefix keys, a lane's history, chunks, joined prompts) tells images apart
without a rule of its own, and NC95Device.embed finds the image's row by the id. Ids of text are below 2^32.

The number is a running one, given to an image's digest (its pixels, shape and dtype; never shortened) at first sight
(ImageNumbers). Two images can't share one. Nothing outside the process sees it. An image that the bounded table dropped
gets a new number: its cached prefixes are missed, a wrong one is never taken."""

from __future__ import annotations

import contextlib
import hashlib
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np
import torch

PLACE_BITS = 14
MAX_PLACES = 1 << PLACE_BITS
NUMBER_BITS = 48
IMAGE_BIT = 1 << 62
IMAGE_END = 1 << 63  # an image id is in [IMAGE_BIT, IMAGE_END)
TEXT_END = 1 << 32
MAX_NUMBERS = 1 << 16  # images the table remembers (about 10 MB)


class ImageRowsError(RuntimeError):
    """An image's rows can't be had: the encoder failed, a place has no image, or the rows don't match the places."""


def id_array(tokens) -> tuple[np.ndarray, bool]:
    """(the ids as "<u4", or as "<i8" when one is an image's; whether one is). An id that is neither is refused:
    numpy would cut it to 32 bits, silently for an array, and two prompts would look the same."""
    a = np.asarray(tokens)
    if a.size == 0:
        return np.zeros(0, dtype="<u4"), False
    if a.dtype.kind not in "iu":
        raise ValueError(f"token ids must be integers that fit 64 bits, got {a.dtype}")
    lo, hi = int(a.min()), int(a.max())
    if lo >= 0 and hi < TEXT_END:
        return a.astype("<u4", copy=False), False
    if lo < 0 or hi >= IMAGE_END or bool(((a >= TEXT_END) & (a < IMAGE_BIT)).any()):
        raise ValueError(f"token ids from {lo} to {hi}: neither text (below 2^32) nor a place of an image")
    return a.astype("<i8", copy=False), True


def image_digest(image: torch.Tensor) -> bytes:
    """32 bytes over the pixels, the shape and the dtype. BLAKE3 (in vLLM's environments; 2.7 ms for the largest image
    on one thread), else SHA-256 (12.5 ms)."""
    try:
        from blake3 import blake3 as new
    except ImportError:
        new = hashlib.sha256
    x = image.detach().cpu().contiguous()
    h = new(f"{x.dtype} {tuple(x.shape)}\n".encode())
    h.update(memoryview(x.reshape(-1).view(torch.uint8).numpy()))
    return h.digest()


class ImageNumbers:
    """digest -> running number"""

    def __init__(self, limit: int = MAX_NUMBERS):
        self.limit, self.next = int(limit), 1
        self.table: OrderedDict[bytes, int] = OrderedDict()

    def number(self, digest: bytes) -> int:
        n = self.table.get(digest)
        if n is None:
            n, self.next = self.next, self.next + 1
            if n >> NUMBER_BITS:
                raise ImageRowsError("no image numbers left")
            self.table[digest] = n
            while len(self.table) > self.limit:
                self.table.popitem(last=False)
        else:
            self.table.move_to_end(digest)
        return n


def place_ids(number: int, places: int) -> list[int]:
    if not 0 < places <= MAX_PLACES or not 0 < number < 1 << NUMBER_BITS:
        raise ValueError(f"image {number} with {places} places")
    base = IMAGE_BIT | (number << PLACE_BITS)
    return list(range(base, base + places))


@dataclass
class PromptImage:
    """One image of a prompt. positions: where its places are in the token list, in order. encode() -> [places, D]."""

    number: int
    digest: bytes
    positions: Sequence[int]
    encode: Callable[[], torch.Tensor]
    rows: torch.Tensor | None = None

    def load(self) -> None:
        if self.rows is not None:
            return
        try:
            x = self.encode()
        except Exception as e:  # noqa: BLE001 (told apart from a failed pass: never retried cold)
            raise ImageRowsError(f"an image of {len(self.positions)} places can't be encoded: {type(e).__name__}: {e}") from e
        if x.dim() != 2 or x.shape[0] != len(self.positions):
            raise ImageRowsError(f"the encoder gave {tuple(x.shape)} for an image of {len(self.positions)} places")
        self.rows = x


@dataclass
class PromptImages:
    """A prompt's images, in order; kept by whoever holds the prompt, with the rows made so far."""

    images: list[PromptImage] = field(default_factory=list)

    def ready(self, start: int, stop: int | None = None) -> int:
        """Make the rows that a prefill of [start, stop) reads (stop None: to the end), before the cards are touched.
        The drafter reads one token further than the target: up to `stop` itself, and at `start` for its row start - 1.
        Images that end before `start` are in the cached prefix and aren't encoded. A picture that is in the prompt more than
        once is made once. Returns how many were made."""
        n = 0
        for im in self.images:
            if im.rows is None and im.positions[-1] >= start and (stop is None or im.positions[0] <= stop):
                im.load()
                n += 1
                for same in self.images:
                    if same.number == im.number:
                        same.rows = im.rows
        return n


class ImageRows:
    """The images of the prompts whose passes run now (NC95Device.images): where embed() takes an image's rows from."""

    def __init__(self):
        self.live: dict[int, list[PromptImage]] = {}  # by number: a picture can be in one prompt twice, or in two prompts
        self.late = 0  # images made in the middle of a pass; 0 unless a caller forgot PromptImages.ready

    @contextlib.contextmanager
    def using(self, *prompts: PromptImages | None):
        before = self.live
        live = {n: list(ims) for n, ims in before.items()}
        for p in prompts:
            for im in p.images if p is not None else ():
                have = live.setdefault(im.number, [])
                if have and have[0].digest != im.digest:
                    raise ImageRowsError(f"image number {im.number} stands for two images")
                have.append(im)
        self.live = live
        try:
            yield self
        finally:
            self.live = before

    def rows(self, ids: torch.Tensor) -> torch.Tensor:
        """[n] image ids -> fp32 [n, D]"""
        numbers, places = (ids - IMAGE_BIT) >> PLACE_BITS, ids & (MAX_PLACES - 1)
        out = None
        for n in torch.unique(numbers).tolist():
            same = self.live.get(n)
            if not same:
                raise ImageRowsError(f"the prompt has a place of image {n}, which isn't there")
            im = next((x for x in same if x.rows is not None), same[0])  # whichever ready() has made
            if im.rows is None:
                self.late += 1
                im.load()
            at = numbers == n
            p = places[at]
            if int(p.max()) >= im.rows.shape[0]:
                raise ImageRowsError(f"place {int(p.max())} of an image with {im.rows.shape[0]}")
            if out is None:
                out = torch.empty((ids.numel(), im.rows.shape[1]), dtype=torch.float32)
            out[at] = im.rows[p].float()
        return out


def embed_rows(table: torch.Tensor, tokens, images: ImageRows | None) -> torch.Tensor:
    """fp32 [n, D]: the table's rows, and at an image's places the image's"""
    t = torch.as_tensor(tokens, dtype=torch.long).reshape(-1)
    at = t >= IMAGE_BIT
    if not bool(at.any()):
        return table[t].float()
    if images is None:
        raise ImageRowsError("the prompt has places of an image, but this model was given none")
    x = table[t.masked_fill(at, 0)].float()
    x[at] = images.rows(t[at])
    return x
