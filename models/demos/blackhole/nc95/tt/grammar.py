# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 grammar masks on the device (N53): a table of allowed-token sets in device DRAM and one index word per verify
row that names the row's set (tt/fused/logit_mask applies them to the logits).

The host owns the grammar: it knows, for the next step, the set of tokens the grammar allows at each verify row (vLLM's
bitmask rows, int32, LSB first, 1 = allowed), uploads a set only when the table does not hold it, and writes the index.
A set is keyed by its content, so requests and grammar states with equal sets share a slot. All slots are one tensor and the
index word is the slot's number, so a device program could write it as well.

Row values given to a step (`step(..., masks=)`):
  None     the row is not constrained: its logits are not touched (also used for a set that allows every token);
  mask     vocab / 32 int32 words;
  UNKNOWN  the host does not know the row's set: the row must not be reached. `cap` replaces the draft that leads to it
           by an id outside the vocabulary, which has weight 0: it is always rejected, and its residual (a point mass on
           no token) is the whole masked law of the row before.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np

NO_TOKEN = 0xFFFFFFFF  # a draft id no logit column has
INDEX_WORDS = 32
SLOTS = 512  # 8 MB per card at vocab 262144 (16 KB per slot per card); N53 recount: two lanes of the widest schema fit


class _Unknown:
    def __repr__(self):
        return "UNKNOWN"


UNKNOWN = _Unknown()


def as_words(mask, vocab: int) -> np.ndarray | None:
    """a mask row as contiguous int32 [vocab / 32], or None when it allows every token"""
    a = np.ascontiguousarray(np.asarray(mask)).reshape(-1)
    if a.dtype != np.int32:
        assert a.dtype.kind in "iu" and a.dtype.itemsize == 4, a.dtype
        a = a.view(np.int32)
    assert a.size * 32 == vocab, (a.size, vocab)
    return a if a[0] != -1 or not (a == -1).all() else None  # the first word alone settles nearly every set


def allows(mask, token: int) -> bool:
    """whether a row (None: not constrained) allows `token`"""
    if mask is None:
        return True
    return bool((int(np.asarray(mask).reshape(-1)[token >> 5]) >> (token & 31)) & 1)


def mask_logits(logits, mask):
    """a copy of the host logits [vocab] with the columns `mask` disallows at -inf"""
    import torch

    ban = np.unpackbits(np.ascontiguousarray(mask).view(np.uint8), bitorder="little") == 0
    return logits.reshape(-1).masked_fill(torch.from_numpy(ban), float("-inf"))


def cap(drafts, rows) -> list[int]:
    """the drafts the device compares, given the rows' sets (row j holds after j drafts): the draft leading to the first
    UNKNOWN row is replaced by NO_TOKEN, unless its own row already disallows it (weight 0: rejected anyway)"""
    rows, out = list(rows), [int(d) for d in drafts]
    assert len(rows) == len(out) + 1 and rows[0] is not UNKNOWN, (len(rows), len(out), rows[0])
    for j, d in enumerate(out):
        if not allows(rows[j], d):
            return out  # later rows are never reached
        if rows[j + 1] is UNKNOWN:
            out[j] = NO_TOKEN
            return out
    return out


def step_mask(d, rows, T: int) -> bool:
    """Before decoder d's sampled step of `T` verify rows: write the step's index; whether its units hold the mask
    program. One recording per key bucket serves masked and plain steps: with the table open every sampled step holds the
    program, and an index word 0 leaves its row's logits untouched (rows None or a row None / UNKNOWN: a cap is in the
    drafts). Without a table the step is the plain one and takes no set."""
    tab = d.m.mask_table
    rows = [None if r is UNKNOWN else r for r in (rows or [])]
    if tab is None:
        assert all(r is None for r in rows), "a masked step needs NC95Device.open_masks() before the first capture"
        return False
    if tab.sealed and T not in tab.warmed:
        raise RuntimeError(f"nc95: a masked step of {T} verify rows, the serving open warmed {sorted(tab.warmed)}")
    tab.set_rows(rows)
    return True


class SlotCache:
    """content-keyed LRU over `slots` slots (no device: `upload(slot, words)` writes one)"""

    def __init__(self, slots: int, upload):
        self.slots, self._upload = slots, upload
        self.of = OrderedDict()  # mask bytes -> slot, least recently used first
        self.free = list(range(slots - 1, -1, -1))
        self.stats = {"hits": 0, "uploads": 0, "evictions": 0}
        self._key = None  # the last row's bytes: they know their hash

    def _bytes(self, row) -> bytes:
        """row's key. Most rows equal the row before, also over steps: that one's object, because comparing 32 KB takes a
        tenth of hashing them"""
        k = row.tobytes()
        if k != self._key:
            self._key = k
        return self._key

    def assign(self, rows) -> list[int | None]:
        """the slot of every row (None: not constrained); a slot used by one of these rows is never evicted by another"""
        keys = [None if r is None else self._bytes(r) for r in rows]
        need = {k for k in keys if k is not None}
        if len(need) > self.slots:
            raise ValueError(f"{len(need)} grammar masks in one step, the device table has {self.slots} slots")
        for k in need:  # this step's sets become the most recently used: an eviction below never takes one
            if k in self.of:
                self.of.move_to_end(k)
        out = []
        for r, k in zip(rows, keys):
            if k is None:
                out.append(None)
                continue
            slot = self.of.get(k)
            if slot is None:
                if self.free:
                    slot = self.free.pop()
                else:
                    _, slot = self.of.popitem(last=False)
                    self.stats["evictions"] += 1
                try:
                    self._upload(slot, r)
                except BaseException:
                    self.free.append(slot)  # its content is not known
                    raise
                self.of[k] = slot
                self.stats["uploads"] += 1
            else:
                self.stats["hits"] += 1
            out.append(slot)
        return out


class MaskTable:
    """The device table and index of one NC95Device (`NC95Device.open_masks`): allocated before any trace capture."""

    def __init__(self, mesh, vocab: int, tp: int, slots: int = SLOTS):
        import ttnn

        from models.demos.blackhole.nc95.tt.fused import logit_mask
        from models.demos.blackhole.nc95.tt.fused.logit_mask import rust

        self.mesh, self.vocab, self.tp = mesh, vocab, tp
        self.words = vocab // tp // 32  # per card
        assert self.words % logit_mask.PAGE_WORDS == 0, (vocab, tp)
        self.pages = self.words // logit_mask.PAGE_WORDS
        self._map = ttnn.ShardTensorToMesh(mesh, dim=3) if tp > 1 else ttnn.ReplicateTensorToMesh(mesh)
        self._rep = ttnn.ReplicateTensorToMesh(mesh)
        z = np.zeros(vocab // 32, dtype=np.int32)
        self.none = rust.NONE  # the index word of a row that is not masked
        all_sets = self._host(np.zeros(slots * vocab // 32, dtype=np.int32), slots * self.pages)
        self.sets = ttnn.to_device(all_sets, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # set s is pages s * pages ..
        self.new = ttnn.to_device(self._host(z), mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)  # the one on its way there
        self.now = [self.none] * INDEX_WORDS
        self.idx = ttnn.to_device(self._host_index(self.now), mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        self.cache = SlotCache(slots, self._upload)
        self._rows = None  # the rows `now` stands for, if nobody can write into them (set_rows)
        self.warmed = set()  # row counts T whose program has run
        self._upload(0, z)  # the program that puts a set to its place exists from now on: an upload between recorded steps allocates nothing
        self.sealed = False  # a serving open warmed every row count it serves (serving.warm_masks): another is an error

    def _host(self, words: np.ndarray, pages: int | None = None):
        import torch
        import ttnn

        pages = pages or self.pages
        t = torch.from_numpy(np.array(words, dtype=np.int32)).view(self.tp, pages, -1).permute(1, 0, 2)
        return ttnn.from_torch(t.reshape(1, 1, pages, -1).contiguous(), dtype=ttnn.uint32,
                               layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=self._map)

    def _host_index(self, v):
        import ttnn

        from models.demos.blackhole.nc95.tt.fused.samp_ctl import words_tensor

        return ttnn.from_torch(words_tensor(v, INDEX_WORDS), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                               mesh_mapper=self._rep)

    def _upload(self, slot: int, words: np.ndarray):
        import ttnn

        from models.demos.blackhole.nc95.tt import fused as F
        from models.demos.blackhole.nc95.tt.fused.logit_mask import rust

        # One command queue: the steps before have read their sets when this writes, and the next one starts after it.
        ttnn.copy_host_to_device_tensor(self._host(words), self.new)
        F.run([self.new, self.sets], rust.store(self.new, self.sets, slot, self.pages))

    def set_rows(self, rows):
        """the sets of the next masked step's rows (None / mask words), lane-major; rows past them are not masked.
        The very objects of the last call, and read-only: their sets are in their slots (only this method changes the slots
        or the index) and the index names them, so there is nothing to do"""
        import ttnn

        given, last, self._rows = list(rows), self._rows, None  # None until the index is written: an upload may fail
        if last is not None and len(given) == len(last) and all(a is b for a, b in zip(given, last)):
            self.cache.stats["hits"] += sum(r is not None for r in given)
            self._rows = last
            return
        rows = [None if r is None else as_words(r, self.vocab) for r in given]
        assert len(rows) <= INDEX_WORDS, len(rows)
        v = [self.none if s is None else s for s in self.cache.assign(rows)]
        v += [self.none] * (INDEX_WORDS - len(v))
        if v != self.now:
            ttnn.copy_host_to_device_tensor(self._host_index(v), self.idx)
            self.now = v
        if all(r is None or isinstance(r, np.ndarray) and not r.flags.writeable for r in given):
            self._rows = given

    def apply(self, lg):
        """mask the logits fp32 [1, 1, T, V / tp] in place by the current index"""
        from models.demos.blackhole.nc95.tt.fused import logit_mask

        self.warmed.add(int(tuple(lg.shape)[-2]))
        return logit_mask.run(lg, self.idx, self.sets)

    def warm(self, T: int):
        """run the T-row program once on scratch logits (serving open), with row 0 masked"""
        import torch
        import ttnn

        lg = ttnn.from_torch(torch.zeros(1, 1, T, self.vocab), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                             device=self.mesh, mesh_mapper=self._map, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        one = np.zeros(self.vocab // 32, dtype=np.int32)
        one[0] = 1
        self.set_rows([one])
        self.apply(lg)
        self.set_rows([])
        ttnn.deallocate(lg)
