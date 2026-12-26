# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The DSA's selection for all lanes in one program (kernels/select.rs), on the host: who does what, and what has to come
out. No ttnn here. The kernel works the same out on the device from the lanes' positions, so a trace runs at any depth.

A row's 2048 best positions come from its chunks of 2048 scores. Its cores are a binomial tree: core k gives its result to
k without k's lowest bit. The tree has two levels, blocks of 65,536 positions (32 chunks), each with `split` cores, then the
at most four blocks. Within a block a score and its place are one number of 32 bits, so equal scores have one order however
many cores there are. Blocks are merged by the score alone, so there the order comes from the merges: always the same ones for
a row, as their number follows from its own position."""

from __future__ import annotations

from dataclasses import dataclass

K, BLOCK, LANES = 2048, 32, 4  # scores in a chunk and in a result; chunks in a block; the most lanes
NONE, NEG_INF = 0xFFFFFFFF, 0xFF80


def chunks_of(position: int, most: int) -> int:
    """the chunks with a score of a row at this position. `most`: those that the score tensor has room for"""
    return min((position >> 11) + 1, most)


def blocks_of(chunks: int) -> int:
    return (chunks + BLOCK - 1) >> 5


def bits(n: int) -> int:
    """the smallest b with n <= 1 << b"""
    return (n - 1).bit_length()


@dataclass(frozen=True)
class Share:
    """A lane's cores: row r has cores base + (r << span) and on, 1 << span of them, each block 1 << split."""

    base: int
    span: int
    split: int


def deal(positions, rows: int, cores: int, most: int) -> list[Share]:
    """positions: of each lane's first row. Every block starts with a core per chunk, rounded up to a power of two. While that
    is too many cores, the lane whose cores have the fewest chunks after it gets half of them (the first one of equal lanes).
    Then the lanes with the most cores per row come first, so that every tree starts at a multiple of its size, and a core's
    partners in all trees that it can be in are the same ones. Only shifts and additions."""
    last = [chunks_of(p + rows - 1, most) for p in positions]
    largest = [min(c, BLOCK) for c in last]
    of_blocks = [bits(blocks_of(c)) for c in last]
    split = [bits(n) for n in largest]
    while sum(rows << b + s for b, s in zip(of_blocks, split)) > cores:
        after = lambda l: (largest[l] + (1 << split[l] - 1) - 1) >> split[l] - 1  # noqa: E731
        can = [l for l in range(len(last)) if split[l]]
        if not can:
            raise ValueError(f"{cores} cores for {rows} rows at {list(positions)}")
        split[min(can, key=after)] -= 1
    out, base = [None] * len(last), 0
    for l in sorted(range(len(last)), key=lambda l: -(of_blocks[l] + split[l])):
        out[l] = Share(base, of_blocks[l] + split[l], split[l])
        base += rows << out[l].span
    return out


@dataclass(frozen=True)
class Work:
    """What one core does: chunks first .. first + chunks - 1 of a row, of the last of which only `tail` scores are valid;
    then it merges `children` runs of its block, and if it is the block's first core, `others` results of other blocks."""

    lane: int
    row: int
    block: int
    place: int  # in the block
    first: int
    chunks: int
    tail: int
    children: int
    others: int

    @property
    def root(self) -> bool:
        """writes the row"""
        return self.block == 0 and self.place == 0


def _children(k: int, n: int) -> int:
    """those of k + 1, + 2, + 4 ... below k's lowest bit that are among n"""
    c = 0
    while not k >> c & 1 and k + (1 << c) < n:
        c += 1
    return c


def work(core: int, shares, positions, rows: int, most: int) -> Work | None:
    """None for a core that has nothing to do in this step"""
    for lane, s in enumerate(shares):
        i = core - s.base
        if not 0 <= i < rows << s.span:
            continue
        row, i = i >> s.span, i & (1 << s.span) - 1
        block, place = i >> s.split, i & (1 << s.split) - 1
        position = positions[lane] + row  # from here on only the row's own position counts
        chunks = chunks_of(position, most)
        blocks = blocks_of(chunks)
        if block >= blocks:
            return None
        n = min(chunks - block * BLOCK, BLOCK)
        if n <= 1 << s.split:  # a chunk each
            if place >= n:
                return None
            first, mine, active = place, 1, n
        else:
            each, more = n >> s.split, n & (1 << s.split) - 1
            first, mine, active = place * each + min(place, more), each + (place < more), 1 << s.split
        first += block * BLOCK
        tail = K if first + mine < chunks else min(position + 1 - (chunks - 1) * K, K)
        return Work(lane, row, block, place, first, mine, tail, _children(place, active),
                    _children(block, blocks) if place == 0 else 0)
    return None


def peers(core: int, cores: int) -> tuple[list[int], tuple[int, int] | None]:
    """(the cores that can send to this one, in the order of their turns; the one it sends to and its turn there): the same
    at every step, whatever the deal. In a step the first `Work.children` turns are runs of the same block, and for the first
    core of a block turns split .. split + `Work.others` - 1 are results of other blocks."""
    low = 0
    while core >> low & 1 == 0 and 1 << low < cores:
        low += 1
    senders = [core + (1 << i) for i in range(low) if core + (1 << i) < cores]
    return senders, None if core == 0 else (core & core - 1, low)


def stamp(p):
    """The low 16 bits of a score's word for a place p in its block (int or torch tensor): the chunk, then where Dst has it,
    counted down the columns. It decides between equal scores."""
    column = (p & 15) | (p >> 8 & 1) << 4
    row = (p >> 4 & 15) | (p >> 9 & 1) << 4
    return p >> 11 << 11 | column << 6 | (p >> 10 & 1) << 5 | row


def in_order(scores, position: int, by_position: bool = False):
    """The 2048 positions of one row, the best first, NONE after its valid ones. scores: bf16 bits, int16, at least as many as
    the row has. Up to 65,536 positions this is the only right answer. Above, equal scores of different blocks can come in
    another order, so `judge` has to compare. by_position: a wrong order, to show that a test would notice it."""
    import torch

    n = min(position + 1, len(scores))
    b = scores[:n].to(torch.int64) & 0xFFFF
    p = torch.arange(n)
    s = p if by_position else stamp(p & 0xFFFF)
    value = torch.where(b >> 15 == 1, -(b & 0x7FFF), b)
    # sign and magnitude, as the SFPU compares: with a negative score the larger stamp is the smaller number
    key = value << 20 | (torch.where(b >> 15 == 1, 0xFFFF - s, s) if not by_position else 0xFFFFF - s)
    # -0 comes after +0 and before the largest negative number
    key = torch.where(b == 0x8000, key - (1 << 19), key)
    top = key.topk(min(K, n)).indices
    top = torch.where(b[top] == NEG_INF, NONE, top)
    return torch.cat([top, torch.full((K - len(top),), NONE)])


def judge(got, scores, position: int) -> str | None:
    """What is wrong with a row's 2048 positions, or None. Up to 65,536 positions the order has to be `in_order`'s. Above: the
    same scores place by place, no position twice and none after the row's own. Which of several equal scores it has, and in
    what order, is then up to the merges of blocks; that it is always the same is another test."""
    import torch

    want = in_order(scores, position)
    if position < BLOCK * K:
        return None if torch.equal(got, want) else f"{int((got != want).sum())} places differ"
    valid = got != NONE
    if bool((valid != (want != NONE)).any()):
        return "other places are marked"
    g, w = got[valid], want[valid]
    if bool(((g < 0) | (g > position) | (g >= len(scores))).any()):
        return "a position after the row's own"
    if len(g.unique()) != len(g):
        return "a position twice"
    if bool((scores[g] != scores[w]).any()):
        return "other scores"
    return None


def pooled(ids, table):
    """positions -> rows of the KV pool. table: the lane's blocks of 2048 rows"""
    import torch

    t = table.to(torch.int64)
    return torch.where(ids == NONE, ids, t[(ids >> 11).clamp(max=len(t) - 1)] << 11 | ids & 2047)
