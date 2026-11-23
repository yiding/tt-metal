# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Paged QSA KV and index pools at batch 1 (M4 W16b; design [[2026-11-22 - q38fn m4 design]] §2, D9 = P).

Every QSA layer (and the MTP layer) owns, per device:

* a KV pool ``[1, 1, NB * bs, KV_ROW_WIDTH]`` BF16 ROW_MAJOR (block ``b`` = rows ``[b bs, (b + 1) bs)``),
* an index pool ``[NB, 1, bs / 4, 128]`` BF16 TILE (block ``b`` = its ``bs / 4`` compressed rows),

addressed by vLLM block ids through one page table per chain: int32 ROW_MAJOR ``[1, 1, 32, max_blocks]`` at a fixed
address (a trace input, rewritten in place between replays), row ``u`` = lane ``u`` (the B=1 chain fills every row
with its request's ids).  Block 0 is vLLM's null block: table entries past the request's blocks are 0, padding writes
land there, and the indexer reads a 0 entry as zero keys.  Logical token row ``t`` of the request is pool row
``table[t >> log2(bs)] * bs + (t & (bs - 1))``; logical compressed row ``c`` is index-pool row
``table[c >> log2(bs / 4)] * bs / 4 + (c & (bs / 4 - 1))``.

The logical cache the chain sees is the flat cache's: ``allocated_context`` token rows and ``allocated_compressed_blocks
+ 32`` compressed rows (the indexer's never-written window tile), so ``max_blocks * bs >= allocated_context + 128``
puts the window on entries that are always 0.

``QWEN38_QSA_PAGED`` selects the layout (``1`` paged, ``0`` the flat per-chain caches; default below);
``QWEN38_QSA_PAGE_SIZE`` the block size (default :data:`DEFAULT_PAGE_SIZE`).  The flat path stays until the lanes
(W14b) and the adapter's batch (W15) run on the pools.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

PAGED_ENV = "QWEN38_QSA_PAGED"
PAGE_SIZE_ENV = "QWEN38_QSA_PAGE_SIZE"
# the pool's block count incl. the null block (the vLLM adapter sets it to vLLM's num_blocks; unset: C / bs + 1)
POOL_PAGES_ENV = "QWEN38_QSA_POOL_PAGES"
# The default block size: W17's MambaSpec groups need one GDN layer's packed boundary state (1.70 MB at TP2, 3.41 MB at
# TP1) inside one attention block (2048 x 1088 B = 2.2 MB at TP2), so 2048 is the smallest size W17 can share; a large
# block keeps the table short (144 entries at 262k) and makes straddles rare.  Prefix hits round down to 2k tokens.
DEFAULT_PAGE_SIZE = 2048
PAGED_DEFAULT = True
MIN_PAGE_SIZE, MAX_PAGE_SIZE = 128, 4096
PAGE_TABLE_ROWS = 32
PAGE_TABLE_ALIGN = 16  # 16 int32 entries = one 64-byte DRAM word: every table row starts aligned
INDEX_WINDOW_ROWS = 128  # the indexer's window tile (32 compressed rows) past the last resident block
COMPRESS_RATIO = 4
MASKED_ID = 0xFFFFFFFF
NULL_BLOCK = 0


def page_shift(page_size: int) -> int:
    if isinstance(page_size, bool) or type(page_size) is not int:
        raise TypeError(f"page_size must be an int, got {page_size!r}")
    if not MIN_PAGE_SIZE <= page_size <= MAX_PAGE_SIZE or page_size & (page_size - 1):
        raise ValueError(f"page_size must be a power of two in [{MIN_PAGE_SIZE}, {MAX_PAGE_SIZE}], got {page_size}")
    return page_size.bit_length() - 1


def paged_table_width(allocated_context: int, page_size: int) -> int:
    """W = roundup16(ceil((C + 128) / bs)): W bs >= C + 128, so the indexer window falls on always-zero entries."""

    page_shift(page_size)
    blocks = -(-(allocated_context + INDEX_WINDOW_ROWS) // page_size)
    return -(-blocks // PAGE_TABLE_ALIGN) * PAGE_TABLE_ALIGN


@dataclass(frozen=True)
class Qwen38QSAPaging:
    """The pool geometry shared by every paged QSA layer of one chain.

    ``num_pages`` counts the pool's blocks including the null block 0; ``max_blocks`` is the table width;
    ``allocated_context`` the logical per-request cache (the flat cache's rows)."""

    page_size: int
    num_pages: int
    max_blocks: int
    allocated_context: int

    def __post_init__(self) -> None:
        for name in ("page_size", "num_pages", "max_blocks", "allocated_context"):
            value = getattr(self, name)
            if isinstance(value, bool) or type(value) is not int:
                raise TypeError(f"QSA paging {name} must be an int, got {value!r}")
        page_shift(self.page_size)
        if self.allocated_context <= 0 or self.allocated_context % 128:
            raise ValueError(f"allocated context {self.allocated_context} must be a multiple of 128")
        if self.max_blocks % PAGE_TABLE_ALIGN or self.max_blocks * self.page_size < (
            self.allocated_context + INDEX_WINDOW_ROWS
        ):
            raise ValueError(
                f"table width {self.max_blocks} (a multiple of {PAGE_TABLE_ALIGN}) x page size {self.page_size} must "
                f"cover the allocated context {self.allocated_context} plus the {INDEX_WINDOW_ROWS}-row index window"
            )
        if self.num_pages < 2:
            raise ValueError(f"a pool needs the null block and at least one more, got {self.num_pages} blocks")

    @property
    def shift(self) -> int:
        return self.page_size.bit_length() - 1

    @property
    def pool_rows(self) -> int:
        return self.num_pages * self.page_size

    @property
    def index_block_rows(self) -> int:
        return self.page_size // COMPRESS_RATIO

    @property
    def request_blocks(self) -> int:
        """Blocks one request can hold: the allocated context's."""

        return -(-self.allocated_context // self.page_size)

    def kv_pool_bytes(self, row_bytes: int) -> int:
        return self.pool_rows * row_bytes

    def index_pool_bytes(self) -> int:
        return self.num_pages * self.index_block_rows * 128 * 2


def paging_for(allocated_context: int, *, page_size: int = DEFAULT_PAGE_SIZE, num_pages: int | None = None):
    """The paging of a pool of ``num_pages`` blocks (default: one request's allocated context plus the null block)."""

    request_blocks = -(-allocated_context // page_size)
    return Qwen38QSAPaging(
        page_size=page_size,
        num_pages=request_blocks + 1 if num_pages is None else num_pages,
        max_blocks=paged_table_width(allocated_context, page_size),
        allocated_context=allocated_context,
    )


def paged_from_env() -> bool:
    value = os.environ.get(PAGED_ENV)
    if value is None or value == "":
        return PAGED_DEFAULT
    if value not in ("0", "1"):
        raise ValueError(f"{PAGED_ENV} must be 0 or 1, got {value!r}")
    return value == "1"


def page_size_from_env() -> int:
    value = os.environ.get(PAGE_SIZE_ENV)
    page_size = DEFAULT_PAGE_SIZE if value in (None, "") else int(value)
    page_shift(page_size)
    return page_size


def chain_paging_from_env(allocated_context: int, *, num_pages: int | None = None) -> Qwen38QSAPaging | None:
    """The chain's paging under the environment (None: the flat caches)."""

    if not paged_from_env():
        return None
    if num_pages is None and os.environ.get(POOL_PAGES_ENV, "") != "":
        num_pages = int(os.environ[POOL_PAGES_ENV])
    return paging_for(allocated_context, page_size=page_size_from_env(), num_pages=num_pages)


ZERO_FILL = 0xFFFFFFFF  # ``qsa_pages.ZERO_SOURCE``: a pair's source that zero-fills its destination


def rebind_passes(
    old_ids: Sequence[int], new_ids: Sequence[int], blocks: int, *, spares: Sequence[int] = ()
) -> list[list[tuple[int, int]]] | None:
    """M4 W29: the block copies that keep logical pages ``[0, blocks)`` when a request's ids change from ``old_ids``
    to ``new_ids``, as passes that each run as one ``copy_blocks`` call (no block of a pass is both read and
    written).  Any permutation: vLLM hands a continuation its freed blocks back in reverse order, so the moves form
    chains (run from their free end) and cycles (each broken through a temporary block: one of ``spares``, blocks
    the caller knows are free, else the null block, which nothing reads as data and which a last pass zero-fills
    again).  Every pass is a plain byte copy, so the moved blocks are bit-identical.  None when a page cannot be
    moved (the old ids lack it, a null block among the pages, or repeated ids)."""

    if blocks > len(old_ids) or blocks > len(new_ids):
        return None
    old = [int(b) for b in old_ids[:blocks]]
    new = [int(b) for b in new_ids[:blocks]]
    if NULL_BLOCK in old or NULL_BLOCK in new or len(set(old)) != blocks or len(set(new)) != blocks:
        return None
    pending = {dst: src for src, dst in zip(old, new) if src != dst}  # dst <- src (sources distinct, dsts distinct)
    involved = set(pending) | set(pending.values())
    temps = [b for b in dict.fromkeys(int(b) for b in spares) if b != NULL_BLOCK and b not in involved]
    temps.append(NULL_BLOCK)
    used_null = False
    passes: list[list[tuple[int, int]]] = []
    while pending:
        sources = set(pending.values())
        moves = [(src, dst) for dst, src in pending.items() if dst not in sources]  # nothing left to read there
        for _, dst in moves:
            del pending[dst]
        if not moves:
            # only cycles remain: one block of each (as many cycles as there are free temporaries) moves aside
            free = [t for t in temps if t not in sources]
            nexts = {src: dst for dst, src in pending.items()}
            seen: set[int] = set()
            for start in list(nexts):
                if start in seen or not free:
                    continue
                node = start
                while node not in seen:
                    seen.add(node)
                    node = nexts[node]
                temp = free.pop(0)
                used_null |= temp == NULL_BLOCK
                moves.append((start, temp))  # block ``start`` waits in ``temp`` for the pair that reads it,
                pending[nexts[start]] = temp  # so the pair that writes ``start`` is free to run next pass
        passes.append(moves)
    if used_null:
        passes.append([(ZERO_FILL, NULL_BLOCK)])
    return passes


def chain_block_ids(paging: Qwen38QSAPaging, blocks: int | None = None) -> list[int]:
    """The block ids a chain-owned pool (no vLLM: tools, benches, the chat server) gives its one request: logical page
    j -> block ``num_pages - 1 - j``, a reversed order so the translation is never the identity."""

    blocks = paging.request_blocks if blocks is None else blocks
    if blocks > paging.num_pages - 1:
        raise ValueError(f"{blocks} blocks requested from a pool of {paging.num_pages - 1} usable blocks")
    return [paging.num_pages - 1 - j for j in range(blocks)]


def page_table_host(paging: Qwen38QSAPaging, block_ids: Sequence[int], rows: int = PAGE_TABLE_ROWS) -> torch.Tensor:
    """The int32 ``[1, 1, 32, max_blocks]`` image of one request's ids in every row (the rest 0 = null)."""

    ids = [int(b) for b in block_ids]
    if len(ids) > paging.max_blocks:
        raise ValueError(f"the page table holds {paging.max_blocks} blocks, got {len(ids)}")
    if any(not 0 <= b < paging.num_pages for b in ids):
        raise ValueError(f"block ids must be in [0, {paging.num_pages}), got {ids}")
    host = torch.zeros(1, 1, rows, paging.max_blocks, dtype=torch.int32)
    if ids:
        host[0, 0, :, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
    return host


def physical_row(page_row: Sequence[int], logical: int, page_size: int) -> int:
    shift = page_shift(page_size)
    return int(page_row[logical >> shift]) * page_size + (logical & (page_size - 1))


def physical_rows_host(logical: torch.Tensor, page_row: Sequence[int], page_size: int) -> torch.Tensor:
    """Pool rows of the logical token rows ``logical`` (int64 tensor) through one table row."""

    shift = page_shift(page_size)
    table = torch.tensor(list(page_row) + [0], dtype=torch.int64)
    pages = (logical >> shift).clamp(max=len(table) - 1)
    return table[pages] * page_size + (logical & (page_size - 1))


def translate_ids_host(values: torch.Tensor, page_row: Sequence[int], page_size: int) -> torch.Tensor:
    """The selection rows' translation on the host: every id other than 0xFFFFFFFF through ``page_row``."""

    as_u = values.to(torch.int64) & 0xFFFFFFFF
    masked = as_u == MASKED_ID
    safe = torch.where(masked, torch.zeros_like(as_u), as_u)
    out = physical_rows_host(safe, page_row, page_size)
    return torch.where(masked, as_u, out)


@dataclass(frozen=True)
class Qwen38QSAPagedPools:
    """One layer's pools: ``kv`` ``[1, 1, NB bs, KV_ROW_WIDTH]`` BF16 ROW_MAJOR (pair-grouped placement) and ``index``
    ``[NB, 1, bs / 4, 128]`` BF16 TILE (replicated), zero-initialised.  Owned by whoever allocated them (the chain
    session or the vLLM adapter), never released with a QSA state."""

    kv: Any
    index: Any

    def deallocate(self) -> None:
        import ttnn

        for tensor in (self.kv, self.index):
            if tensor is not None and tensor.is_allocated():
                ttnn.deallocate(tensor)


@dataclass
class Qwen38QSAPageTable:
    """The chain's one page table: the device tensor (fixed address: a trace input) and its host mirror.

    :meth:`write` rewrites it in place between replays (outside any trace), and only when the ids change."""

    paging: Qwen38QSAPaging
    tensor: Any
    block_ids: tuple[int, ...] = ()
    writes: int = field(default=0, compare=False)

    @classmethod
    def allocate(cls, mesh_device, paging: Qwen38QSAPaging) -> "Qwen38QSAPageTable":
        import ttnn

        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import replicate_tensor_2d_mesh_mapper

        tensor = ttnn.from_torch(
            page_table_host(paging, ()),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
        )
        return cls(paging, tensor)

    def write(self, block_ids: Sequence[int], *, force: bool = False) -> bool:
        """Host upload, in place, of the request's ids into every row; returns whether anything was written."""

        import ttnn

        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import replicate_tensor_2d_mesh_mapper

        ids = tuple(int(b) for b in block_ids)
        if ids == self.block_ids and not force:
            return False
        host = page_table_host(self.paging, ids)
        mesh = self.tensor.device()
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                host, dtype=ttnn.int32, layout=ttnn.ROW_MAJOR_LAYOUT, mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh)
            ),
            self.tensor,
        )
        self.block_ids = ids
        self.writes += 1
        return True

    @property
    def page_row(self) -> list[int]:
        """The host mirror of the request's row: its ids, then the null block to the table width."""

        return list(self.block_ids) + [NULL_BLOCK] * (self.paging.max_blocks - len(self.block_ids))

    def physical_row(self, logical: int) -> int:
        return physical_row(self.page_row, logical, self.paging.page_size)

    def covers(self, rows: int) -> bool:
        """Whether the written ids hold logical rows ``[0, rows)``."""

        return len(self.block_ids) * self.paging.page_size >= rows

    def deallocate(self) -> None:
        import ttnn

        if self.tensor is not None and self.tensor.is_allocated():
            ttnn.deallocate(self.tensor)


def lane_table_host(paging: Qwen38QSAPaging, lane_ids: Sequence[Sequence[int]], rows: int = PAGE_TABLE_ROWS) -> torch.Tensor:
    """The int32 ``[1, 1, 32, max_blocks]`` image of the lanes' ids: row u = lane u's ids (a lane with no ids, and every
    row past the lanes, all 0 = the null block)."""

    if len(lane_ids) > rows:
        raise ValueError(f"the page table has {rows} rows, got {len(lane_ids)} lanes")
    host = torch.zeros(1, 1, rows, paging.max_blocks, dtype=torch.int32)
    for lane, block_ids in enumerate(lane_ids):
        ids = [int(b) for b in block_ids]
        if len(ids) > paging.max_blocks:
            raise ValueError(f"lane {lane}: the page table holds {paging.max_blocks} blocks, got {len(ids)}")
        if any(not 0 <= b < paging.num_pages for b in ids):
            raise ValueError(f"lane {lane}: block ids must be in [0, {paging.num_pages}), got {ids}")
        if ids:
            host[0, 0, lane, : len(ids)] = torch.tensor(ids, dtype=torch.int32)
    return host


@dataclass
class Qwen38QSALaneTable:
    """The batched lanes' page table (M4 W14b): the same ``[1, 1, 32, max_blocks]`` int32 geometry as the chain's
    table, a separate fixed-address tensor (a lane trace input) with row u = lane u's request ids, lane-local logical
    rows (no lane offset), and inactive lanes on the null block.  The lanes and the B=1 chain read the same pools
    through their own tables, so a conversation the chain prefilled moves into a lane by a table write alone.

    :meth:`write` uploads the whole table in place between replays (outside any trace), only when a row changed."""

    paging: Qwen38QSAPaging
    lanes: int
    tensor: Any
    rows: list[tuple[int, ...]] = field(default_factory=list)
    writes: int = field(default=0, compare=False)
    _dirty: bool = field(default=True, compare=False)

    @classmethod
    def allocate(cls, mesh_device, paging: Qwen38QSAPaging, lanes: int) -> "Qwen38QSALaneTable":
        import ttnn

        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import replicate_tensor_2d_mesh_mapper

        if isinstance(lanes, bool) or type(lanes) is not int or not 1 <= lanes <= PAGE_TABLE_ROWS:
            raise ValueError(f"a lane table holds 1..{PAGE_TABLE_ROWS} lanes, got {lanes!r}")
        tensor = ttnn.from_torch(
            lane_table_host(paging, ()),
            dtype=ttnn.int32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh_device,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh_device),
        )
        return cls(paging, lanes, tensor, [()] * lanes)

    def set_row(self, lane: int, block_ids: Sequence[int]) -> bool:
        """Lane ``lane``'s ids in the host mirror (validated); returns whether they changed.  :meth:`flush` uploads."""

        if isinstance(lane, bool) or type(lane) is not int or not 0 <= lane < self.lanes:
            raise ValueError(f"lane must be an int in [0, {self.lanes}), got {lane!r}")
        ids = tuple(int(b) for b in block_ids)
        lane_table_host(self.paging, [ids])  # validates the ids
        if ids == self.rows[lane]:
            return False
        self.rows[lane] = ids
        self._dirty = True
        return True

    def flush(self, *, force: bool = False) -> bool:
        """Upload the mirror (in place) when a row changed since the last upload; returns whether it wrote."""

        import ttnn

        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import replicate_tensor_2d_mesh_mapper

        if not (self._dirty or force):
            return False
        mesh = self.tensor.device()
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                lane_table_host(self.paging, self.rows),
                dtype=ttnn.int32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
            ),
            self.tensor,
        )
        self._dirty = False
        self.writes += 1
        return True

    def write(self, lane: int, block_ids: Sequence[int]) -> bool:
        """:meth:`set_row` then :meth:`flush`."""

        self.set_row(lane, block_ids)
        return self.flush()

    def page_row(self, lane: int) -> list[int]:
        ids = list(self.rows[lane])
        return ids + [NULL_BLOCK] * (self.paging.max_blocks - len(ids))

    def deallocate(self) -> None:
        import ttnn

        if self.tensor is not None and self.tensor.is_allocated():
            ttnn.deallocate(self.tensor)


class Qwen38QSABlockAllocator:
    """Chain-owned block ids for several conversations in one pool (tools and benches without vLLM): blocks ``[1,
    num_pages)`` (0 is the null block), handed out lowest first; :meth:`fork` shares a conversation's full blocks below
    a row and copies the blocks that a second continuation would rewrite (vLLM's prefix sharing, by hand)."""

    def __init__(self, paging: Qwen38QSAPaging) -> None:
        self.paging = paging
        self.free = list(range(1, paging.num_pages))

    def blocks_for(self, rows: int) -> int:
        return -(-int(rows) // self.paging.page_size)

    def claim(self, rows: int) -> list[int]:
        """Fresh blocks holding logical rows ``[0, rows)``."""

        count = self.blocks_for(rows)
        if count > len(self.free):
            raise RuntimeError(f"{count} blocks for {rows} rows, {len(self.free)} free of {self.paging.num_pages - 1}")
        if count > self.paging.max_blocks:
            raise ValueError(f"{rows} rows need {count} blocks, the table holds {self.paging.max_blocks}")
        ids, self.free = self.free[:count], self.free[count:]
        return ids

    def release(self, block_ids: Sequence[int], *, shared: Sequence[int] = ()) -> None:
        keep = {int(b) for b in shared}
        self.free = sorted(set(self.free) | {int(b) for b in block_ids if int(b) not in keep and int(b) != NULL_BLOCK})

    def fork_plan(self, block_ids: Sequence[int], keep_rows: int, rows: int) -> tuple[list[int], list[tuple[int, int]]]:
        """A continuation of the conversation in ``block_ids`` that rewrites nothing below ``keep_rows``: the same
        blocks for the pages entirely below ``keep_rows``, fresh blocks after, and the copies ``(old, new)`` of every
        page from ``keep_rows`` on that the old ids hold.  Returns ``(new_ids, copies)`` for logical rows ``[0,
        rows)``."""

        shared = min(int(keep_rows) // self.paging.page_size, len(block_ids))
        total = self.blocks_for(rows)
        if total < shared:
            raise ValueError(f"{rows} rows hold fewer pages than the {shared} shared")
        fresh = self.claim((total - shared) * self.paging.page_size)
        new_ids = [int(b) for b in block_ids[:shared]] + fresh
        copies = [(int(block_ids[j]), new_ids[j]) for j in range(shared, min(total, len(block_ids)))]
        return new_ids, copies


@dataclass(frozen=True)
class Qwen38QSAPagedBinding:
    """What a paged generic QSA state holds instead of its own caches: the chain's paging and page table, and the
    layer's pools (the state's ``packed_kv_cache`` / ``compressed_index_cache`` are these pools)."""

    paging: Qwen38QSAPaging
    page_table: Qwen38QSAPageTable
    pools: Qwen38QSAPagedPools


@dataclass
class Qwen38QSAPagedChain:
    """One chain's paged QSA caches: the paging, the page table and every QSA layer's pools (the backbone's and the MTP
    layer's), allocated on first :meth:`binding` per QSA module.  Owned by the chain session or the vLLM adapter;
    the layers' generic states only borrow it, so a state release never frees a pool."""

    paging: Qwen38QSAPaging
    page_table: Qwen38QSAPageTable
    pools: dict[int, tuple[Any, Qwen38QSAPagedPools]] = field(default_factory=dict)

    @classmethod
    def allocate(cls, mesh_device, paging: Qwen38QSAPaging) -> "Qwen38QSAPagedChain":
        return cls(paging, Qwen38QSAPageTable.allocate(mesh_device, paging))

    def binding(self, qsa_module) -> Qwen38QSAPagedBinding:
        """The binding of one QSA module (``allocate_paged_pools`` on first use; keyed by the module object)."""

        key = id(qsa_module)
        if key not in self.pools:
            self.pools[key] = (qsa_module, qsa_module.allocate_paged_pools(self.paging))
        module, pools = self.pools[key]
        if module is not qsa_module:
            raise RuntimeError("a paged chain's pool key was reused by another module")
        return Qwen38QSAPagedBinding(self.paging, self.page_table, pools)

    def write(self, block_ids: Sequence[int], *, force: bool = False) -> bool:
        return self.page_table.write(block_ids, force=force)

    def copy_blocks(self, pairs: Sequence[tuple[int, int]]) -> None:
        """Every layer's pools: block ``dst`` <- block ``src`` for each pair (KV and index; eager, outside traces)."""

        if not pairs:
            return
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages

        for _, pools in self.pools.values():
            qsa_pages.copy_blocks(pools.kv, pools.index, list(pairs), page_size=self.paging.page_size)

    def copy_passes(self, passes: Sequence[Sequence[tuple[int, int]]]) -> None:
        """:func:`rebind_passes`' passes in order, each one :meth:`copy_blocks` (M4 W29)."""

        for pairs in passes:
            self.copy_blocks(pairs)

    def warm_copies(self) -> None:
        """Compile the pools' block copy before the traces are captured (vLLM's resident rebind runs it at serve time,
        when program cache misses are forbidden): a zero fill of the null block, which nothing reads as data.  The
        copy's runtime arguments (pair list, count) are padded to one program per pool layout, so this one launch per
        pool serves every later copy and zero fill."""

        self.copy_blocks([(ZERO_FILL, NULL_BLOCK)])

    def write_chain_ids(self) -> bool:
        """The chain-owned table (no vLLM): every block of the allocated context, :func:`chain_block_ids`."""

        return self.write(chain_block_ids(self.paging))

    def dram_bytes_per_device(self) -> dict[str, int]:
        """Per device: the pools' bytes (the KV pool's tensor shape is the per-device shard's: pair-grouped)."""

        kv = index = 0
        for _, pools in self.pools.values():
            kv += self.paging.kv_pool_bytes(int(pools.kv.shape[3]) * 2)
            index += self.paging.index_pool_bytes()
        return {"layers": len(self.pools), "kv": kv, "index": index, "total": kv + index}

    def deallocate(self) -> None:
        for _, pools in self.pools.values():
            pools.deallocate()
        self.pools.clear()
        self.page_table.deallocate()



def derive_kwargs(chain: Qwen38QSAPagedChain | None) -> dict:
    """The ``page_table`` / ``page_size`` keywords of the shared per-step derivations (empty for the flat caches)."""

    if chain is None:
        return {}
    return {"page_table": chain.page_table.tensor, "page_size": chain.paging.page_size}


def handoff_table(chain: Qwen38QSAPagedChain | None):
    """The hand-off inputs' host mirror (``Qwen38TTNNQSAHandoffInputs.allocate(mesh, page_table=...)``)."""

    return None if chain is None else chain.page_table
