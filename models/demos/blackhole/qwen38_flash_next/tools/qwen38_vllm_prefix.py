# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""vLLM prefix caching for the Qwen3.8 adapter (M4 W17b): the GDN state as vLLM ``MambaSpec`` blocks, mode ``align``.

Off by default (``QWEN38_VLLM_PREFIX_CACHING=1`` turns it on): without it the adapter declares no KV spec, so vLLM keeps
its single attention spec, the pool, the schedule and every token exactly as before.

**Declaration** (:func:`kv_cache_spec`).  The 12 QSA layers are one attention group (``FullAttentionSpec`` whose page is
the paged QSA pool's block: KV rows plus index rows, ``head_size`` 272 at TP2 / 528 at TP1 for one bf16 "head" pair);
the 36 GDN layers are three ``MambaSpec`` groups of 12 whose page is padded to the attention page, so a block id means
the same bytes in every group (vLLM's layer-slot overlay): GDN layer ``l`` at position ``j`` of its group stores its
state in the KV pool of the ``j``-th QSA layer, at its group's block id.  The ``MambaSpec`` block size is the attention
block size (2048 recommended), with ``num_speculative_blocks`` = the launch's MTP depth and one prefill checkpoint
block aligned to the block size.

**What a state block holds** (:func:`plan_state_layout`).  Per GDN layer: the fp32 recurrent state (raw) and row 0 of
its four conv ring slots (packed into one scratch tile).  The rest of a restore point's fixed-size state -- the PLE
conv rows (layer 1), every QSA layer's KV staging tile and raw-key ring (the MTP layer's too) -- is placed first-fit
in the spare rows of the GDN layers' slots; the last row of the first slot of each group is a header (magic, position,
token checksum, valid) checked before a restore.  The KV pool part of a block holds it; the index part is unused.

**When it moves** (:class:`Qwen38PrefixStore`).  The live state stays resident: the decode traces are unchanged and
no step copies state unless vLLM asks for a block that a later request may read -- a prefill checkpoint (the state
after ``p`` prompt tokens, written by splitting the prefill at ``p``) or the end of an intermediate prefill chunk.  A
prefill from a prefix-cache hit at ``h`` restores the state from vLLM's start blocks unless the resident state already
covers the prompt to ``h``.  Each piece of a split prefill runs exactly the passes the unsplit prompt runs
(``streamed_prefill.plan_passes(window=)``), so the tokens are the ones prefix caching off produces; a checkpoint that
falls inside a pass of the prompt's plan (or that the resident state has already passed) is written with an invalid
header, and a later hit on it prefills from position 0.
"""

from __future__ import annotations

import logging
import os
import re
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

logger = logging.getLogger("vllm.qwen38_flash_next")

PREFIX_CACHING_VARIABLE = "QWEN38_VLLM_PREFIX_CACHING"
HEADER_MAGIC = 0x51333850  # "Q38P"
HEADER_VERSION = 1
HEADER_WORDS = 8  # magic, version, position, checksum, valid, group, groups, reserved
CONV_SLOTS = 4  # gdn.CONV_KERNEL_SIZE
INDEX_BYTES_PER_TOKEN = 64  # the QSA index pool: bs / 4 rows of 128 bf16 per block
_LAYER_INDEX = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


class Qwen38PrefixCacheError(ValueError):
    """A prefix-caching launch or step the adapter cannot serve."""


def prefix_caching_from_env(environ: Mapping[str, str] | None = None) -> bool:
    """``QWEN38_VLLM_PREFIX_CACHING`` (default 0): declare the GDN state to vLLM and serve prefix-cache hits."""

    value = (os.environ if environ is None else environ).get(PREFIX_CACHING_VARIABLE, "0").strip().lower()
    if value in ("1", "true", "yes", "on"):
        return True
    if value in ("", "0", "false", "no", "off"):
        return False
    raise Qwen38PrefixCacheError(f"{PREFIX_CACHING_VARIABLE}={value!r}: expected 0 or 1")


def layer_index(name: str) -> int:
    """The decoder layer index in a vLLM layer name (``model.layers.<i>.<module>``)."""

    match = _LAYER_INDEX.search(name)
    if match is None:
        raise Qwen38PrefixCacheError(f"layer name {name!r} carries no layers.<index>")
    return int(match.group(1))


# ------------------------------------------------------------------------------------------------------ declaration


def attention_bytes_per_token(tp_size: int | None = None) -> int:
    """One QSA layer's paged pool bytes per token on one device: the packed KV row and the index rows."""

    from models.demos.blackhole.qwen38_flash_next.ttnn import qsa

    if tp_size is not None:
        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

        if tp_size != TP_SIZE:
            raise Qwen38PrefixCacheError(f"the build's TP is {TP_SIZE}, asked {tp_size}")
    return qsa.KV_ROW_WIDTH * 2 + INDEX_BYTES_PER_TOKEN


def gdn_state_shapes() -> tuple[tuple[tuple[int, ...], ...], tuple[Any, ...]]:
    """One GDN layer's state on one device as ``MambaSpec`` shapes and dtypes: the fp32 recurrent state and the bf16
    conv history (the packed block form; the block's spare rows carry the shared extras)."""

    import torch

    from models.demos.blackhole.qwen38_flash_next.ttnn import gdn

    return (
        ((gdn.VALUE_HEADS_PER_DEVICE, gdn.HEAD_DIM, gdn.HEAD_DIM), (gdn.CONV_KERNEL_SIZE, gdn.QKV_WIDTH_PER_DEVICE)),
        (torch.float32, torch.bfloat16),
    )


def speculative_depth(vllm_config: Any) -> int:
    speculative = getattr(vllm_config, "speculative_config", None)
    return 0 if speculative is None else int(speculative.num_speculative_tokens)


def kv_cache_spec(vllm_config: Any, *, layer_types: Sequence[str]) -> dict[str, Any] | None:
    """The per-layer specs of a prefix-caching launch (module docstring), else None (vLLM's single attention spec).

    Declared only when ``QWEN38_VLLM_PREFIX_CACHING`` is on and vLLM resolved mamba cache mode ``align`` (prefix caching
    on); the plugin's platform then keeps chunked prefill and prefix caching on for this model."""

    if not prefix_caching_from_env():
        return None
    cache_config = vllm_config.cache_config
    if not getattr(cache_config, "enable_prefix_caching", False):
        return None
    mode = getattr(cache_config, "mamba_cache_mode", None)
    if mode != "align":
        raise Qwen38PrefixCacheError(f"prefix caching needs mamba cache mode 'align', vLLM resolved {mode!r}")
    import torch
    from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec

    block_size = int(cache_config.block_size)
    per_token = attention_bytes_per_token()
    if per_token % 4:
        raise Qwen38PrefixCacheError(f"{per_token} pool bytes per token is not a whole bf16 K/V head pair")
    attention = FullAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=per_token // 4, dtype=torch.bfloat16)
    shapes, dtypes = gdn_state_shapes()
    mamba_kwargs = dict(
        shapes=shapes,
        dtypes=dtypes,
        block_size=block_size,
        page_size_padded=attention.page_size_bytes,
        mamba_cache_mode="align",
        num_speculative_blocks=speculative_depth(vllm_config),
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=block_size,
    )
    try:
        from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum

        mamba_kwargs["mamba_type"] = getattr(MambaAttentionBackendEnum, "GDN_ATTN", MambaAttentionBackendEnum.MAMBA2)
    except ImportError:  # pragma: no cover - older vLLM
        pass
    gdn = MambaSpec(**mamba_kwargs)
    if gdn.state_content_size_bytes > attention.page_size_bytes:
        raise Qwen38PrefixCacheError(
            f"--block-size {block_size}: a GDN state of {gdn.state_content_size_bytes} bytes does not fit the "
            f"{attention.page_size_bytes}-byte block (launch with --block-size 2048)"
        )
    specs: dict[str, Any] = {}
    for index, layer_type in enumerate(layer_types):
        if layer_type == "full_attention":
            specs[f"model.layers.{index}.self_attn"] = attention
        elif layer_type == "linear_attention":
            specs[f"model.layers.{index}.linear_attn"] = gdn
        else:
            raise Qwen38PrefixCacheError(f"layer {index} has an unknown type {layer_type!r}")
    return specs


def check_launch(vllm_config: Any, *, mtp: bool, max_num_seqs: int) -> None:
    """The adapter's own launch rules for prefix caching (the plugin checks vLLM's): an MTP launch's step budget holds a
    whole context, so the budget never splits a prompt.  vLLM's align scheduler still may (a chunk stops at a
    shared-prefix junction whose state it has not cached, D9): the MTP class then reads each prefill row's whole
    sequence (its instance declares ``prefill_reads_whole_sequence``), because the MTP layer's row of a chunk's last
    token needs the next token.  The MTP lanes (``--max-num-seqs`` above 1, ``qwen38_vllm_mtp_batch``: per-lane B=1 states over the shared
    pools) take no state blocks: prefix caching with batched MTP is refused here, before the chain opens."""

    scheduler = vllm_config.scheduler_config
    budget = int(getattr(scheduler, "max_num_batched_tokens", 0) or 0)
    max_model_len = int(vllm_config.model_config.max_model_len)
    if mtp and budget < max_model_len:
        raise Qwen38PrefixCacheError(
            f"prefix caching with MTP needs --max-num-batched-tokens >= --max-model-len ({budget} < {max_model_len}): "
            "an MTP prompt is never prefilled in chunks"
        )
    if mtp and max_num_seqs > 1:
        raise Qwen38PrefixCacheError(
            "prefix caching with MTP serves one sequence (--max-num-seqs 1): the MTP lanes do not restore state blocks"
        )


# ------------------------------------------------------------------------------------------------------ step inputs


@dataclass(frozen=True)
class Qwen38MambaRow:
    """One prefill row's state blocks (``vllm_tt_plugin.mamba_state.MambaStepState``, one group per ``MambaSpec``
    group): read the state after ``start`` tokens from ``start_blocks`` (``start`` > 0), write the state after
    ``checkpoint`` tokens into ``checkpoint_blocks`` (``checkpoint`` > 0) and, for an ``intermediate`` chunk, the state
    after ``end`` tokens into ``end_blocks``."""

    start: int
    end: int
    groups: tuple[tuple[int, ...], ...]  # each group's GDN layer indices
    start_blocks: tuple[int, ...]
    end_blocks: tuple[int, ...]
    checkpoint: int = 0
    checkpoint_blocks: tuple[int, ...] = ()
    intermediate: bool = False


def mamba_row(mamba_state: Any, row: int, *, start: int, end: int) -> Qwen38MambaRow:
    """Row ``row`` of the step's ``mamba_state``."""

    groups = tuple(tuple(layer_index(name) for name in group.layer_names) for group in mamba_state.groups)
    start_blocks = tuple(int(group.start_blocks[row]) for group in mamba_state.groups)
    end_blocks = tuple(int(group.windows[row, 0]) for group in mamba_state.groups)
    checkpoint = 0
    checkpoint_blocks: tuple[int, ...] = ()
    if mamba_state.checkpoint_positions is not None:
        checkpoint = int(mamba_state.checkpoint_positions[row, 0])
        if checkpoint:
            checkpoint_blocks = tuple(int(group.checkpoint_blocks[row, 0]) for group in mamba_state.groups)
    intermediate = False
    if mamba_state.intermediate_prefill_mask is not None:
        intermediate = bool(mamba_state.intermediate_prefill_mask[row])
    if (start == 0) != all(block == 0 for block in start_blocks):
        raise Qwen38PrefixCacheError(f"row {row}: start {start} with start blocks {start_blocks}")
    if checkpoint and not (start < checkpoint < end and all(checkpoint_blocks)):
        raise Qwen38PrefixCacheError(f"row {row}: checkpoint {checkpoint} {checkpoint_blocks} outside ({start}, {end})")
    return Qwen38MambaRow(start, end, groups, start_blocks, end_blocks, checkpoint, checkpoint_blocks, intermediate)


def token_checksum(token_ids: Sequence[int]) -> int:
    """The header's checksum of the tokens a state stands for (crc32 of their int32 bytes)."""

    return zlib.crc32(np.asarray(token_ids, dtype=np.int32).tobytes()) & 0xFFFFFFFF


def header_words(position: int, checksum: int, *, valid: bool, group: int, groups: int) -> list[int]:
    return [HEADER_MAGIC, HEADER_VERSION, int(position), int(checksum), int(valid), int(group), int(groups), 0]


def header_valid(words: Sequence[int], *, position: int, checksum: int, group: int, groups: int) -> bool:
    expected = header_words(position, checksum, valid=True, group=group, groups=groups)
    return [int(word) & 0xFFFFFFFF for word in words[:HEADER_WORDS]] == expected


# ------------------------------------------------------------------------------------------------------ the prefill plan


@dataclass(frozen=True)
class Qwen38PrefillSplit:
    """How one prefill meets its state blocks.

    ``mode``: ``own`` (the resident state's reuse, as prefix caching off meets the prompt), ``restore`` (the state after
    ``start`` tokens from the start blocks) or ``reset`` (position 0).  ``start``: where the computation begins.
    ``window``: the ``(origin, count)`` plan every chunked piece runs.  ``cuts``: ``(position, blocks, valid)`` in
    order; a valid cut is a boundary of the plan, where the state is saved into ``blocks``; an invalid one only marks
    ``blocks`` as holding no state."""

    mode: str
    start: int
    window: tuple[int, int]
    cuts: tuple[tuple[int, tuple[int, ...], bool], ...]


def plan_prefill_split(
    row: Qwen38MambaRow,
    *,
    common: int,
    reuse: str,
    resident_cold: bool,
    boundaries: Any,
    total: int | None = None,
    resident_window: tuple[int, int] | None = None,
) -> Qwen38PrefillSplit:
    """The split of one prefill row against its state blocks.  The chunked rows end at ``row.end - 1`` (the last
    prompt token is a forced step) or, for an intermediate chunk, at ``row.end``.

    ``common`` / ``reuse``: the resident state's own reuse (``Qwen38ChatSession.reusable_prefix``).  It serves when it
    covers the hit (``common >= row.start``): exactly what prefix caching off does with the same history.  Otherwise
    the hit is restored, and the pieces run the plan of the whole prompt from position 0 (the cold plan, what prefix
    caching off runs for the prompt on a fresh sequence) -- or, when the hit is not a pass boundary of that plan, the
    prompt prefills from position 0.  ``resident_cold``: the resident state ends an intermediate chunk computed with the
    cold plan (so a continuation from it keeps that plan).  ``boundaries(origin, count)``: the positions a ``count``-row
    prefill from ``origin`` can stop at without changing a token (its pass boundaries).

    ``total`` (M4 W18, interleaved prefill: the row's whole sequence is known): every chunk runs the plan of the whole
    prompt, ``(origin, total - 1 - origin)``, as the unchunked prefill does, so a chunk's end state is a boundary of
    that plan (else its end blocks hold no state: the chunk computes to the last boundary before its end).  The
    resident state serves an intermediate chunk it does not pass (``common <= row.end``).  ``resident_window``: the
    plan of the resident state when it ends an intermediate chunk; a chunk of the same plan continues it from wherever
    it stopped (behind ``row.start`` when the last chunk ended between two boundaries)."""

    rows_end = row.end if row.intermediate else row.end - 1
    if total is not None:
        return _plan_whole_prompt_split(row, rows_end, common, reuse, boundaries, total, resident_window)
    own = reuse != "reset" and common > 0 and common >= row.start
    if own and row.intermediate and common != row.start:
        own = False  # vLLM computed this chunk's start: a resident state past it is not this chunk's
    if own:
        mode, start = "own", common
        origin = 0 if resident_cold and common == row.start else common
    else:
        mode, start, origin = ("restore" if row.start else "reset"), row.start, 0
    count = rows_end - origin
    stops = boundaries(origin, count)
    if mode == "restore" and start not in stops:
        mode, start = "reset", 0  # the hit is inside a pass of the prompt's plan: prefill from position 0
    cuts = []
    targets = [(row.checkpoint, row.checkpoint_blocks)] if row.checkpoint else []
    if row.intermediate:
        targets.append((row.end, row.end_blocks))
    for position, blocks in targets:
        cuts.append((position, blocks, start <= position <= rows_end and position in stops))
    return Qwen38PrefillSplit(mode, start, (origin, count), tuple(cuts))


def _plan_whole_prompt_split(
    row: Qwen38MambaRow,
    rows_end: int,
    common: int,
    reuse: str,
    boundaries: Any,
    total: int,
    resident_window: tuple[int, int] | None,
) -> Qwen38PrefillSplit:
    if not row.end <= total:
        raise Qwen38PrefixCacheError(f"a chunk ending at {row.end} of a {total}-token sequence")
    resumes = (
        resident_window is not None
        and resident_window[0] + resident_window[1] == total - 1
        and resident_window[0] <= common
    )
    own = reuse != "reset" and common > 0 and common <= rows_end and (resumes or row.start <= common)
    if own:
        mode, start = "own", common
        origin = resident_window[0] if resumes else common
    else:
        mode, start, origin = ("restore" if row.start else "reset"), row.start, 0
    count = total - 1 - origin
    stops = boundaries(origin, count)
    if mode == "restore" and start not in stops:
        mode, start = "reset", 0  # the hit is inside a pass of the prompt's plan: prefill from position 0
    cuts = []
    targets = [(row.checkpoint, row.checkpoint_blocks)] if row.checkpoint else []
    if row.intermediate:
        targets.append((row.end, row.end_blocks))
    for position, blocks in targets:
        cuts.append((position, blocks, start <= position <= rows_end and position in stops))
    return Qwen38PrefillSplit(mode, start, (origin, count), tuple(cuts))


# ------------------------------------------------------------------------------------------------------ block layout


@dataclass(frozen=True)
class Qwen38StateLayout:
    """Where each piece of a restore point lives: per GDN layer ``(group, slot)`` with the recurrent rows at 0 and the
    packed conv rows after them; each extra at ``(group, slot, row)``; each group's header at ``(slot, row)``."""

    groups: tuple[tuple[int, ...], ...]
    slot_of: Mapping[int, int]
    recurrent_rows: int
    conv_rows: int
    block_rows: int
    extras: Mapping[str, tuple[int, int, int]]
    headers: tuple[tuple[int, int], ...]


def plan_state_layout(
    groups: Sequence[Sequence[int]],
    slot_of: Mapping[int, int],
    *,
    block_rows: int,
    recurrent_rows: int,
    conv_rows: int,
    extras: Sequence[tuple[str, int]],
) -> Qwen38StateLayout:
    """Place the extras first-fit, in order, in the spare rows of the groups' slots (group-major, slot order); the last
    row of each group's first slot is its header.  Raises when a layer or the extras do not fit."""

    groups = tuple(tuple(int(layer) for layer in group) for group in groups)
    used = recurrent_rows + conv_rows
    if used > block_rows - 1:
        raise Qwen38PrefixCacheError(f"a GDN layer's {used} state rows do not fit a {block_rows}-row block")
    free: list[list[int]] = []  # [group, slot, next row, end row]
    headers = []
    seen_slots = set()
    for group_index, layers in enumerate(groups):
        slots = sorted(int(slot_of[layer]) for layer in layers)
        if len(set(slots)) != len(slots):
            raise Qwen38PrefixCacheError(f"group {group_index} has two layers in one slot: {slots}")
        seen_slots.update(slots)
        headers.append((slots[0], block_rows - 1))
        for slot in slots:
            end = block_rows - 1 if slot == slots[0] else block_rows
            free.append([group_index, slot, used, end])
    placed: dict[str, tuple[int, int, int]] = {}
    for key, rows in extras:
        for entry in free:
            if entry[3] - entry[2] >= rows:
                placed[key] = (entry[0], entry[1], entry[2])
                entry[2] += rows
                break
        else:
            raise Qwen38PrefixCacheError(f"the state extra {key!r} ({rows} rows) fits no slot's spare rows")
    return Qwen38StateLayout(
        groups, dict(slot_of), recurrent_rows, conv_rows, block_rows, placed, tuple(headers)
    )


def default_groups(gdn_layers: Sequence[int], group_count: int) -> tuple[tuple[int, ...], ...]:
    """vLLM's grouping of the GDN layers before a step names it: consecutive runs of equal size in layer order."""

    layers = sorted(gdn_layers)
    if len(layers) % group_count:
        raise Qwen38PrefixCacheError(f"{len(layers)} GDN layers do not split into {group_count} groups")
    size = len(layers) // group_count
    return tuple(tuple(layers[g * size : (g + 1) * size]) for g in range(group_count))


# ------------------------------------------------------------------------------------------------------ the device store


@dataclass
class _Piece:
    key: str
    tensor: Any
    rows: int


@dataclass
class Qwen38PrefixStore:
    """The chain's restore-point state against vLLM's blocks (module docstring).  Open it in the chain's warm hook (it
    allocates its scratch tensors and compiles its programs before the traces are captured)."""

    chain: Any
    paged: Any
    slot_pools: tuple[Any, ...]  # slot j -> the j-th QSA layer's pools
    gdn: dict[int, Any]  # GDN layer index -> its generic state
    qsa: tuple[tuple[str, Any], ...]  # (key, QSA generic state) of the backbone and MTP layers
    ple: Any  # the PLE layer's state
    conv_scratch: Any
    ple_scratch: Any
    header: Any
    row_bytes: int
    group_count: int
    recurrent_rows: int
    conv_rows: int
    extra_pieces: tuple[_Piece, ...]
    slot_of: dict[int, int] = field(default_factory=dict)
    deferred: set[int] = field(default_factory=set)
    layouts: dict[tuple, Qwen38StateLayout] = field(default_factory=dict)
    saves: int = 0
    poisons: int = 0
    restores: int = 0
    refused: int = 0

    @classmethod
    def open(cls, chain: Any, *, group_count: int = 3) -> "Qwen38PrefixStore":
        import torch

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm import chain_paged_pools
        from models.demos.blackhole.qwen38_flash_next.ttnn import ple as ple_module
        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import replicate_tensor_2d_mesh_mapper
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages, state_rows
        from models.demos.blackhole.qwen38_flash_next.ttnn.layer import Qwen38TTNNLayerType

        paged = chain_paged_pools(chain)
        if paged is None:
            raise Qwen38PrefixCacheError("prefix caching needs the paged QSA pools (QWEN38_QSA_PAGED=1)")
        model = chain.built_target.model
        pairs = list(zip(model.layers, chain.state.layers))
        mtp = getattr(chain, "mtp", None)
        if mtp is not None:
            pairs.append((mtp.alignment.layer, mtp.alignment.generic_state))
        gdn: dict[int, Any] = {}
        qsa: list[tuple[str, Any]] = []
        slot_pools = []
        ple = None
        for position, (layer, layer_state) in enumerate(pairs):
            backbone = position < len(model.layers)
            if layer.layer_type is Qwen38TTNNLayerType.GDN:
                gdn[int(layer.layer_index)] = layer_state.attention
            else:
                key = f"layer {layer.layer_index}" if backbone else "mtp"
                qsa.append((key, layer_state.attention))
                if backbone:
                    slot_pools.append(paged.pools[id(layer.attention)][1])
            if layer_state.ple is not None:
                if ple is not None:
                    raise Qwen38PrefixCacheError("more than one PLE layer state")
                ple = layer_state.ple
        row_bytes = qsa_pages.kv_row_bytes(slot_pools[0].kv)
        mesh = chain.mesh

        def rows_of(tensor) -> int:
            total = state_rows.page_bytes_of(tensor) * state_rows.page_count(tensor)
            return -(-total // row_bytes)

        first = gdn[min(gdn)]
        conv_scratch = ttnn.clone(first.conv[0], memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ple_rows = len(ple.conv) * int(tuple(ple.conv[0].shape)[2])
        ple_scratch = ttnn.from_torch(  # the PLE conv slots' rows packed (hidden-sharded like them)
            torch.zeros((1, 1, ple_rows, ple_module.HIDDEN_SIZE), dtype=torch.bfloat16),
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ShardTensor2dMesh(mesh, mesh_shape=ple_module.MESH_SHAPE, dims=(None, 3)),
        )
        header = ttnn.from_torch(
            torch.zeros((group_count, 1, 1, row_bytes // 4), dtype=torch.int32),
            dtype=ttnn.uint32,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            device=mesh,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=replicate_tensor_2d_mesh_mapper(mesh),
        )
        extras = [_Piece("ple", ple_scratch, rows_of(ple_scratch))]
        for key, state in qsa:
            extras.append(_Piece(f"{key} staging", state.kv_staging, rows_of(state.kv_staging)))
            extras.append(_Piece(f"{key} ring", state.raw_key_ring, rows_of(state.raw_key_ring)))
        store = cls(
            chain=chain,
            paged=paged,
            slot_pools=tuple(slot_pools),
            gdn=gdn,
            qsa=tuple(qsa),
            ple=ple,
            conv_scratch=conv_scratch,
            ple_scratch=ple_scratch,
            header=header,
            row_bytes=row_bytes,
            group_count=group_count,
            recurrent_rows=rows_of(first.recurrent),
            conv_rows=rows_of(conv_scratch),
            extra_pieces=tuple(extras),
        )
        # vLLM's slots before allocate_kv_cache_per_layer names them: position j of each group
        for layers in default_groups(list(gdn), group_count):
            for slot, layer in enumerate(layers):
                store.slot_of[layer] = slot
        store.layout(default_groups(list(gdn), group_count))
        logger.info(
            "qwen38 prefix cache: %d GDN layers x (%d recurrent + %d conv rows of %d B) per %d-row block, %d extras",
            len(gdn),
            store.recurrent_rows,
            store.conv_rows,
            row_bytes,
            paged.paging.page_size,
            len(extras),
        )
        return store

    # -- layout

    @property
    def page_size(self) -> int:
        return int(self.paged.paging.page_size)

    def bind_slots(self, per_layer_specs: Sequence[Any]) -> None:
        """vLLM's ``tensor_idx`` of every GDN layer (``allocate_kv_cache_per_layer``'s entries, in layer order)."""

        slots = {}
        for layer, entry in enumerate(per_layer_specs):
            if layer in self.gdn:
                slots[layer] = int(entry[2])
            elif int(entry[2]) >= len(self.slot_pools):
                raise Qwen38PrefixCacheError(f"attention layer {layer} has slot {entry[2]} of {len(self.slot_pools)}")
        if set(slots) != set(self.gdn):
            raise Qwen38PrefixCacheError(f"vLLM's specs name GDN layers {sorted(slots)}, the chain {sorted(self.gdn)}")
        if any(not 0 <= slot < len(self.slot_pools) for slot in slots.values()):
            raise Qwen38PrefixCacheError(f"a GDN slot outside the {len(self.slot_pools)} attention slots: {slots}")
        self.slot_of = slots
        self.layouts.clear()

    def layout(self, groups: Sequence[Sequence[int]]) -> Qwen38StateLayout:
        key = tuple(tuple(group) for group in groups)
        layout = self.layouts.get(key)
        if layout is None:
            if len(key) != self.group_count or sorted(sum(key, ())) != sorted(self.gdn):
                raise Qwen38PrefixCacheError(f"vLLM's state groups {key} are not the chain's GDN layers")
            layout = plan_state_layout(
                key,
                self.slot_of,
                block_rows=self.page_size,
                recurrent_rows=self.recurrent_rows,
                conv_rows=self.conv_rows,
                extras=[(piece.key, piece.rows) for piece in self.extra_pieces],
            )
            self.layouts[key] = layout
        return layout

    # -- device copies

    def _kv(self, slot: int) -> Any:
        return self.slot_pools[slot].kv

    def copy_state(self, groups: Sequence[Sequence[int]], blocks: Sequence[int], *, to_blocks: bool) -> None:
        """Every piece of the restore point into (``to_blocks``) or out of ``blocks`` (one per group); no header."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages, state_rows

        layout = self.layout(groups)
        page_size, row_bytes = self.page_size, self.row_bytes
        if len(blocks) != len(layout.groups):
            raise Qwen38PrefixCacheError(f"{len(blocks)} blocks for {len(layout.groups)} state groups")

        def move(tensor, slot: int, block: int, row: int) -> None:
            if to_blocks:
                qsa_pages.state_to_block(tensor, self._kv(slot), block, page_size=page_size, byte_offset=row * row_bytes)
            else:
                qsa_pages.block_to_state(self._kv(slot), tensor, block, page_size=page_size, byte_offset=row * row_bytes)

        scratch = self.conv_scratch
        for group, layers in enumerate(layout.groups):
            block = int(blocks[group])
            for layer in layers:
                slot = layout.slot_of[layer]
                state = self.gdn[layer]
                move(state.recurrent, slot, block, 0)
                if to_blocks:
                    state_rows.copy_rows([state_rows.RowJob(state.conv[k], scratch, 0, k) for k in range(CONV_SLOTS)])
                    move(scratch, slot, block, layout.recurrent_rows)
                else:
                    move(scratch, slot, block, layout.recurrent_rows)
                    state_rows.copy_rows([state_rows.RowJob(scratch, state.conv[k], k, 0) for k in range(CONV_SLOTS)])
        ple_rows = int(tuple(self.ple.conv[0].shape)[2])
        ple_jobs = [
            (tensor, slot * ple_rows + row, row) for slot, tensor in enumerate(self.ple.conv) for row in range(ple_rows)
        ]
        for piece in self.extra_pieces:
            group, slot, row = layout.extras[piece.key]
            block = int(blocks[group])
            if piece.key == "ple" and to_blocks:
                state_rows.copy_rows([state_rows.RowJob(src, self.ple_scratch, row_, packed) for src, packed, row_ in ple_jobs])
            move(piece.tensor, slot, block, row)
            if piece.key == "ple" and not to_blocks:
                state_rows.copy_rows([state_rows.RowJob(self.ple_scratch, dst, packed, row_) for dst, packed, row_ in ple_jobs])

    def write_headers(self, groups, blocks: Sequence[int], *, position: int, checksum: int, valid: bool) -> None:
        import torch

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import replicate_tensor_2d_mesh_mapper
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages

        layout = self.layout(groups)
        host = torch.zeros(tuple(self.header.shape), dtype=torch.int64)
        for group in range(len(layout.groups)):
            words = header_words(position, checksum, valid=valid, group=group, groups=len(layout.groups))
            host[group, 0, 0, : len(words)] = torch.tensor(words, dtype=torch.int64)
        host = _as_int32(host)
        ttnn.copy_host_to_device_tensor(
            ttnn.from_torch(
                host,
                dtype=ttnn.uint32,
                layout=ttnn.ROW_MAJOR_LAYOUT,
                mesh_mapper=replicate_tensor_2d_mesh_mapper(self.chain.mesh),
            ),
            self.header,
        )
        for group, (slot, row) in enumerate(layout.headers):
            qsa_pages.state_to_block(
                self.header,
                self._kv(slot),
                int(blocks[group]),
                page_size=self.page_size,
                byte_offset=row * self.row_bytes,
                src_batch_index=group,
            )

    def read_headers(self, groups, blocks: Sequence[int]) -> list[list[list[int]]]:
        """Each device's header words of each group's block (a host read)."""

        import ttnn
        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages

        layout = self.layout(groups)
        for group, (slot, row) in enumerate(layout.headers):
            qsa_pages.block_to_state(
                self._kv(slot),
                self.header,
                int(blocks[group]),
                page_size=self.page_size,
                byte_offset=row * self.row_bytes,
                dst_batch_index=group,
            )
        words = []
        for device_tensor in ttnn.get_device_tensors(self.header):
            values = ttnn.to_torch(device_tensor).reshape(len(layout.groups), -1)[:, :HEADER_WORDS]
            words.append([[int(v) & 0xFFFFFFFF for v in row.tolist()] for row in values])
        return words

    # -- the operations a step runs

    def save(self, groups, blocks: Sequence[int], *, token_ids: Sequence[int]) -> None:
        """The live state, the state after ``token_ids``, into ``blocks`` (enqueued behind the prefill)."""

        self.copy_state(groups, blocks, to_blocks=True)
        self.write_headers(groups, blocks, position=len(token_ids), checksum=token_checksum(token_ids), valid=True)
        self.saves += 1

    def poison(self, groups, blocks: Sequence[int], *, position: int) -> None:
        """Mark ``blocks`` as holding no state (a checkpoint the prefill could not stop at)."""

        self.write_headers(groups, blocks, position=position, checksum=0, valid=False)
        self.poisons += 1

    def restore(self, groups, blocks: Sequence[int], *, token_ids: Sequence[int]) -> bool:
        """The state after ``token_ids`` from ``blocks`` into the live state, after checking every header; False (and
        nothing copied) when a header does not hold that state."""

        position, checksum = len(token_ids), token_checksum(token_ids)
        for device_words in self.read_headers(groups, blocks):
            for group, words in enumerate(device_words):
                if not header_valid(words, position=position, checksum=checksum, group=group, groups=len(device_words)):
                    self.refused += 1
                    logger.info(
                        "qwen38 prefix cache: block %d holds no state after %d tokens (header %s); prefilling anew",
                        blocks[group],
                        position,
                        words,
                    )
                    return False
        self.copy_state(groups, blocks, to_blocks=False)
        self.set_position(position)
        self.restores += 1
        return True

    def set_position(self, position: int) -> None:
        """The bookkeeping ``restore_generic_snapshot`` does after its copies: the device position (text: no rotary
        shift), the GDN conv phases, the PLE host context; the MTP layer's step flag as the chain's restore clears it."""

        import ttnn

        from models.demos.blackhole.qwen38_flash_next.ttnn import gdn as gdn_module

        state = self.chain.state
        state.position.reset(position, 0)
        for gdn_state in self.gdn.values():
            gdn_state.conv_phase = position % gdn_module.CONV_KERNEL_SIZE
        self.ple.token_context = None
        mtp = getattr(self.chain, "mtp", None)
        if mtp is not None:
            mtp.step_written = False
        ttnn.synchronize_device(self.chain.mesh)
        read = state.position.read()
        if read != position:
            raise Qwen38PrefixCacheError(f"restore left the device position at {read}, expected {position}")

    def zero(self, block_ids: Sequence[int], *, hold: Sequence[int] = ()) -> None:
        """vLLM's ``zero_kv_cache_blocks``: both pools of every attention slot.  A block in ``hold`` (the chain page
        table's: the resident sequence's KV, which the next prefill may copy into its own blocks before it reuses
        the resident state) is zeroed by :meth:`flush` after those copies instead."""

        from models.demos.blackhole.qwen38_flash_next.ttnn.fused import qsa_pages

        held = {int(b) for b in hold}
        ids = sorted({int(b) for b in block_ids} - held)
        self.deferred |= {int(b) for b in block_ids} & held
        if not ids:
            return
        for pools in self.slot_pools:
            qsa_pages.zero_blocks(pools.kv, pools.index, ids, page_size=self.page_size)

    def flush(self, *, written: Sequence[int] = ()) -> None:
        """The deferred zeroing, after a prefill's block copies (the blocks they ``written`` whole need none)."""

        ids, self.deferred = self.deferred - {int(b) for b in written}, set()
        self.zero(sorted(ids))

    def warm(self) -> None:
        """Compile every program before the traces are captured: the live state into the pool's last blocks (free at
        open) and back -- an exact round trip -- the headers both ways, then those blocks zeroed."""

        import ttnn

        groups = default_groups(list(self.gdn), self.group_count)
        num_pages = int(self.paged.paging.num_pages)
        blocks = [num_pages - 1 - group for group in range(self.group_count)]
        if min(blocks) <= 0:
            raise Qwen38PrefixCacheError(f"a pool of {num_pages} blocks has no room for the warm round trip")
        self.copy_state(groups, blocks, to_blocks=True)
        self.write_headers(groups, blocks, position=0, checksum=0, valid=False)
        self.read_headers(groups, blocks)
        self.copy_state(groups, blocks, to_blocks=False)
        self.zero(blocks)
        ttnn.synchronize_device(self.chain.mesh)
        logger.info("qwen38 prefix cache: programs warmed on blocks %s", blocks)

    def stats(self) -> dict[str, int]:
        return {"saves": self.saves, "poisons": self.poisons, "restores": self.restores, "refused": self.refused}


def _as_int32(host):
    """uint32 words as int32 bit patterns (``from_torch`` takes int32 for a uint32 tensor)."""

    import torch

    return torch.where(host >= 1 << 31, host - (1 << 32), host).to(torch.int32)
