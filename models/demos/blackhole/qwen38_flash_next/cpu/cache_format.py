# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Where the BF4 group shards of a layer live: tensorbin header parsing and the cache directory layout.

Kept apart from the kernel so it can follow T4's cache format without touching anything else. The kernel only needs,
per layer and per 128-expert group g, the address of the group's packed W0/W1 (235,929,600 B) and W2 (117,964,800 B)
bank-0 chunk and the bank stride (``bank_experts``): each group is byte-identical to one device's EP4 ``moe_compute``
tensor on an 8-bank ring, as one range (group cache) or as 8 bank chunks inside a 256-expert pair shard (pair cache).

Tensorbin container (``ttnn/core/tensor/flatbuffer/tensor_file_layout.cpp``): ``u64 LE header_size``, a flatbuffer
``ttnn.flatbuffer.Tensor`` header (zero padded so ``8 + header_size`` is 64-aligned), then the data region with one
buffer per mesh shard at ``InlineFileStorage.offset``. ``read_tensorbin_header`` parses the flatbuffer (a minimal
reader for the fields used here: no flatbuffers package needed) and returns the per-shard spec, so a file holding
1 group (a single-device host tensor) or 4 groups (today's EP4 mesh tensor) is located and validated exactly.

Layers are flat MoE layer numbers (T4's convention): backbone layers 0..47, then 48 = the MTP layer.
Directory layouts understood by ``resolve_layer`` (first match wins), relative to ``cache_root``:

1. ``<ns>/layer-NN/w0_w1.tensorbin`` + ``w2.tensorbin`` (``ns`` = ``backbone`` or ``mtp``, or no ``ns`` level): one
   file per tensor holding the 4 group shards as mesh shards in coordinate order. This is T4's topology-free group
   cache (``<cache root>/caches/bf4-groups/<identity key>``, ``bf4_pack.write_group_tensorbin``), the T5 fixtures
   (``fixtures.py``), and also today's EP4 cache slot (``<routed_bf4 root>/<identity key>``).
2. ``<ns>/layer-NN/group-G/w0_w1.tensorbin`` + ``w2.tensorbin``: one single-shard file per group.

Shard layouts (read from each file's header; U16):

* group shards ``(8, 1, 128, blocks, 320, 128)``: 4 per layer, a group's 8 bank chunks contiguous (``bank_experts``
  128);
* pair shards ``(8, 1, 256, blocks, 320, 128)``: 2 per layer (the ``bf4-pairs`` cache, ``ttnn/bf4_pair_pack.py``), pair
  ``p``'s bank-b chunk is ``[group 2p bank b | group 2p+1 bank b]``, so a group's bank chunks are 256 expert runs apart
  (``bank_experts`` 256) and group ``2p+1`` starts 128 runs into its pair.

When ``cache_root`` holds an ``identity.json`` (the model's BF4 caches), its format names the layout and a file of the
other layout is refused; ``layout=`` does the same for a caller that knows what it expects.

Other layouts can be added here, or passed as ``resolver=`` to ``Qwen38CpuMoE``.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

NUM_GROUPS = 4
GROUP_EXPERTS = 128
BF4_TILE_BYTES = 576
TENSORBIN_ALIGNMENT = 64
MAX_HEADER_BYTES = 16 << 20
DTYPE_BFLOAT4_B = 4  # ttnn.flatbuffer.DataType.BFloat4B

# Ring-8 packed group shard shapes (8 banks, 1 layer, 128 experts, blocks, block rows, 4 tiles wide).
GROUP_SHAPES = {
    "w0_w1": (8, 1, GROUP_EXPERTS, 10, 320, 128),
    "w2": (8, 1, GROUP_EXPERTS, 5, 320, 128),
}


def _shape_bytes(shape: tuple[int, ...]) -> int:
    elements = 1
    for item in shape:
        elements *= item
    return elements // 1024 * BF4_TILE_BYTES


GROUP_BYTES = {name: _shape_bytes(shape) for name, shape in GROUP_SHAPES.items()}
assert GROUP_BYTES == {"w0_w1": 235_929_600, "w2": 117_964_800}
# Bytes of one expert's run in one bank (ring position): blocks x 10 tile rows x 4 tiles.
RUN_BYTES = {
    name: shape[3] * (shape[4] // 32) * (shape[5] // 32) * BF4_TILE_BYTES for name, shape in GROUP_SHAPES.items()
}
assert RUN_BYTES == {"w0_w1": 230_400, "w2": 115_200}
PAIR_EXPERTS = 2 * GROUP_EXPERTS
PAIR_SHAPES = {name: (shape[0], shape[1], PAIR_EXPERTS, *shape[3:]) for name, shape in GROUP_SHAPES.items()}
PAIR_BYTES = {name: _shape_bytes(shape) for name, shape in PAIR_SHAPES.items()}
# The layouts of the model's BF4 caches by their identity format (``ttnn/bf4.py``): experts per bank chunk.
LAYOUT_BANK_EXPERTS = {"groups": GROUP_EXPERTS, "pairs": PAIR_EXPERTS}
FORMAT_LAYOUTS = {"qwen38-bf4-groups": "groups", "qwen38-bf4-pairs": "pairs"}


class CacheFormatError(RuntimeError):
    pass


# -- minimal flatbuffer reader -------------------------------------------------------------------------------------


class _Table:
    def __init__(self, buf: bytes, pos: int):
        self.buf = buf
        self.pos = pos
        vtable = pos - struct.unpack_from("<i", buf, pos)[0]
        self.vtable = vtable
        self.vtable_size = struct.unpack_from("<H", buf, vtable)[0]

    def _field(self, index: int) -> int:
        slot = 4 + 2 * index
        if slot >= self.vtable_size:
            return 0
        return struct.unpack_from("<H", self.buf, self.vtable + slot)[0]

    def scalar(self, index: int, fmt: str, default=0):
        off = self._field(index)
        return default if off == 0 else struct.unpack_from("<" + fmt, self.buf, self.pos + off)[0]

    def _indirect(self, index: int) -> int | None:
        off = self._field(index)
        if off == 0:
            return None
        at = self.pos + off
        return at + struct.unpack_from("<I", self.buf, at)[0]

    def table(self, index: int) -> "_Table | None":
        at = self._indirect(index)
        return None if at is None else _Table(self.buf, at)

    def vector(self, index: int, fmt: str) -> tuple:
        at = self._indirect(index)
        if at is None:
            return ()
        n = struct.unpack_from("<I", self.buf, at)[0]
        return struct.unpack_from(f"<{n}{fmt}", self.buf, at + 4)

    def table_vector(self, index: int) -> list["_Table"]:
        at = self._indirect(index)
        if at is None:
            return []
        n = struct.unpack_from("<I", self.buf, at)[0]
        out = []
        for i in range(n):
            elem = at + 4 + 4 * i
            out.append(_Table(self.buf, elem + struct.unpack_from("<I", self.buf, elem)[0]))
        return out

    def struct_at(self, index: int) -> int | None:
        """Position of an out-of-line struct referenced by an offset (a struct member of a union)."""

        return self._indirect(index)


@dataclass(frozen=True)
class TensorbinShard:
    offset: int  # absolute file offset of the shard's bytes
    size: int
    mesh_coordinate: tuple[int, ...]


@dataclass(frozen=True)
class TensorbinHeader:
    data_offset: int
    shape: tuple[int, ...]  # per-shard logical shape
    dtype: int
    mesh_shape: tuple[int, ...]
    shards: tuple[TensorbinShard, ...]


def read_tensorbin_header(path: str | Path) -> TensorbinHeader:
    """Parse and sanity-check a tensorbin header (no payload is read)."""

    path = Path(path)
    file_size = path.stat().st_size
    with open(path, "rb") as f:
        prefix = f.read(8)
        if len(prefix) != 8:
            raise CacheFormatError(f"{path}: truncated tensorbin header")
        header_size = struct.unpack("<Q", prefix)[0]
        if header_size == 0 or header_size > MAX_HEADER_BYTES or 8 + header_size > file_size:
            raise CacheFormatError(f"{path}: invalid tensorbin header size {header_size} (file {file_size})")
        buf = f.read(header_size)
    data_offset = 8 + header_size
    if data_offset % TENSORBIN_ALIGNMENT:
        raise CacheFormatError(f"{path}: data region at {data_offset} is not {TENSORBIN_ALIGNMENT}-byte aligned")
    try:
        root = _Table(buf, struct.unpack_from("<I", buf, 0)[0])
        spec = root.table(0)  # Tensor.tensor_spec
        shape = tuple(spec.vector(0, "I"))  # TensorSpec.shape
        layout = spec.table(1)  # TensorSpec.tensor_layout
        dtype = layout.scalar(0, "B")  # TensorLayout.data_type
        mesh = root.table(1)  # Tensor.mesh_shape
        mesh_shape = tuple(mesh.vector(0, "I")) if mesh is not None else ()
        shards = []
        for shard in root.table_vector(2):  # Tensor.shards
            if shard.scalar(0, "B") != 1:  # TensorShard.buffer_type: 1 = InlineFileStorage
                raise CacheFormatError(f"{path}: shard buffer is not inline file storage")
            at = shard.struct_at(1)
            offset, size = struct.unpack_from("<QQ", buf, at)
            coord_table = shard.table(2)
            coord = tuple(coord_table.vector(0, "I")) if coord_table is not None else ()
            shards.append(TensorbinShard(data_offset + offset, size, coord))
    except (struct.error, AttributeError) as error:
        raise CacheFormatError(f"{path}: malformed tensorbin flatbuffer header: {error}") from error
    for shard in shards:
        if shard.offset + shard.size > file_size:
            raise CacheFormatError(f"{path}: shard at {shard.offset}+{shard.size} runs past the file end {file_size}")
    return TensorbinHeader(data_offset, shape, dtype, mesh_shape, tuple(shards))


# -- layer layout --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GroupShardRef:
    """One group's packed bytes (``size`` = 8 bank chunks of 128 expert runs): the group's bank-0 chunk starts at
    ``offset`` of ``path``; its bank-b chunk is ``b * bank_experts`` runs further (``LayerShards.bank_experts``), so
    with 128 the group is the contiguous range ``[offset, offset + size)``."""

    path: Path
    offset: int
    size: int


@dataclass(frozen=True)
class LayerShards:
    w0_w1: tuple[GroupShardRef, ...]  # indexed by group 0..3 (experts 128g .. 128g+127)
    w2: tuple[GroupShardRef, ...]
    bank_experts: int = GROUP_EXPERTS  # 128: group shards; 256: pair shards

    def regions(self, name: str) -> list[tuple[Path, int, int]]:
        """``(path, offset, size)`` of every contiguous byte range tensor ``name``'s groups occupy."""

        refs = self.w0_w1 if name == "w0_w1" else self.w2
        if self.bank_experts == GROUP_EXPERTS:
            return [(ref.path, ref.offset, ref.size) for ref in refs]
        chunk = GROUP_EXPERTS * RUN_BYTES[name]
        stride = self.bank_experts * RUN_BYTES[name]
        return [(ref.path, ref.offset + bank * stride, chunk) for ref in refs for bank in range(ref.size // chunk)]


def group_shards_in_file(path: str | Path, name: str) -> list[GroupShardRef]:
    """Validate a tensorbin of packed group shard(s) of tensor ``name`` and return its shards in mesh order."""

    refs, bank_experts = shards_in_file(path, name, layout="groups")
    return refs


def shards_in_file(path: str | Path, name: str, *, layout: str | None = None) -> tuple[list[GroupShardRef], int]:
    """Validate a tensorbin of tensor ``name`` holding group shards (128 experts each) or pair shards (256), and return
    its groups in expert order plus the layout's ``bank_experts``. ``layout`` (``groups`` / ``pairs``) refuses the
    other one."""

    header = read_tensorbin_header(path)
    if header.dtype != DTYPE_BFLOAT4_B:
        raise CacheFormatError(f"{path}: dtype {header.dtype}, expected BFloat4B ({DTYPE_BFLOAT4_B})")
    if header.shape == GROUP_SHAPES[name]:
        found, shard_bytes = "groups", GROUP_BYTES[name]
    elif header.shape == PAIR_SHAPES[name]:
        found, shard_bytes = "pairs", PAIR_BYTES[name]
    else:
        raise CacheFormatError(
            f"{path}: per-shard shape {header.shape}, expected {GROUP_SHAPES[name]} (groups) or {PAIR_SHAPES[name]} "
            "(pairs)"
        )
    if layout is not None and found != layout:
        raise CacheFormatError(f"{path}: holds {found} shards, expected the {layout} layout")
    if not header.shards:
        raise CacheFormatError(f"{path}: no shards")
    shards = sorted(header.shards, key=lambda s: s.mesh_coordinate)
    refs = []
    for shard in shards:
        if shard.size != shard_bytes:
            raise CacheFormatError(f"{path}: shard of {shard.size} bytes, expected {shard_bytes}")
        if found == "groups":
            refs.append(GroupShardRef(Path(path), shard.offset, shard.size))
        else:
            chunk = GROUP_EXPERTS * RUN_BYTES[name]
            refs += [GroupShardRef(Path(path), shard.offset + half * chunk, GROUP_BYTES[name]) for half in range(2)]
    return refs, LAYOUT_BANK_EXPERTS[found]


def cache_layout(cache_root: str | Path) -> str | None:
    """The layout a model BF4 cache directory declares in its ``identity.json`` (None without one)."""

    path = Path(cache_root) / "identity.json"
    if not path.exists():
        return None
    import json

    document = json.loads(path.read_text(encoding="utf-8"))
    identity = document.get("identity", {}) if isinstance(document, dict) else {}
    fmt = identity.get("format") if isinstance(identity, dict) else None
    if fmt not in FORMAT_LAYOUTS:
        raise CacheFormatError(f"{path}: unknown BF4 cache format {fmt!r}")
    declared = document.get("layout", "groups")
    if declared != FORMAT_LAYOUTS[fmt]:
        raise CacheFormatError(f"{path}: layout {declared!r} contradicts format {fmt!r}")
    return declared


BACKBONE_LAYERS = 48
MTP_LAYERS = 1


def moe_layer_key(layer: int) -> tuple[str, int]:
    """Flat MoE layer number -> (namespace, index): 0..47 backbone, 48 the MTP layer."""

    if not 0 <= layer < BACKBONE_LAYERS + MTP_LAYERS:
        raise ValueError(f"MoE layer number must be in [0, {BACKBONE_LAYERS + MTP_LAYERS}), got {layer}")
    return ("backbone", layer) if layer < BACKBONE_LAYERS else ("mtp", layer - BACKBONE_LAYERS)


def _layer_dirs(cache_root: Path, layer: int) -> list[Path]:
    namespace, index = moe_layer_key(layer)
    name = f"layer-{index:02d}"
    dirs = [cache_root / namespace / name]
    if namespace == "backbone":
        dirs.append(cache_root / name)
    return dirs


def resolve_layer(cache_root: str | Path, layer: int, *, layout: str | None = None) -> LayerShards:
    """Locate the 4 W0/W1 and W2 groups of flat MoE layer ``layer`` under ``cache_root`` (group or pair shards). The
    layout ``cache_root``'s ``identity.json`` declares, and ``layout`` when given, must match the files."""

    cache_root = Path(cache_root)
    declared = cache_layout(cache_root)
    if layout is not None and declared is not None and layout != declared:
        raise CacheFormatError(f"{cache_root} is a {declared} cache, opened as {layout}")
    expected = layout or declared
    for base in _layer_dirs(cache_root, layer):
        if (base / "w0_w1.tensorbin").exists():
            w01, bank01 = shards_in_file(base / "w0_w1.tensorbin", "w0_w1", layout=expected)
            w2, bank2 = shards_in_file(base / "w2.tensorbin", "w2", layout=expected)
        elif (base / "group-0" / "w0_w1.tensorbin").exists():
            w01, w2 = [], []
            bank01 = bank2 = GROUP_EXPERTS
            for g in range(NUM_GROUPS):
                w01 += group_shards_in_file(base / f"group-{g}" / "w0_w1.tensorbin", "w0_w1")
                w2 += group_shards_in_file(base / f"group-{g}" / "w2.tensorbin", "w2")
        else:
            continue
        if len(w01) != NUM_GROUPS or len(w2) != NUM_GROUPS:
            raise CacheFormatError(f"{base}: found {len(w01)}/{len(w2)} group shards, expected {NUM_GROUPS}")
        if bank01 != bank2:
            raise CacheFormatError(f"{base}: W0/W1 and W2 files have different layouts")
        return LayerShards(tuple(w01), tuple(w2), bank01)
    raise CacheFormatError(f"no BF4 group shards for layer {layer} under {cache_root}")
