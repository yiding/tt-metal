# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""``Nc95CpuMoE``: nc95's routed experts on the host CPU, read in place from the device's bfp4 weight cache (N37).

    cpu = Nc95CpuMoE(cache_dir, layers=["L5", "L7"], threads=None)
    out = cpu.routed(layer, lat, indices, weights, miss=None, out=None)
    #   lat [R, 768] bf16/fp32 (the latent the device's experts_idx reads), indices [R, 10] global expert ids,
    #   weights [R, 10] fp32/bf16 slot weights (routed_scale included, as moe_route writes them),
    #   miss [R, 10] bool/uint8: the (row, slot) pairs to compute here (None = all) -> [R, 768] fp32

The expert tiles are the device cache tensorbins ``L<i>.moe.w1`` / ``.w2`` (nc95 ``tt/weights.py``, built by
``tools/n3_convert.py`` from the checkpoint's MXFP4 experts), mmapped read-only: the CPU reads the device's bytes, so
its weights are the device's bfp4 values by construction. Layer names are the cache's (``L<mixer_idx>``, ``mtp``).

Port of ``qwen38_flash_next/cpu/moe.py`` (``Qwen38CpuMoE``); see the lab note ``2026-12-20 - nc95 n37 cpu expert
kernel`` for the differences.
"""

from __future__ import annotations

import ctypes
import os
import threading
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import torch

from models.demos.blackhole.nc95.config import tile_bytes
from models.demos.blackhole.nc95.cpu.build import library_path
from models.demos.blackhole.qwen38_flash_next.cpu.cache_format import read_tensorbin_header

LAT = 768
HID = 4096
TOP_K = 10
NUM_EXPERTS = 512
CARD_EXPERTS = 256
DTYPES = {4: 4, 8: 3}  # ttnn.flatbuffer.DataType of the formats: BFloat4B, BFloat8B
DEFAULT_CALLER_IDLE_ROWS = 10
MAX_ROWS = 128
_DT_F32, _DT_BF16, _DT_I16, _DT_I32, _DT_I64, _DT_U16 = range(6)
_LAT_DTYPES = {torch.float32: _DT_F32, torch.bfloat16: _DT_BF16}
_W_DTYPES = {torch.float32: _DT_F32, torch.bfloat16: _DT_BF16}
_INDEX_DTYPES = {torch.int16: _DT_I16, torch.int32: _DT_I32, torch.int64: _DT_I64}
if hasattr(torch, "uint16"):
    _INDEX_DTYPES[torch.uint16] = _DT_U16
_LIB = None


def expert_bytes(bits: int) -> int:
    """One matrix of one expert: 1,769,472 bytes with 4 bits, 3,342,336 with 8"""
    return LAT * HID // 1024 * tile_bytes(bits)


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(library_path()))
        vp, i, d, u64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_uint64
        lib.nc95_last_error.restype = ctypes.c_char_p
        lib.nc95_cpu_supported.restype = i
        lib.nc95_create.argtypes = [i, ctypes.POINTER(i), i, d, i]
        lib.nc95_create.restype = vp
        lib.nc95_destroy.argtypes = [vp]
        lib.nc95_threads.argtypes = [vp]
        lib.nc95_threads.restype = i
        lib.nc95_set_spin_us.argtypes = [vp, d]
        lib.nc95_wake.argtypes = [vp]
        lib.nc95_map_file.argtypes = [vp, ctypes.c_char_p, ctypes.POINTER(u64), i]
        lib.nc95_map_file.restype = vp
        lib.nc95_populate.argtypes = [vp, u64]
        lib.nc95_populate.restype = i
        lib.nc95_set_layer.argtypes = [vp, i, ctypes.POINTER(vp), ctypes.POINTER(vp)]
        lib.nc95_set_layer.restype = i
        lib.nc95_set_layer_mask.argtypes = [vp, i, vp]
        lib.nc95_set_layer_mask.restype = i
        lib.nc95_places_record.argtypes = [vp, i, ctypes.c_long, ctypes.c_long, i, vp]
        lib.nc95_places_record.restype = None
        lib.nc95_routed.argtypes = [vp, i, vp, i, i, vp, i, vp, i, vp, vp, i]
        lib.nc95_routed.restype = i
        lib.nc95_finish.argtypes = [vp]
        lib.nc95_set_prefetch.argtypes = [i]
        lib.nc95_set_caller_idle_rows.argtypes = [i]
        lib.nc95_default_caller_idle_rows.restype = i
        lib.nc95_set_row_block.argtypes = [i]
        lib.nc95_set_units.argtypes = [i, i, i, i, i]
        lib.nc95_default_units.argtypes = [vp]
        lib.nc95_set_spans.argtypes = [i, i]
        lib.nc95_set_layer_layout.argtypes = [vp, i, i]
        lib.nc95_set_layer_layout.restype = i
        lib.nc95_set_layer_layout2.argtypes = [vp, i, i, u64]
        lib.nc95_set_layer_layout2.restype = i
        lib.nc95_max_rows.restype = i
        lib.nc95_set_layer_bits.argtypes = [vp, i, i]
        lib.nc95_set_layer_bits.restype = i
        lib.nc95_expert_bytes.argtypes = [i]
        lib.nc95_expert_bytes.restype = u64
        if lib.nc95_default_caller_idle_rows() != DEFAULT_CALLER_IDLE_ROWS:
            raise RuntimeError("nc95_moe DEFAULT_CALLER_IDLE_ROWS mismatch")
        if lib.nc95_max_rows() != MAX_ROWS or any(lib.nc95_expert_bytes(b) != expert_bytes(b) for b in DTYPES):
            raise RuntimeError("nc95_moe MAX_ROWS / expert_bytes mismatch")
        if not lib.nc95_cpu_supported():
            raise RuntimeError("Nc95CpuMoE needs AVX-512 F/BW/VBMI")
        _LIB = lib
    return _LIB


def default_units() -> tuple[int, int, int, int, int]:
    """(fine_max_experts, fine w1 width, fine w2 width, coarse w1 width, coarse w2 width) compiled into the kernel."""
    buf = (ctypes.c_int * 5)()
    _lib().nc95_default_units(buf)
    return tuple(buf)


def _physical_cores(cpus) -> int:
    cores = set()
    for cpu in cpus:
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            cores.add((int((base / "physical_package_id").read_text()), int((base / "core_id").read_text())))
        except (OSError, ValueError):
            cores.add((0, cpu))
    return len(cores)


def default_threads() -> int:
    """q38fn ``cpu/moe.py default_threads``: one worker per physical core this process may run on, capped at CPUs - 2."""
    cpus = os.sched_getaffinity(0)
    return max(1, min(_physical_cores(cpus), len(cpus) - 2))


def _spread_cpus(n: int) -> list[int]:
    allowed = sorted(os.sched_getaffinity(0))
    by_core: dict[tuple[int, int], list[int]] = {}
    for cpu in allowed:
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            key = (int((base / "physical_package_id").read_text()), int((base / "core_id").read_text()))
        except (OSError, ValueError):
            key = (0, cpu)
        by_core.setdefault(key, []).append(cpu)
    cores = [sorted(c) for _, c in sorted(by_core.items())]
    order = [c[0] for c in cores] + [cpu for c in cores for cpu in c[1:]]
    return order[:n]


class CacheFormatError(RuntimeError):
    pass


def expert_shards(path: str | Path, kind: str, bits: int = 4) -> list[int]:
    """Validate an nc95 expert tensorbin (``kind`` w1 [1, 256, 768, 4096] / w2 [1, 256, 4096, 768] per card, bfp4_b or bfp8_b)
    and return its card shards' file offsets in mesh order."""
    h = read_tensorbin_header(path)
    shape = (1, CARD_EXPERTS, LAT, HID) if kind == "w1" else (1, CARD_EXPERTS, HID, LAT)
    if tuple(h.shape) != shape or h.dtype != DTYPES[bits]:
        raise CacheFormatError(f"{path}: shape {h.shape} dtype {h.dtype}, expected {shape} bfloat{bits}_b")
    if len(h.shards) * CARD_EXPERTS != NUM_EXPERTS:
        raise CacheFormatError(f"{path}: {len(h.shards)} shards, expected {NUM_EXPERTS // CARD_EXPERTS} (TP2 cache)")
    for s in h.shards:
        if s.size != CARD_EXPERTS * expert_bytes(bits):
            raise CacheFormatError(f"{path}: shard of {s.size} bytes, expected {CARD_EXPERTS * expert_bytes(bits)}")
    return [s.offset for s in sorted(h.shards, key=lambda s: s.mesh_coordinate)]


def layer_files(cache_dir: str | Path, layer: str) -> tuple[Path, Path]:
    cache_dir = Path(cache_dir)
    return cache_dir / f"{layer}.moe.w1.tensorbin", cache_dir / f"{layer}.moe.w2.tensorbin"


class Nc95CpuMoE:
    """Routed experts of selected nc95 MoE layers on the CPU, reading the device cache's bfp4 or bfp8 tiles in place.

    Args:
        cache_dir: the nc95 weight cache (``config.cache_dir(2)``), or None with ``resolver``.
        layers: layer keys (``"L5"``, ``"mtp"``, ...) to map; ``routed`` takes the same keys.
        threads: workers including the caller (default ``default_threads()``).
        pin, spin_us: as ``Qwen38CpuMoE``.
        populate: prefault the mapped expert tiles (MADV_POPULATE_READ; reads them into the page cache).
        resolver: ``layer -> (w1 path, w2 path)``, overriding ``layer_files``.
        share_mappings: map each file once (default). False maps it once per layer key (benchmarks: virtual layers).
        unit_major: read the CPU cache (``cpu_cache.py``: the same bytes, each kernel unit's tiles contiguous; N37:
            ~16 % faster per call than the device cache's TILE order) from ``cache_dir`` instead of the device cache.
        banked: read the N38 banked host images (``tt/banked_host``: ``<cache_dir>/<layer>.moe.<w1|w2>.c<card>.banked``,
            one file per card and matrix, the expert cache's upload and stream source) from ``cache_dir`` (layout 2).
        bits: the format of all layers' tiles, 4 (bfp4) or 8 (bfp8); the files must have it.
    """

    def __init__(
        self,
        cache_dir: str | Path | None,
        layers: Iterable,
        threads: int | None = None,
        *,
        pin: bool = False,
        spin_us: float = 1000.0,
        populate: bool = True,
        resolver: Callable[[object], tuple[Path, Path]] | None = None,
        share_mappings: bool = True,
        unit_major: bool = False,
        banked: bool = False,
        bits: int = 4,
    ):
        self._lib = _lib()
        self.bits, size = bits, expert_bytes(bits)  # of one expert's matrix
        self.layers = tuple(layers)
        if len(set(self.layers)) != len(self.layers):
            raise ValueError(f"duplicate layers: {self.layers}")
        self._create(threads, pin, spin_us)
        self._slot = {layer: i for i, layer in enumerate(self.layers)}
        self._maps: dict[object, tuple[int, int]] = {}
        if unit_major and banked:
            raise ValueError("unit_major and banked are exclusive")
        if unit_major:
            from models.demos.blackhole.nc95.cpu.cpu_cache import cpu_layer_files

            resolve = resolver or (lambda layer: cpu_layer_files(cache_dir, layer))
        else:
            resolve = resolver or (lambda layer: layer_files(cache_dir, layer))
        try:
            regions = []
            if banked:
                for layer in self.layers:
                    regions += self._map_banked(cache_dir, layer, resolver(layer) if resolver else layer, share_mappings)
                self.layers_banked = True
                if populate:
                    self._populate(regions)
                return
            for layer in self.layers:
                w1p, w2p = resolve(layer)
                ptrs = {}
                for kind, path in (("w1", w1p), ("w2", w2p)):
                    if unit_major:  # raw [512][size] (cpu_cache.py)
                        if Path(path).stat().st_size != NUM_EXPERTS * size:
                            raise CacheFormatError(f"{path}: not a {NUM_EXPERTS}-expert unit-major file")
                        offsets = [0, CARD_EXPERTS * size]
                    else:
                        offsets = expert_shards(path, kind, bits)
                    base, _ = self._map(path, layer if not share_mappings else None)
                    ptrs[kind] = [base + offsets[e // CARD_EXPERTS] + (e % CARD_EXPERTS) * size
                                  for e in range(NUM_EXPERTS)]
                    regions += [(base + off, CARD_EXPERTS * size) for off in offsets]
                self._set_layer(self._slot[layer], ptrs["w1"], ptrs["w2"])
                if unit_major and self._lib.nc95_set_layer_layout(self._handle, self._slot[layer], 1):
                    raise RuntimeError(self._lib.nc95_last_error().decode())
            if populate:
                self._populate(regions)
        except BaseException:
            self.close()
            raise

    def _map_banked(self, root, layer, name, share_mappings: bool) -> list[tuple[int, int]]:
        """Map layer ``name``'s four banked images (w1 / w2 x card) as layer key ``layer`` (layout 2): expert e's
        pointer is its run in bank 0 of card e // 256's image (``banked_host.expert_runs``: offset (e % 256) runs).
        With ``banked``, a ``resolver`` maps a layer key to the image name (benchmarks: virtual layers)."""
        from models.demos.blackhole.nc95.tt import banked_host as BH

        regions, ptrs, bank = [], {}, None
        for kind in ("w1", "w2"):
            lay = BH.matrix_layout(kind, bits=self.bits)
            run = lay.U // BH.BANKS * lay.unit_bytes
            if run != expert_bytes(self.bits) // BH.BANKS or lay.bank_bytes != CARD_EXPERTS * run:
                raise CacheFormatError(f"banked {kind}: run {run}, bank {lay.bank_bytes} (expected {expert_bytes(self.bits) // BH.BANKS} per expert)")
            bases = []
            for card in range(NUM_EXPERTS // CARD_EXPERTS):
                path = BH.image_path(root, f"{name}.moe.{kind}", card)
                if Path(path).stat().st_size != lay.image_bytes:
                    raise CacheFormatError(f"{path}: {Path(path).stat().st_size} bytes, expected {lay.image_bytes}")
                base, _ = self._map(path, layer if not share_mappings else None)
                bases.append(base)
                regions.append((base, lay.image_bytes))
            ptrs[kind] = [bases[e // CARD_EXPERTS] + (e % CARD_EXPERTS) * run for e in range(NUM_EXPERTS)]
            bank = lay.bank_bytes
        slot = self._slot[layer]
        self._set_layer(slot, ptrs["w1"], ptrs["w2"])
        if self._lib.nc95_set_layer_layout2(self._handle, slot, 2, bank):
            raise RuntimeError(self._lib.nc95_last_error().decode())
        return regions

    def _create(self, threads, pin, spin_us) -> None:
        self._lock = threading.Lock()
        self._handle = None
        nthreads = default_threads() if threads is None else int(threads)
        if nthreads < 1:
            raise ValueError("threads must be >= 1")
        cpus = _spread_cpus(nthreads)[1:] if pin else []
        arr = (ctypes.c_int * max(1, len(cpus)))(*cpus)
        self._handle = self._lib.nc95_create(nthreads, arr, len(cpus), float(spin_us), len(self.layers))
        if not self._handle:
            raise RuntimeError(f"nc95_create failed: {self._lib.nc95_last_error().decode()}")

    def _map(self, path, key) -> tuple[int, int]:
        path = Path(path).resolve()
        k = (path, key)
        if k not in self._maps:
            size = ctypes.c_uint64(0)
            base = self._lib.nc95_map_file(self._handle, str(path).encode(), ctypes.byref(size), 0)
            if not base:
                raise RuntimeError(f"mapping {path} failed: {self._lib.nc95_last_error().decode()}")
            self._maps[k] = (base, size.value)
        return self._maps[k]

    def _set_layer(self, slot: int, w1: Sequence[int | None], w2: Sequence[int | None]) -> None:
        a = (ctypes.c_void_p * NUM_EXPERTS)(*w1)
        b = (ctypes.c_void_p * NUM_EXPERTS)(*w2)
        if self._lib.nc95_set_layer(self._handle, slot, a, b) or self._lib.nc95_set_layer_bits(self._handle, slot, self.bits):
            raise RuntimeError(f"nc95_set_layer failed: {self._lib.nc95_last_error().decode()}")

    def _populate(self, regions) -> None:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=8) as pool:
            errors = list(pool.map(lambda r: self._lib.nc95_populate(r[0], r[1]), regions))
        if any(errors):
            raise OSError(-next(e for e in errors if e), "MADV_POPULATE_READ of the expert tiles failed")

    @classmethod
    def from_pointers(cls, layer_pointers: Sequence[tuple[Sequence[int | None], Sequence[int | None]]],
                      threads: int | None = None, bits: int = 4, **kwargs) -> "Nc95CpuMoE":
        """Engine over caller-owned memory (tests): ``layer_pointers[i] = (w1_ptrs[512], w2_ptrs[512])``, each an
        expert's row-major tiles of this format (None: the expert is absent). The caller keeps the memory alive."""
        self = cls.__new__(cls)
        self._lib, self.bits = _lib(), bits
        self.layers = tuple(range(len(layer_pointers)))
        self._create(threads, kwargs.pop("pin", False), kwargs.pop("spin_us", 1000.0))
        if kwargs:
            self.close()
            raise TypeError(f"unexpected arguments {sorted(kwargs)}")
        self._slot = {layer: layer for layer in self.layers}
        self._maps = {}
        for layer, (w1, w2) in enumerate(layer_pointers):
            self._set_layer(layer, w1, w2)
        return self

    # -- runtime -------------------------------------------------------------------------------------------------
    def _live_handle(self) -> int:
        if not self._handle:
            raise RuntimeError("Nc95CpuMoE is closed")
        return self._handle

    @property
    def closed(self) -> bool:
        return not getattr(self, "_handle", None)

    @property
    def threads(self) -> int:
        with self._lock:
            return self._lib.nc95_threads(self._live_handle())

    def set_spin_us(self, spin_us: float) -> None:
        with self._lock:
            self._lib.nc95_set_spin_us(self._live_handle(), float(spin_us))

    def wake(self) -> None:
        with self._lock:
            self._lib.nc95_wake(self._live_handle())

    def set_prefetch(self, runs: int) -> None:
        """Software prefetch distance in 4-tile runs (default 2). Process-wide."""
        self._lib.nc95_set_prefetch(int(runs))

    def set_caller_idle_rows(self, rows: int) -> None:
        """Calls of at most ``rows`` rows run on the workers only (default 10; 0 = the caller always works).
        Process-wide; bitwise the same either way."""
        self._lib.nc95_set_caller_idle_rows(int(rows))

    def set_row_block(self, rows: int) -> None:
        """Most rows per register-blocked pass (1..12, default 12). Process-wide; bitwise the same."""
        self._lib.nc95_set_row_block(int(rows))

    def set_units(self, fine_max: int, fine_w1: int, fine_w2: int, coarse_w1: int, coarse_w2: int) -> None:
        """Work unit widths (process-wide; bitwise the same for any setting): calls of <= ``fine_max`` distinct experts
        use the fine widths. w1 width = 128-column groups per up unit (1/2/4/8), w2 width = output column groups per
        down quarter unit (1/2/3/6)."""
        self._lib.nc95_set_units(int(fine_max), int(fine_w1), int(fine_w2), int(coarse_w1), int(coarse_w2))

    def set_spans(self, w1_span: int, w2_span: int) -> None:
        """Most column groups read as one contiguous run per k tile inside a unit (w1 1/2, w2 1/2/3/6; defaults 1 / 1).
        Process-wide; bitwise the same for any setting."""
        self._lib.nc95_set_spans(int(w1_span), int(w2_span))

    def set_layer_layout(self, layer, layout: int, bank_bytes: int = 0) -> None:
        """Tile order of ``layer``'s expert pointers: 0 = the device cache's row-major TILE order (default), 1 =
        unit-major (``reference.to_unit_major``: each kernel unit's tiles contiguous), 2 = banked (``bank_bytes`` between
        banks; ``tt/banked_host``). Same bits in every layout."""
        with self._lock:
            if self._lib.nc95_set_layer_layout2(self._live_handle(), self._slot[layer], int(layout), int(bank_bytes)):
                raise RuntimeError(self._lib.nc95_last_error().decode())

    def set_layer_mask(self, layer, experts: Iterable[int] | None) -> None:
        """q38fn M5 C1 layer mask: ``experts`` of ``layer`` are computed on the device; calls skip them."""
        slot = self._slot[layer]
        mask = None
        if experts is not None:
            mask = torch.zeros(NUM_EXPERTS, dtype=torch.uint8)
            ids = torch.as_tensor(list(experts), dtype=torch.int64)
            if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= NUM_EXPERTS):
                raise ValueError("cached experts must lie in [0, 512)")
            mask[ids] = 1
        with self._lock:
            if self._lib.nc95_set_layer_mask(self._live_handle(), slot, None if mask is None else mask.data_ptr()):
                raise RuntimeError(self._lib.nc95_last_error().decode())

    def routed(self, layer, lat: torch.Tensor, indices: torch.Tensor, weights: torch.Tensor,
               miss: torch.Tensor | None = None, out: torch.Tensor | None = None, during=None) -> torch.Tensor:
        """The missed (row, slot) pairs' weighted expert sum ``[R, 768]`` fp32 (see the module docstring).

        ``during``: optional ``() -> None`` run on this thread while the workers compute an idle-caller call (R <=
        caller-idle rows, one kernel call), as q38fn's ``routed_packed(during=)``. Same bits either way."""
        slot = self._slot.get(layer)
        if slot is None:
            raise KeyError(f"layer {layer!r} is not mapped (mapped: {self.layers})")
        lc, ic, wc = _LAT_DTYPES.get(lat.dtype), _INDEX_DTYPES.get(indices.dtype), _W_DTYPES.get(weights.dtype)
        if lc is None or ic is None or wc is None:
            raise TypeError(f"unsupported dtypes lat={lat.dtype} indices={indices.dtype} weights={weights.dtype}")
        rows = lat.shape[0] if lat.dim() == 2 else -1
        if lat.dim() != 2 or lat.shape[1] != LAT or tuple(indices.shape) != (rows, TOP_K) or \
                tuple(weights.shape) != (rows, TOP_K) or (miss is not None and tuple(miss.shape) != (rows, TOP_K)):
            raise ValueError(f"expected lat [R, {LAT}], indices / weights / miss [R, {TOP_K}]")
        lat, indices, weights = lat.contiguous(), indices.contiguous(), weights.contiguous()
        if miss is not None:
            miss = miss.to(torch.uint8).contiguous()
        if out is None:
            out = torch.empty((rows, LAT), dtype=torch.float32)
        elif out.dtype != torch.float32 or tuple(out.shape) != (rows, LAT) or not out.is_contiguous():
            raise ValueError(f"out must be a contiguous fp32 [{rows}, {LAT}] tensor")
        with self._lock:
            handle = self._live_handle()
            started = time.perf_counter_ns()
            for start in range(0, rows, MAX_ROWS):
                n = min(MAX_ROWS, rows - start)
                rc = self._lib.nc95_routed(
                    handle, slot,
                    lat.data_ptr() + start * LAT * lat.element_size(), lc, n,
                    indices.data_ptr() + start * TOP_K * indices.element_size(), ic,
                    weights.data_ptr() + start * TOP_K * weights.element_size(), wc,
                    None if miss is None else miss.data_ptr() + start * TOP_K,
                    out.data_ptr() + start * LAT * 4,
                    int(during is not None and rows <= MAX_ROWS),
                )
                if rc < 0:
                    raise ValueError(f"Nc95CpuMoE.routed failed ({rc}): {self._lib.nc95_last_error().decode()}")
                if rc == 1:
                    try:
                        during()
                    finally:
                        self._lib.nc95_finish(handle)
            self.last_call_ns = (started, time.perf_counter_ns())
        return out

    def close(self) -> None:
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            handle, self._handle = self._handle, None
            if handle:
                self._lib.nc95_destroy(handle)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
