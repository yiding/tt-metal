# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""``Qwen38CpuMoE``: routed experts of offloaded MoE layers on the host CPU, from the BF4 cache bytes (decode).

    cpu = Qwen38CpuMoE(cache_root, layers=[...], threads=None)
    routed = cpu.routed(layer, hidden, indices, scores, out=None)
    #   hidden  [R, 2560] bf16/fp32 (post-norm MoE input), indices [R, 10] int (0..511), scores [R, 10] fp32/bf16
    #   returns [R, 2560] fp32 = sum_k scores[:, k] * expert_{indices[:, k]}(hidden)   (routed only), any R
    #   (one kernel call per MAX_ROWS = 128 rows: every distinct expert's bytes are read once per kernel call)

The packed group shards are mmapped read-only (page cache, shared with the prefill streamer); nothing is converted.
The kernel (``bf4_moe.cpp``) runs on its own persistent thread pool; the calling thread is worker 0 and the GIL is
released for the call. See the lab note ``2026-11-18 - q38fn cpu moe``.
"""

from __future__ import annotations

import ctypes
import time
import os
import threading
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import torch

from models.demos.blackhole.qwen38_flash_next.cpu import cache_format
from models.demos.blackhole.qwen38_flash_next.cpu.build import library_path
from models.demos.blackhole.qwen38_flash_next.manifests import require_reference_dims

HIDDEN = 2560
TOP_K = 10
NUM_EXPERTS = 512
DEFAULT_CALLER_IDLE_ROWS = 10  # bf4_moe.cpp: calls of <= 10 rows run on the workers only (D13: 2; D43: 10, MTP verify)
CALLER_IDLE_ROWS_ENV = "QWEN38_CPU_MOE_CALLER_IDLE_ROWS"  # override (0 = the caller always works)
DEFAULT_W2_MERGE = 1  # bf4_moe.cpp DEFAULT_W2_MERGE_PAIRS: merged down units for every call (D11)
DEFAULT_FINE_UNITS = 2  # bf4_moe.cpp DEFAULT_FINE_MAX_EXPERTS: DM1 fine units for calls of <= 2 distinct experts
DEFAULT_FINE_W01_PARTS, DEFAULT_FINE_W2_PARTS = 2, 1  # bf4_moe.cpp: gate/up sections in halves, down per column group
FINE_UNITS_ENV = "QWEN38_CPU_MOE_FINE_UNITS"  # 0 = off (the pre-DM1 schedule); bitwise the same either way
MAX_ROWS = 128  # rows per kernel call (bf4_moe.cpp MAX_ROWS); routed() splits larger R into such calls

_DT_F32, _DT_BF16, _DT_I16, _DT_I32, _DT_I64, _DT_U16 = range(6)
_HIDDEN_DTYPES = {torch.float32: _DT_F32, torch.bfloat16: _DT_BF16}
_SCORE_DTYPES = {torch.float32: _DT_F32, torch.bfloat16: _DT_BF16}
_INDEX_DTYPES = {torch.int16: _DT_I16, torch.int32: _DT_I32, torch.int64: _DT_I64}
if hasattr(torch, "uint16"):
    _INDEX_DTYPES[torch.uint16] = _DT_U16

_LIB = None


def fine_units_from_env() -> bool:
    """DM1: fine kernel units for few-expert calls (default on); ``QWEN38_CPU_MOE_FINE_UNITS=0`` keeps the pre-DM1
    schedule. Same bits either way; read once, when the library is first loaded."""

    value = os.environ.get(FINE_UNITS_ENV, "").strip().lower()
    if value in ("", "1", "on", "true", "yes"):
        return True
    if value in ("0", "off", "false", "no"):
        return False
    raise ValueError(f"{FINE_UNITS_ENV} must be 0 or 1, got {value!r}")


def _lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(str(library_path()))
        vp, i, d, u64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_double, ctypes.c_uint64
        lib.q38_last_error.restype = ctypes.c_char_p
        lib.q38_cpu_supported.restype = i
        lib.q38_create.argtypes = [i, ctypes.POINTER(i), i, d, i]
        lib.q38_create.restype = vp
        lib.q38_destroy.argtypes = [vp]
        lib.q38_threads.argtypes = [vp]
        lib.q38_threads.restype = i
        lib.q38_set_spin_us.argtypes = [vp, d]
        lib.q38_wake.argtypes = [vp]
        lib.q38_map_file.argtypes = [vp, ctypes.c_char_p, ctypes.POINTER(u64), i]
        lib.q38_map_file.restype = vp
        lib.q38_populate.argtypes = [vp, u64]
        lib.q38_populate.restype = i
        lib.q38_set_layer.argtypes = [vp, i, ctypes.POINTER(vp), ctypes.POINTER(vp)]
        lib.q38_set_layer.restype = i
        lib.q38_set_layer_banked.argtypes = [vp, i, ctypes.POINTER(vp), ctypes.POINTER(vp), i]
        lib.q38_set_layer_banked.restype = i
        lib.q38_routed.argtypes = [vp, i, vp, i, i, vp, i, vp, i, vp]
        lib.q38_routed.restype = i
        lib.q38_routed_packed.argtypes = [vp, i, vp, i, i, vp]
        lib.q38_routed_packed.restype = i
        lib.q38_routed_packed_async.argtypes = [vp, i, vp, i, i, vp]
        lib.q38_routed_packed_async.restype = i
        lib.q38_finish.argtypes = [vp]
        lib.q38_set_layer_mask.argtypes = [vp, i, vp]
        lib.q38_set_layer_mask.restype = i
        lib.q38_tile_image.argtypes = [vp, i, i, vp]
        lib.q38_tile_image.restype = i
        lib.q38_set_caller_idle_rows.argtypes = [i]
        lib.q38_caller_idle_rows.restype = i
        lib.q38_default_caller_idle_rows.restype = i
        if lib.q38_default_caller_idle_rows() != DEFAULT_CALLER_IDLE_ROWS:
            raise RuntimeError(
                f"bf4_moe DEFAULT_CALLER_IDLE_ROWS {lib.q38_default_caller_idle_rows()} != {DEFAULT_CALLER_IDLE_ROWS}"
            )
        rows = os.environ.get(CALLER_IDLE_ROWS_ENV, "").strip()
        if rows:
            lib.q38_set_caller_idle_rows(int(rows))
        lib.q38_set_prefetch.argtypes = [i]
        lib.q38_set_order.argtypes = [i]
        lib.q38_set_row_block.argtypes = [i]
        lib.q38_set_w2_merge.argtypes = [i]
        lib.q38_set_fine_units.argtypes = [i, i, i]
        lib.q38_default_fine_units.restype = i
        if lib.q38_default_fine_units() != DEFAULT_FINE_UNITS:
            raise RuntimeError(f"bf4_moe DEFAULT_FINE_MAX_EXPERTS {lib.q38_default_fine_units()} != {DEFAULT_FINE_UNITS}")
        if not fine_units_from_env():
            lib.q38_set_fine_units(0, 1, 0)
        lib.q38_max_rows.restype = i
        lib.q38_group_bytes.argtypes = [i]
        lib.q38_group_bytes.restype = u64
        lib.q38_tile_map.argtypes = [i, vp]
        lib.q38_tile_map.restype = i
        lib.q38_default_w2_merge.restype = i
        if lib.q38_default_w2_merge() != DEFAULT_W2_MERGE:
            raise RuntimeError(f"bf4_moe DEFAULT_W2_MERGE_PAIRS {lib.q38_default_w2_merge()} != {DEFAULT_W2_MERGE}")
        if lib.q38_max_rows() != MAX_ROWS:
            raise RuntimeError(f"bf4_moe MAX_ROWS {lib.q38_max_rows()} != {MAX_ROWS}")
        if not lib.q38_cpu_supported():
            raise RuntimeError("Qwen38CpuMoE needs AVX-512 F/BW/VBMI")
        _LIB = lib
    return _LIB


def kernel_tile_map(which: str) -> torch.Tensor:
    """The kernel's view of one expert's packed tiles in file order: ``[n_tiles, 3]`` (mat 0 gate / 1 up / 2 down,
    kt, nt), the same convention as the survey's packer LUT (``expert_tile_luts``)."""

    n = 3200 if which == "w0_w1" else 1600
    out = torch.empty((n, 3), dtype=torch.int32)
    got = _lib().q38_tile_map(0 if which == "w0_w1" else 1, out.data_ptr())
    assert got == n
    return out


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
    """One worker per physical core this process may run on (24 here), capped at CPUs - 2. The routed MoE is
    memory-bound: 20-24 workers already reach ~170 GB/s on this machine, and the SMT siblings stay free for the
    ttnn host/dispatch threads and torch."""

    cpus = os.sched_getaffinity(0)
    return max(1, min(_physical_cores(cpus), len(cpus) - 2))


def _spread_cpus(n: int) -> list[int]:
    """``n`` CPUs from this process's affinity set, one per physical core first (spread over the L3 domains), then
    SMT siblings."""

    allowed = sorted(os.sched_getaffinity(0))
    by_core: dict[tuple[int, int], list[int]] = {}
    for cpu in allowed:
        base = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            key = (int((base / "physical_package_id").read_text()), int((base / "core_id").read_text()))
        except (OSError, ValueError):
            key = (0, cpu)
        by_core.setdefault(key, []).append(cpu)
    cores = [sorted(cpus) for _, cpus in sorted(by_core.items())]
    order = [c[0] for c in cores] + [cpu for c in cores for cpu in c[1:]]
    return order[:n]


class Qwen38CpuMoE:
    """Routed experts of selected MoE layers on the CPU, reading the BF4 group (or U16 pair) shards in place.

    Args:
        cache_root: root of the BF4 cache (see ``cache_format.resolve_layer`` for the layouts understood).
        layers: flat MoE layer numbers to map (0..47 backbone, 48 the MTP layer; T4's convention).
        threads: worker threads including the caller (default ``default_threads()``).
        pin: pin workers 1..n-1 to CPUs (one per core first; the caller, worker 0, is never pinned). Off by
            default: pinned workers cannot dodge other busy threads, and on a shared machine that costs far more
            (p90 token 20-35 ms at 40-46 pinned workers) than it gains.
        spin_us: how long idle workers spin before sleeping on a futex. A call that finds them asleep pays the wake-up
            (tens of µs); ``wake()`` restarts the spin ahead of an expected call.
        populate: prefault the group shards' page tables at construction (MADV_POPULATE_READ, 8 threads; reads the
            files into the page cache if needed: ~69 GB for all 49 layers), so decode never takes page faults.
        resolver: ``layer -> cache_format.LayerShards``, overriding the directory layout lookup.
        layout: ``"groups"`` or ``"pairs"`` (U16): refuse a cache of the other layout (default: whatever the files and
            the cache's ``identity.json`` say; both layouts compute the same bits).
        share_mappings: map each file once (default). False maps it once per layer that uses it (benchmarks that
            stand in a few real layers for many distinct ones).
    """

    def __init__(
        self,
        cache_root: str | Path | None,
        layers: Iterable[int],
        threads: int | None = None,
        *,
        pin: bool = False,
        spin_us: float = 1000.0,
        populate: bool = True,
        resolver: Callable[[int], cache_format.LayerShards] | None = None,
        share_mappings: bool = True,
        layout: str | None = None,
    ):
        require_reference_dims(
            "cpu/moe.py CPU MoE", "cpu/cache_format.py packed group shapes (hidden 2560, intermediate 640)"
        )
        self._lib = _lib()
        self.layers = tuple(int(layer) for layer in layers)
        if len(set(self.layers)) != len(self.layers):
            raise ValueError(f"duplicate layers: {self.layers}")
        self._create(threads, pin, spin_us)
        self._slot = {layer: i for i, layer in enumerate(self.layers)}
        self._maps: dict[object, tuple[int, int]] = {}
        self._share_mappings = share_mappings
        resolve = resolver or (lambda layer: cache_format.resolve_layer(cache_root, layer, layout=layout))
        try:
            regions = []
            for layer in self.layers:
                regions += self._register(layer, resolve(layer))
            if populate:
                self._populate(regions)
        except BaseException:
            self.close()
            raise

    # -- setup -----------------------------------------------------------------------------------------------------

    def _create(self, threads: int | None, pin: bool, spin_us: float) -> None:
        # Serializes routed/close/knobs: one call at a time per engine (the C++ plan is single-call), and close()
        # never frees the engine under a running call.
        self._lock = threading.Lock()
        self._handle = None
        nthreads = default_threads() if threads is None else int(threads)
        if nthreads < 1:
            raise ValueError("threads must be >= 1")
        # worker i (1..n-1) is pinned to cpus[i-1]; the caller (worker 0) keeps the first CPU of the spread order
        cpus = _spread_cpus(nthreads)[1:] if pin else []
        cpu_array = (ctypes.c_int * max(1, len(cpus)))(*cpus)
        self._handle = self._lib.q38_create(nthreads, cpu_array, len(cpus), float(spin_us), len(self.layers))
        if not self._handle:
            raise RuntimeError(f"q38_create failed: {self._lib.q38_last_error().decode()}")

    def _map(self, path: Path, layer: int) -> tuple[int, int]:
        path = Path(path).resolve()
        key = path if self._share_mappings else (path, layer)
        if key not in self._maps:
            size = ctypes.c_uint64(0)
            base = self._lib.q38_map_file(self._handle, str(path).encode(), ctypes.byref(size), 0)
            if not base:
                raise RuntimeError(f"mapping {path} failed: {self._lib.q38_last_error().decode()}")
            self._maps[key] = (base, size.value)
        return self._maps[key]

    def _pointer(self, ref: cache_format.GroupShardRef, expected: int, layer: int) -> int:
        if ref.size != expected:
            raise cache_format.CacheFormatError(f"{ref.path}: group shard of {ref.size} bytes, expected {expected}")
        base, size = self._map(ref.path, layer)
        if ref.offset < 0 or ref.offset + ref.size > size:
            raise cache_format.CacheFormatError(f"{ref.path}: group shard {ref.offset}+{ref.size} outside the file")
        return base + ref.offset

    def _register(self, layer: int, shards: cache_format.LayerShards) -> list[tuple[int, int]]:
        """Map and register a layer's groups (group or pair shards: ``shards.bank_experts``); returns the (address,
        size) regions they occupy."""

        if len(shards.w0_w1) != 4 or len(shards.w2) != 4:
            raise cache_format.CacheFormatError(f"layer {layer}: need 4 W0/W1 and 4 W2 group shards")
        sizes = (self._lib.q38_group_bytes(0), self._lib.q38_group_bytes(1))
        regions = []
        for name, size, refs in (("w0_w1", sizes[0], shards.w0_w1), ("w2", sizes[1], shards.w2)):
            if any(ref.size != size for ref in refs):
                raise cache_format.CacheFormatError(f"layer {layer}: {name} group of other than {size} bytes")
            for path, offset, length in shards.regions(name):
                regions.append((self._pointer(cache_format.GroupShardRef(path, offset, length), length, layer), length))
        w01 = [self._map(ref.path, layer)[0] + ref.offset for ref in shards.w0_w1]
        w2 = [self._map(ref.path, layer)[0] + ref.offset for ref in shards.w2]
        if self._lib.q38_set_layer_banked(
            self._handle,
            self._slot[layer],
            (ctypes.c_void_p * 4)(*w01),
            (ctypes.c_void_p * 4)(*w2),
            int(shards.bank_experts),
        ):
            raise RuntimeError(f"q38_set_layer failed: {self._lib.q38_last_error().decode()}")
        return regions

    def _populate(self, regions: list[tuple[int, int]]) -> None:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=8) as pool:
            errors = list(pool.map(lambda r: self._lib.q38_populate(r[0], r[1]), regions))
        if any(errors):
            raise OSError(-next(e for e in errors if e), "MADV_POPULATE_READ of the BF4 group shards failed")

    @classmethod
    def from_pointers(
        cls,
        layer_pointers: Sequence[tuple[Sequence[int], Sequence[int]]],
        threads: int | None = None,
        **kwargs,
    ) -> "Qwen38CpuMoE":
        """Engine over caller-owned memory (tests/benchmarks): ``layer_pointers[i] = (w01_ptrs[4], w2_ptrs[4])`` for
        layer i (each group's bank-0 chunk; ``bank_experts=256`` for groups inside pair shards). The caller keeps the
        memory alive."""

        self = cls.__new__(cls)
        self._lib = _lib()
        self.layers = tuple(range(len(layer_pointers)))
        bank_experts = int(kwargs.pop("bank_experts", 128))
        self._create(threads, kwargs.pop("pin", False), kwargs.pop("spin_us", 1000.0))
        if kwargs:
            self.close()
            raise TypeError(f"unexpected arguments {sorted(kwargs)}")
        self._slot = {layer: layer for layer in self.layers}
        self._maps = {}
        for layer, (w01p, w2p) in enumerate(layer_pointers):
            w01 = (ctypes.c_void_p * 4)(*w01p)
            w2 = (ctypes.c_void_p * 4)(*w2p)
            if self._lib.q38_set_layer_banked(self._handle, layer, w01, w2, bank_experts) != 0:
                error = self._lib.q38_last_error().decode()
                self.close()
                raise RuntimeError(error)
        return self

    # -- runtime ---------------------------------------------------------------------------------------------------

    def _live_handle(self) -> int:
        """The engine handle; raises once closed (callers hold ``self._lock``)."""

        handle = self._handle
        if not handle:
            raise RuntimeError("Qwen38CpuMoE is closed")
        return handle

    @property
    def closed(self) -> bool:
        return not getattr(self, "_handle", None)

    @property
    def threads(self) -> int:
        with self._lock:
            return self._lib.q38_threads(self._live_handle())

    def set_spin_us(self, spin_us: float) -> None:
        with self._lock:
            self._lib.q38_set_spin_us(self._live_handle(), float(spin_us))

    def set_prefetch(self, tile_rows: int) -> None:
        """Software prefetch distance in packed tile rows (2304 B each; default 2, 0 = hardware prefetch only).
        Process-wide."""

        self._lib.q38_set_prefetch(int(tile_rows))

    def set_w2_merge(self, min_pairs: int) -> None:
        """Down-projection work units: one per (expert, ring core) instead of per (expert, ring core, column group)
        for calls with at least ``min_pairs`` (expert, row) pairs (default ``DEFAULT_W2_MERGE`` = 1: every call; 0 =
        never). Process-wide. Results are bitwise independent of it."""

        self._lib.q38_set_w2_merge(int(min_pairs))

    def set_fine_units(
        self, max_experts: int, w01_parts: int = DEFAULT_FINE_W01_PARTS, w2_parts: int = DEFAULT_FINE_W2_PARTS
    ) -> None:
        """DM1 fine units (process-wide, like set_w2_merge): calls of at most ``max_experts`` distinct experts (0 =
        never) split gate/up sections into ``w01_parts`` (1 / 2 / 4) and down column groups into ``w2_parts`` (0 merged
        per ring core / 1 / 2 / 4). Bitwise the same whatever the setting."""

        self._lib.q38_set_fine_units(int(max_experts), int(w01_parts), int(w2_parts))

    def set_order(self, mode: int) -> None:
        """Work unit order: -1 auto (default: 2 for calls with >= 64 (expert, row) pairs, else 0), 0 largest first,
        1 expert-major, 2 balanced (largest first, compute-heavy and memory-heavy units interleaved). Process-wide."""

        self._lib.q38_set_order(int(mode))

    def set_caller_idle_rows(self, rows: int) -> None:
        """Calls of at most ``rows`` rows run on the workers only, the caller waits (default
        ``DEFAULT_CALLER_IDLE_ROWS`` = 10, or ``QWEN38_CPU_MOE_CALLER_IDLE_ROWS``; 0 = the caller always works).
        Process-wide. Results are bitwise independent of it."""

        self._lib.q38_set_caller_idle_rows(int(rows))

    def set_row_block(self, rows: int) -> None:
        """Most rows per register-blocked pass over an expert's tiles (1..12, default 12; 3 = the original blocking).
        Process-wide. Results are bitwise independent of it."""

        self._lib.q38_set_row_block(int(rows))

    def wake(self) -> None:
        """Wake sleeping workers so they spin (``spin_us``) in time for the next ``routed`` call."""

        # Under the lock like everything that touches the engine: from another thread during a routed() call it
        # just waits for that call (which wakes the workers anyway); it can never touch a closed engine.
        with self._lock:
            self._lib.q38_wake(self._live_handle())

    def set_layer_mask(self, layer: int, experts: Iterable[int] | None) -> None:
        """M5 C1 (expert cache prototype): ``experts`` of ``layer`` are computed elsewhere (the device's cache slot):
        the layer's calls drop their ``(row, k)`` entries and return the routed sum of the other experts only. None or
        empty clears the mask."""

        slot = self._slot.get(layer)
        if slot is None:
            raise KeyError(f"layer {layer} is not mapped (mapped: {self.layers})")
        mask = None
        if experts is not None:
            table = torch.zeros(512, dtype=torch.uint8)
            ids = torch.as_tensor(list(experts), dtype=torch.int64)
            if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= 512):
                raise ValueError("cached experts must lie in [0, 512)")
            table[ids] = 1
            mask = table
        with self._lock:
            handle = self._live_handle()
            rc = self._lib.q38_set_layer_mask(handle, slot, None if mask is None else mask.data_ptr())
            if rc != 0:
                raise RuntimeError(f"q38_set_layer_mask failed: {self._lib.q38_last_error().decode()}")

    def routed(
        self,
        layer: int,
        hidden: torch.Tensor,
        indices: torch.Tensor,
        scores: torch.Tensor,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Score-weighted sum of the top-k routed experts' outputs, ``[R, 2560]`` fp32 (no shared expert)."""

        slot = self._slot.get(layer)
        if slot is None:
            raise KeyError(f"layer {layer} is not mapped (mapped: {self.layers})")
        hidden_code = _HIDDEN_DTYPES.get(hidden.dtype)
        index_code = _INDEX_DTYPES.get(indices.dtype)
        score_code = _SCORE_DTYPES.get(scores.dtype)
        if hidden_code is None or index_code is None or score_code is None:
            raise TypeError(
                f"unsupported dtypes hidden={hidden.dtype} indices={indices.dtype} scores={scores.dtype} "
                "(hidden fp32/bf16, indices int16/int32/int64, scores fp32/bf16)"
            )
        rows = hidden.shape[0] if hidden.dim() == 2 else -1
        if (
            hidden.dim() != 2
            or hidden.shape[1] != HIDDEN
            or tuple(indices.shape) != (rows, TOP_K)
            or tuple(scores.shape) != (rows, TOP_K)
        ):
            raise ValueError(
                f"expected hidden [R, {HIDDEN}], indices/scores [R, {TOP_K}], got {tuple(hidden.shape)}, "
                f"{tuple(indices.shape)}, {tuple(scores.shape)}"
            )
        if hidden.device.type != "cpu" or indices.device.type != "cpu" or scores.device.type != "cpu":
            raise ValueError("Qwen38CpuMoE inputs must be CPU tensors")
        if not hidden.is_contiguous():
            hidden = hidden.contiguous()
        if not indices.is_contiguous():
            indices = indices.contiguous()
        if not scores.is_contiguous():
            scores = scores.contiguous()
        if out is None:
            out = torch.empty((rows, HIDDEN), dtype=torch.float32)
        elif out.dtype != torch.float32 or tuple(out.shape) != (rows, HIDDEN) or not out.is_contiguous():
            raise ValueError(f"out must be a contiguous fp32 [{rows}, {HIDDEN}] tensor")
        # A row's result does not depend on the other rows of its call (bitwise), so splitting R > MAX_ROWS into
        # several kernel calls only costs re-reading the experts the blocks share.
        with self._lock:
            handle = self._live_handle()
            for start in range(0, rows, MAX_ROWS):
                n = min(MAX_ROWS, rows - start)
                rc = self._lib.q38_routed(
                    handle,
                    slot,
                    hidden.data_ptr() + start * HIDDEN * hidden.element_size(),
                    hidden_code,
                    n,
                    indices.data_ptr() + start * TOP_K * indices.element_size(),
                    index_code,
                    scores.data_ptr() + start * TOP_K * scores.element_size(),
                    score_code,
                    out.data_ptr() + start * HIDDEN * 4,
                )
                if rc != 0:
                    raise ValueError(f"Qwen38CpuMoE.routed failed ({rc}): {self._lib.q38_last_error().decode()}")
        return out

    def routed_packed(self, layer: int, bits: torch.Tensor, out: torch.Tensor, during=None) -> torch.Tensor:
        """``routed`` straight from a host-routed readback (``ttnn/moe.py`` ``HOST_ROUTED_READBACK_WIDTH`` rows of
        16-bit words: hidden bf16 bits x 2560, scores bf16 bits x 10, expert ids x 10, padding), without unpacking it:
        bitwise the same as ``routed(layer, *unpack_host_routed_readback(bits, rows), out=out)``.

        ``bits``: a contiguous CPU int16 / uint16 tensor whose last dimension is the row width (``rows`` = numel /
        width); ``out``: contiguous fp32 ``[rows, 2560]``, written in place and returned. Lean checks only (the decode
        cut's hot path).

        ``during`` (D13): an optional ``() -> None`` called at most once while the CPU MoE workers compute an idle-caller
        call (``set_caller_idle_rows``; a single kernel call), on this thread; not called for other calls. The result
        is the same either way."""

        slot = self._slot.get(layer)
        if slot is None:
            raise KeyError(f"layer {layer} is not mapped (mapped: {self.layers})")
        if bits.element_size() != 2 or bits.device.type != "cpu" or not bits.is_contiguous():
            raise ValueError("routed_packed: bits must be a contiguous CPU 16-bit tensor")
        width = int(bits.shape[-1])
        rows = bits.numel() // width if width else 0
        if out.dtype != torch.float32 or out.numel() != rows * HIDDEN or not out.is_contiguous():
            raise ValueError(f"out must be a contiguous fp32 [{rows}, {HIDDEN}] tensor")
        with self._lock:
            handle = self._live_handle()
            started = time.perf_counter_ns()
            if during is not None and 0 < rows <= MAX_ROWS:
                rc = self._lib.q38_routed_packed_async(handle, slot, bits.data_ptr(), rows, width, out.data_ptr())
                if rc < 0:
                    raise ValueError(
                        f"Qwen38CpuMoE.routed_packed failed ({rc}): {self._lib.q38_last_error().decode()}"
                    )
                if rc == 1:
                    try:
                        during()
                    finally:
                        self._lib.q38_finish(handle)
                self.last_call_ns = (started, time.perf_counter_ns())
                return out
            for start in range(0, rows, MAX_ROWS):
                n = min(MAX_ROWS, rows - start)
                rc = self._lib.q38_routed_packed(
                    handle, slot, bits.data_ptr() + start * width * 2, n, width, out.data_ptr() + start * HIDDEN * 4
                )
                if rc != 0:
                    raise ValueError(
                        f"Qwen38CpuMoE.routed_packed failed ({rc}): {self._lib.q38_last_error().decode()}"
                    )
            self.last_call_ns = (started, time.perf_counter_ns())
        return out

    def close(self) -> None:
        """Stop and join the workers, then free the engine and unmap the cache. Idempotent; waits for a running
        ``routed`` call (from another thread) to finish. Any use afterwards raises ``RuntimeError``."""

        lock = getattr(self, "_lock", None)
        if lock is None:  # construction failed before the engine existed
            return
        with lock:
            handle, self._handle = self._handle, None
            if handle:
                self._lib.q38_destroy(handle)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
