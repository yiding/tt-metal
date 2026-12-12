"""Stage 2 retention check (debug, off by default): checksums of the serving process's device tensors right before the
GDDR PHY goes down (after the fence) and right after it comes back (before the step), compared tensor by tensor.

Switch: ``QWEN38_IDLE_CHECKSUM=<control file>``. Each idle reads the control file: missing or empty = no check this
cycle; ``sample`` = a rotating sample (``QWEN38_IDLE_CHECKSUM_MB`` per category, default 128 MiB, categories
``kv`` / ``expert`` / ``other`` by attribute path); ``full`` = every device tensor found. The tensors are found by
walking ``__dict__`` attributes and containers from the root object (no property access, no calls). Readback is per
device shard (``ttnn.get_device_tensors`` then ``to_torch``), checksummed with CRC32 over the bytes. ``to_torch``
unpacks block-float shards to float, so tensors whose unpacked shard would exceed ``QWEN38_IDLE_CHECKSUM_MAX_MB``
(default 2048) are skipped and counted (``checksum_skipped_gib``): the coverage is reported, not assumed.

Counters (``summary``): checks, tensors and bytes compared, mismatches (with names), time before / after.
"""

from __future__ import annotations

import logging
import os
import time
import functools
import types
import zlib
from typing import Any

import torch

logger = logging.getLogger("vllm.qwen38_flash_next.idle_clock")

CHECKSUM_ENV = "QWEN38_IDLE_CHECKSUM"
CHECKSUM_MB_ENV = "QWEN38_IDLE_CHECKSUM_MB"
_MAX_OBJECTS = 400_000
_MAX_DEPTH = 32


def _category(path: str) -> str:
    lowered = path.lower()
    if "expert" in lowered:
        return "expert"
    if "kv" in lowered or "page" in lowered or "cache" in lowered:
        return "kv"
    return "other"


def find_device_tensors(root: Any, ttnn: Any) -> list[tuple[str, Any]]:
    """(path, tensor) for every allocated device-storage ttnn.Tensor reachable through __dict__ / containers."""

    found: dict[int, tuple[str, Any]] = {}
    seen: set[int] = set()
    stack: list[tuple[str, Any, int]] = [("root", root, 0)]
    tensor_type = ttnn.Tensor
    while stack and len(seen) < _MAX_OBJECTS:
        path, value, depth = stack.pop()
        if id(value) in seen or depth > _MAX_DEPTH:
            continue
        seen.add(id(value))
        if isinstance(value, tensor_type):
            try:
                if "DEVICE" in str(value.storage_type()) and value.is_allocated():
                    found.setdefault(id(value), (path, value))
            except Exception:
                pass
            continue
        if isinstance(value, (str, bytes, int, float, bool, type(None))):
            continue
        if isinstance(value, functools.partial):
            stack.append((f"{path}.func", value.func, depth + 1))
            for index, item in enumerate(value.args):
                stack.append((f"{path}.args[{index}]", item, depth + 1))
            for key, item in value.keywords.items():
                stack.append((f"{path}.kw[{key}]", item, depth + 1))
            continue
        if isinstance(value, types.MethodType):
            stack.append((f"{path}.__self__", value.__self__, depth + 1))
            continue
        if isinstance(value, types.FunctionType):
            if (value.__module__ or "").startswith("models."):
                for index, cell in enumerate(value.__closure__ or ()):
                    try:
                        stack.append((f"{path}.<cell{index}>", cell.cell_contents, depth + 1))
                    except ValueError:  # an empty cell
                        pass
            continue
        if isinstance(value, dict):
            for key, item in list(value.items()):
                stack.append((f"{path}[{key!r}]"[:200], item, depth + 1))
        elif isinstance(value, (list, tuple, set, frozenset)):
            for index, item in enumerate(list(value)):
                stack.append((f"{path}[{index}]", item, depth + 1))
        else:
            module = type(value).__module__ or ""
            if not module.startswith(("models.", "vllm_tt", "tt_vllm")):
                continue  # only the model's own objects (no torch / vLLM internals)
            namespace = getattr(value, "__dict__", None)
            if isinstance(namespace, dict):
                for key, item in list(namespace.items()):
                    stack.append((f"{path}.{key}", item, depth + 1))
            for slot in getattr(type(value), "__slots__", ()) or ():
                if isinstance(slot, str) and hasattr(value, slot):
                    stack.append((f"{path}.{slot}", getattr(value, slot), depth + 1))
    return sorted(found.values(), key=lambda pair: pair[0])


def _unpacked_shard_bytes(tensor: Any) -> int:
    try:
        return int(tensor.logical_volume()) * 4 // max(1, len(tensor.devices()))
    except Exception:
        return 0


def _nbytes(tensor: Any) -> int:
    try:
        return int(tensor.logical_volume()) * int(tensor.element_size())
    except Exception:
        return 0


class IdleChecksum:
    def __init__(self, root: Any, control_path: str, budget_mb: float = 128.0, max_mb: float = 2048.0) -> None:
        import ttnn

        self.ttnn = ttnn
        self.root = root
        self.control_path = control_path
        self.budget = int(budget_mb * 2**20)
        self.max_unpacked = int(max_mb * 2**20)
        self.skipped_bytes = 0
        self.read_errors = 0
        self.found_by_category: dict[str, int] = {}
        self.cursor = {"kv": 0, "expert": 0, "other": 0}
        self.pending: list[tuple[str, Any, list[int]]] | None = None
        self.mode = ""
        self.checks = 0
        self.full_checks = 0
        self.tensors = 0
        self.bytes = 0
        self.mismatches = 0
        self.mismatch_names: list[str] = []
        self.before_s = 0.0
        self.before_max_s = 0.0
        self.after_s = 0.0
        self.after_max_s = 0.0
        self.found_tensors = 0
        self.found_bytes = 0

    def _mode(self) -> str:
        try:
            with open(self.control_path) as handle:
                return handle.read().strip()
        except OSError:
            return ""

    def _sums(self, tensor: Any) -> list[int]:
        out = []
        for shard in self.ttnn.get_device_tensors(tensor):
            host = self.ttnn.to_torch(shard).contiguous()
            out.append(zlib.crc32(host.reshape(-1).view(torch.uint8).numpy()))
        return out

    def _select(self, tensors: list[tuple[str, Any]]) -> list[tuple[str, Any]]:
        too_big = [pair for pair in tensors if _unpacked_shard_bytes(pair[1]) > self.max_unpacked]
        self.skipped_bytes = sum(_nbytes(tensor) for _, tensor in too_big)
        tensors = [pair for pair in tensors if _unpacked_shard_bytes(pair[1]) <= self.max_unpacked]
        if self.mode == "full":
            return tensors
        chosen = []
        for category in ("kv", "expert", "other"):
            group = [pair for pair in tensors if _category(pair[0]) == category]
            if not group:
                continue
            spent = 0
            start = self.cursor[category] % len(group)
            for step in range(len(group)):
                path, tensor = group[(start + step) % len(group)]
                size = _nbytes(tensor)
                if spent and spent + size > self.budget:
                    self.cursor[category] = start + step
                    break
                if size > 4 * self.budget:
                    continue  # too big for a sample (full mode covers it)
                chosen.append((path, tensor))
                spent += size
            else:
                self.cursor[category] = start + len(group)
        return chosen

    def before(self) -> None:
        """After the fence, before the PHY goes down (controller thread, tripwire allowance held)."""

        self.pending = None
        self.mode = self._mode()
        if self.mode not in ("sample", "full"):
            return
        started = time.perf_counter()
        tensors = find_device_tensors(self.root, self.ttnn)
        self.found_tensors = len(tensors)
        self.found_bytes = sum(_nbytes(tensor) for _, tensor in tensors)
        self.found_by_category = {}
        for path, tensor in tensors:
            category = _category(path)
            self.found_by_category[category] = self.found_by_category.get(category, 0) + _nbytes(tensor)
        self.pending = []
        for path, tensor in self._select(tensors):
            try:
                self.pending.append((path, tensor, self._sums(tensor)))
            except Exception as error:  # an unreadable tensor is skipped and counted, never blocks the idle
                self.read_errors += 1
                if self.read_errors <= 5:
                    logger.warning("idle checksum: cannot read %s: %s", path, error)
        spent = time.perf_counter() - started
        self.before_s += spent
        self.before_max_s = max(self.before_max_s, spent)
        logger.info(
            "idle checksum: %s, %d tensors (%.1f MiB) of %d (%.1f MiB) in %.0f ms",
            self.mode,
            len(self.pending),
            sum(_nbytes(t) for _, t, _ in self.pending) / 2**20,
            self.found_tensors,
            self.found_bytes / 2**20,
            1e3 * spent,
        )

    def after(self) -> None:
        """After the wake, before the step (step thread, disarmed)."""

        pending, self.pending = self.pending, None
        if not pending:
            return
        started = time.perf_counter()
        bad = []
        for path, tensor, sums in pending:
            try:
                now = self._sums(tensor)
            except Exception as error:
                self.read_errors += 1
                logger.warning("idle checksum: cannot re-read %s: %s", path, error)
                continue
            if now != sums:
                bad.append(path)
            self.bytes += _nbytes(tensor)
        spent = time.perf_counter() - started
        self.after_s += spent
        self.after_max_s = max(self.after_max_s, spent)
        self.checks += 1
        self.full_checks += self.mode == "full"
        self.tensors += len(pending)
        if bad:
            self.mismatches += len(bad)
            self.mismatch_names.extend(bad[:20])
            logger.error("idle checksum: MISMATCH after the PHY wake in %d tensors: %s", len(bad), bad[:20])
        logger.info("idle checksum (cumulative): %s", self.summary())

    def summary(self) -> dict[str, Any]:
        return {
            "checksum_checks": self.checks,
            "checksum_full_checks": self.full_checks,
            "checksum_tensors": self.tensors,
            "checksum_gib": round(self.bytes / 2**30, 3),
            "checksum_mismatches": self.mismatches,
            "checksum_mismatch_names": self.mismatch_names[:20],
            "checksum_found_tensors": self.found_tensors,
            "checksum_found_gib": round(self.found_bytes / 2**30, 2),
            "checksum_skipped_gib": round(self.skipped_bytes / 2**30, 2),
            "checksum_found_gib_by_category": {k: round(v / 2**30, 2) for k, v in self.found_by_category.items()},
            "checksum_read_errors": self.read_errors,
            "checksum_before_ms_max": round(1e3 * self.before_max_s, 1),
            "checksum_after_ms_max": round(1e3 * self.after_max_s, 1),
        }


def checksum_from_env(root: Any, environ: Any = None) -> IdleChecksum | None:
    environ = os.environ if environ is None else environ
    control = environ.get(CHECKSUM_ENV, "").strip()
    if not control:
        return None
    return IdleChecksum(
        root, control, float(environ.get(CHECKSUM_MB_ENV, "128")), float(environ.get("QWEN38_IDLE_CHECKSUM_MAX_MB", "2048"))
    )
