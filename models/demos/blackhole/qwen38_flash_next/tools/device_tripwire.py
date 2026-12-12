"""A tripwire on this process's ttnn device entry points: while armed, a call that could reach a device raises
:class:`DeviceTripwireError` before the call starts (PW3: nothing may touch device DRAM while the GDDR PHY is powered
down; [[2026-12-12 - power consumption scoping]]).

What it hooks (``install``):

- ``ttnn.decorators.FastOperation.__call__`` and ``ttnn.decorators.Operation.__call__``: every registered ttnn
  operation (C++ and Python ones: the ops, ``from_torch`` / ``to_torch`` / ``to_device`` / ``from_device``,
  ``copy_host_to_device_tensor`` / ``copy_device_to_host_tensor``, ``allocate_tensor_on_device``, ``deallocate``,
  ``reallocate``, ``clone``, ``generic_op``, ``ttnn.experimental.*`` ...), however the caller reached them.
- The native (non-operation) ttnn functions in :data:`NATIVE_DEVICE_CALLS` (trace replay and capture, events, queue
  synchronization, global semaphores and circular buffers, device open / close), patched on ``ttnn`` and on every
  loaded ``ttnn.*`` / ``models.*`` module that holds the same function object (``from ttnn import X`` copies).
- The ``ttnn.Tensor`` methods in :data:`TENSOR_DEVICE_METHODS` (``cpu``, ``to``, ``to_torch``, ``deallocate`` ...) and
  the ``ttnn.MeshDevice`` methods in :data:`MESH_DEVICE_METHODS` (``quiesce_devices``, sub-device managers, program
  cache clears ...).

Which calls count as "could reach a device": any whose arguments (positional, keyword, and the items of list / tuple
/ dict arguments, two levels deep) or bound tensor include a device-storage ``ttnn.Tensor``, a ``MeshDevice`` /
``Device``, a ``MeshEvent``, or a global semaphore / circular buffer. A host-only call (``from_torch`` without a
device, ``to_torch`` of a host tensor) passes: background host work (PLE rows, expert staging) is not device work.

``arm()`` first marks the wire armed, then waits until no other thread is inside a hooked call (each hooked call
counts itself in before it checks the flag), so after ``arm()`` returns no call that began before it can still be on
its way to the device. The arming thread itself, and any thread inside :meth:`DeviceTripwire.allowed`, passes (the
controller's own fence and wake).

C++-internal device work (an op's own sub-calls, destructors freeing buffers in the allocator) does not pass through
Python and is not hooked; the note's host audit covers it.
"""

from __future__ import annotations

import contextlib
import functools
import logging
import sys
import threading
import time
from typing import Any, Callable, Iterator

logger = logging.getLogger("vllm.qwen38_flash_next.idle_clock")

NATIVE_DEVICE_CALLS = (
    "_ttnn_execute_trace",
    "execute_trace",
    "begin_trace_capture",
    "end_trace_capture",
    "release_trace",
    "record_event",
    "wait_for_event",
    "event_synchronize",
    "synchronize_device",
    "create_global_semaphore",
    "reset_global_semaphore_value",
    "create_global_circular_buffer",
    "open_device",
    "open_mesh_device",
    "close_device",
    "close_mesh_device",
    "ReadDeviceProfiler",
    "DumpDeviceProfiler",
    "get_latest_programs_perf_data",
)
TENSOR_DEVICE_METHODS = (
    "cpu",
    "to",
    "to_torch",
    "to_torch_with_padded_shape",
    "to_numpy",
    "to_list",
    "item",
    "deallocate",
    "extract_shard",
    "reshape",
    "pad",
    "unpad",
    "pad_to_tile",
    "unpad_from_tile",
)
MESH_DEVICE_METHODS = (
    "quiesce_devices",
    "load_sub_device_manager",
    "clear_loaded_sub_device_manager",
    "create_sub_device_manager",
    "remove_sub_device_manager",
    "set_sub_device_stall_group",
    "reset_sub_device_stall_group",
    "create_submesh",
    "create_submeshes",
    "clear_program_cache",
    "disable_and_clear_program_cache",
)
_DEVICE_TYPE_NAMES = ("MeshDevice", "Device", "IDevice", "MeshEvent", "GlobalSemaphore", "GlobalCircularBuffer")


class DeviceTripwireError(RuntimeError):
    """A device call while the tripwire is armed (the GDDR PHY may be down): refused before it started."""


def default_is_device_object(value: Any) -> bool:
    name = type(value).__name__
    if name == "Tensor":
        try:
            return "DEVICE" in str(value.storage_type())
        except Exception:  # an unallocated / deallocated tensor: treat as device (the strict side)
            return True
    return name in _DEVICE_TYPE_NAMES


class DeviceTripwire:
    def __init__(self, is_device_object: Callable[[Any], bool] = default_is_device_object) -> None:
        self.is_device_object = is_device_object
        self.armed = False
        self.installed = False
        self.fired = 0
        self.fired_names: dict[str, int] = {}
        self.arms = 0
        self.arm_wait_s = 0.0
        self.arm_wait_max_s = 0.0
        self.hooked: list[str] = []
        self._restore: list[tuple[Any, str, Any]] = []
        self._tls = threading.local()
        self._inside: dict[int, int] = {}  # thread id -> depth inside hooked calls (only touched by that thread)
        self._arming_thread: int | None = None

    # -- the check ------------------------------------------------------------------------------------------------

    def _touches_device(self, bound: Any, args: tuple, kwargs: dict) -> bool:
        check = self.is_device_object
        if bound is not None and check(bound):
            return True
        for value in (*args, *kwargs.values()):
            if check(value):
                return True
            if isinstance(value, (list, tuple)):
                for item in value:
                    if check(item) or (isinstance(item, (list, tuple)) and any(check(x) for x in item)):
                        return True
            elif isinstance(value, dict):
                if any(check(x) for x in value.values()):
                    return True
        return False

    def _enter(self, name: str, bound: Any, args: tuple, kwargs: dict) -> None:
        ident = threading.get_ident()
        self._inside[ident] = self._inside.get(ident, 0) + 1  # counted in before the flag is read (see arm)
        if not self.armed or getattr(self._tls, "allowed", 0) or ident == self._arming_thread:
            return
        if self._touches_device(bound, args, kwargs):
            self._inside[ident] -= 1
            self.fired += 1
            self.fired_names[name] = self.fired_names.get(name, 0) + 1
            logger.error("device tripwire: %s called while the GDDR PHY may be down (refused)", name)
            raise DeviceTripwireError(f"{name}: a device call while the GDDR PHY may be down")

    def _exit(self) -> None:
        self._inside[threading.get_ident()] -= 1

    def _wrap(self, name: str, original: Callable[..., Any], method: bool) -> Callable[..., Any]:
        wire = self

        if method:

            @functools.wraps(original)
            def hooked(self_: Any, *args: Any, **kwargs: Any) -> Any:
                wire._enter(name, self_, args, kwargs)
                try:
                    return original(self_, *args, **kwargs)
                finally:
                    wire._exit()

        else:

            @functools.wraps(original)
            def hooked(*args: Any, **kwargs: Any) -> Any:
                wire._enter(name, None, args, kwargs)
                try:
                    return original(*args, **kwargs)
                finally:
                    wire._exit()

        hooked._device_tripwire = original  # type: ignore[attr-defined]
        return hooked

    def _operation_call(self, original: Callable[..., Any]) -> Callable[..., Any]:
        wire = self

        @functools.wraps(original)
        def hooked(op: Any, *args: Any, **kwargs: Any) -> Any:
            wire._enter(getattr(op, "python_fully_qualified_name", "ttnn operation"), None, args, kwargs)
            try:
                return original(op, *args, **kwargs)
            finally:
                wire._exit()

        hooked._device_tripwire = original  # type: ignore[attr-defined]
        return hooked

    # -- install ------------------------------------------------------------------------------------------------

    def install(self, ttnn: Any) -> list[str]:
        """Hook the entry points (idempotent); returns their names."""

        if self.installed:
            return self.hooked
        from ttnn import decorators

        for cls_name in ("FastOperation", "Operation"):
            cls = getattr(decorators, cls_name, None)
            if cls is not None and "__call__" in cls.__dict__:
                original = cls.__dict__["__call__"]
                setattr(cls, "__call__", self._operation_call(original))
                self._restore.append((cls, "__call__", original))
                self.hooked.append(f"ttnn.decorators.{cls_name}.__call__")
        holders = [
            module
            for name, module in list(sys.modules.items())
            if module is not None and (name == "ttnn" or name.startswith(("ttnn.", "models.")))
        ]
        for name in NATIVE_DEVICE_CALLS:
            original = getattr(ttnn, name, None)
            if original is None or getattr(original, "_device_tripwire", None) is not None:
                continue
            hooked = self._wrap(f"ttnn.{name}", original, method=False)
            for module in holders:
                namespace = getattr(module, "__dict__", {})
                for attr, value in list(namespace.items()):
                    if value is original:
                        setattr(module, attr, hooked)
                        self._restore.append((module, attr, original))
            self.hooked.append(f"ttnn.{name}")
        for cls_name, names in (("Tensor", TENSOR_DEVICE_METHODS), ("MeshDevice", MESH_DEVICE_METHODS)):
            cls = getattr(ttnn, cls_name)
            for name in names:
                original = cls.__dict__.get(name)
                if original is None:
                    continue
                setattr(cls, name, self._wrap(f"ttnn.{cls_name}.{name}", original, method=True))
                self._restore.append((cls, name, original))
                self.hooked.append(f"ttnn.{cls_name}.{name}")
        self.installed = True
        logger.info("device tripwire: %d entry points hooked: %s", len(self.hooked), ", ".join(self.hooked))
        return self.hooked

    def uninstall(self) -> None:
        for owner, attr, original in reversed(self._restore):
            setattr(owner, attr, original)
        self._restore = []
        self.installed = False
        self.armed = False

    # -- arming -------------------------------------------------------------------------------------------------

    def arm(self, timeout_s: float = 5.0) -> bool:
        """Armed, and no other thread inside a hooked call; False (and disarmed) when one stays inside past the
        timeout. The calling thread passes until :meth:`release_arming_thread`."""

        started = time.perf_counter()
        ident = threading.get_ident()
        self._arming_thread = ident
        self.armed = True
        while any(depth > 0 for thread, depth in list(self._inside.items()) if thread != ident):
            if time.perf_counter() - started > timeout_s:
                self.armed = False
                self._arming_thread = None
                return False
            time.sleep(0.0005)
        waited = time.perf_counter() - started
        self.arms += 1
        self.arm_wait_s += waited
        self.arm_wait_max_s = max(self.arm_wait_max_s, waited)
        return True

    def release_arming_thread(self) -> None:
        """From here the arming thread is checked like any other (the PHY is down)."""

        self._arming_thread = None

    def disarm(self) -> None:
        self.armed = False
        self._arming_thread = None

    @contextlib.contextmanager
    def allowed(self) -> Iterator[None]:
        """The controller's own device calls on this thread (fence, wake checks) pass while armed."""

        self._tls.allowed = getattr(self._tls, "allowed", 0) + 1
        try:
            yield
        finally:
            self._tls.allowed -= 1

    def summary(self) -> dict[str, Any]:
        return {
            "tripwire_fired": self.fired,
            "tripwire_fired_names": dict(self.fired_names),
            "tripwire_arms": self.arms,
            "tripwire_arm_wait_ms_max": round(1e3 * self.arm_wait_max_s, 3),
        }
