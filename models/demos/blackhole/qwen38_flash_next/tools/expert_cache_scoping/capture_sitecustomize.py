"""D33 routing capture overlay (PYTHONPATH prefix; env Q38_D33_OUT=dir). No model-code change.

Patches, when the target module loads:
- ttnn.hybrid.Qwen38HybridRoutedCPU.packed / __call__ (every host-routed cut: decode, MTP verify, chunk prefill): records
  [t_ns, layer, rows, call_ns, kernel_ns] and the [rows, 10] expert ids (int16).
- ttnn.hybrid.Qwen38HybridExperts.place: the residency plan; keeps the mesh for DRAM-free samples (every
  Q38_D33_DRAM_EVERY routed calls, default 20000: free bytes per device + largest contiguous per bank).
- ttnn.mtp_v2.Qwen38TTNNMTPChain.complete_pass: per lane pass: t0/t1, lane, chain id, start position, R tokens,
  accepted, committed count, finished.
Files: <dir>/calls-<pid>-<n>.npz (header int64 [N,5], ids int16 [sum rows,10]), <dir>/events-<pid>.jsonl (plan, passes,
dram). Flushed every 5 s by a daemon thread and at exit."""
import atexit
import functools
import importlib.abc
import importlib.util
import json
import os
import sys
import threading
import time

OUT = os.environ.get("Q38_D33_OUT")
P = "models.demos.blackhole.qwen38_flash_next."
TARGETS = {P + "ttnn.hybrid", P + "ttnn.mtp_v2"}
DRAM_EVERY = int(os.environ.get("Q38_D33_DRAM_EVERY", "20000"))
_lock = threading.Lock()
_hdr, _ids, _events = [], [], []
_seq = [0]
_ncalls = [0]
_mesh = [None]


def _flush():
    with _lock:
        hdr, ids, ev = _hdr[:], _ids[:], _events[:]
        _hdr.clear(); _ids.clear(); _events.clear()
        n = _seq[0]; _seq[0] += 1
    if hdr:
        import numpy as np

        np.savez(os.path.join(OUT, f"calls-{os.getpid()}-{n:05d}.npz"), hdr=np.asarray(hdr, dtype=np.int64),
                 ids=np.concatenate(ids, axis=0))
    if ev:
        with open(os.path.join(OUT, f"events-{os.getpid()}.jsonl"), "a") as f:
            for e in ev:
                f.write(json.dumps(e) + "\n")


def _event(e):
    with _lock:
        _events.append(e)


def _dram():
    mesh = _mesh[0]
    if mesh is None:
        return
    try:
        import ttnn
        view = ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM)
        _event(["dram", time.perf_counter_ns(), int(view.num_banks), int(view.total_bytes_free_per_bank),
                int(view.largest_contiguous_bytes_free_per_bank)])
    except Exception as e:  # noqa: BLE001
        _event(["dram_err", repr(e)[:200]])


def _record(t0, layer, rows, ids, kernel):
    t1 = time.perf_counter_ns()
    with _lock:
        _hdr.append((t0, int(layer), int(rows), t1 - t0, kernel))
        _ids.append(ids)
        _ncalls[0] += 1
        n = _ncalls[0]
    if DRAM_EVERY and n % DRAM_EVERY == 1:
        _dram()


def _kernel_ns(cpu):
    last = getattr(cpu, "last_call_ns", None)
    return int(last[1] - last[0]) if last else -1


def _patch_hybrid(mod):
    cls = mod.Qwen38HybridRoutedCPU
    raw_packed, raw_call = cls.packed, cls.__call__

    @functools.wraps(raw_packed)
    def packed(self, layer, bits, rows, out, during=None):
        ids = mod.readback_expert_ids(bits, rows).to(dtype=__import__("torch").int16).numpy().copy()
        t0 = time.perf_counter_ns()
        result = raw_packed(self, layer, bits, rows, out, during=during)
        _record(t0, layer, rows, ids, _kernel_ns(self.cpu))
        return result

    @functools.wraps(raw_call)
    def call(self, layer, hidden, indices, scores, out=None):
        import torch
        ids = indices.reshape(int(hidden.shape[0]), -1).to(torch.int16).numpy().copy()
        t0 = time.perf_counter_ns()
        result = raw_call(self, layer, hidden, indices, scores, out=out)
        _record(t0, layer, int(hidden.shape[0]), ids, _kernel_ns(self.cpu))
        return result

    cls.packed, cls.__call__ = packed, call
    owner = mod.Qwen38HybridExperts
    raw_place = owner.place

    @functools.wraps(raw_place)
    def place(self, plan, **kw):
        result = raw_place(self, plan, **kw)
        _mesh[0] = self.mesh_device
        try:
            _event(["plan", time.perf_counter_ns(), result.summary()])
        except Exception as e:  # noqa: BLE001
            _event(["plan_err", repr(e)[:300]])
        _dram()
        return result

    owner.place = place


def _patch_mtp(mod):
    cls = mod.Qwen38TTNNMTPChain
    raw = cls.complete_pass

    @functools.wraps(raw)
    def complete_pass(self, tokens, segments, readback, next_tokens, decision, *a, **k):
        t0 = time.perf_counter_ns()
        record = raw(self, tokens, segments, readback, next_tokens, decision, *a, **k)
        try:
            _event(["p", t0, time.perf_counter_ns(), getattr(self, "lane", None), id(self), int(record.position),
                    len(tokens), int(record.accepted), len(record.committed), bool(record.finished)])
        except Exception as e:  # noqa: BLE001
            _event(["p_err", repr(e)[:200]])
        return record

    cls.complete_pass = complete_pass


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in TARGETS:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        orig = spec.loader.exec_module

        def exec_module(module, orig=orig):
            orig(module)
            try:
                (_patch_hybrid if name.endswith("hybrid") else _patch_mtp)(module)
                _event(["patched", name, os.getpid()])
            except Exception as e:  # noqa: BLE001
                print(f"[d33 prof] patch {name} failed: {e!r}", file=sys.stderr)

        spec.loader.exec_module = exec_module
        return spec


if OUT:
    os.makedirs(OUT, exist_ok=True)
    sys.meta_path.insert(0, _Finder())
    atexit.register(_flush)

    def _periodic():
        while True:
            time.sleep(5)
            try:
                _flush()
            except Exception as e:  # noqa: BLE001
                print(f"[d33 prof] flush failed: {e!r}", file=sys.stderr)

    threading.Thread(target=_periodic, daemon=True).start()
