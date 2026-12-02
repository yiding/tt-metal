"""M5 C1 profiler overlay (env Q38_D23_OUT=dir): the D26 pass-segment profiler (validation/d26/prof, unchanged) plus,
with QWEN38_CUT_TRACE=1, the segment replayer's per-cut host timestamps (segments.CUT_TRACE_FIELDS, with the CPU MoE
kernel span) dumped to <dir>/cuts-<pid>.jsonl in batches."""
import os, sys, json, threading, time, functools, importlib.abc, importlib.util, atexit

_d26 = "/data/q38fn-ws/validation/d26/prof/sitecustomize.py"
exec(compile(open(_d26).read(), _d26, "exec"))

_OUT = os.environ.get("Q38_D23_OUT")
_SEG = "models.demos.blackhole.qwen38_flash_next.ttnn.segments"
_HYB = "models.demos.blackhole.qwen38_flash_next.ttnn.hybrid"
_state = {"experts": None, "replayers": []}
_cut_lock = threading.Lock()

def _dump(replayer, keep=2):
    trace = getattr(replayer, "cut_trace", None)
    if not trace or len(trace) <= keep:
        return
    with _cut_lock:
        done, rest = trace[:-keep], trace[-keep:]
        trace[:] = rest
        with open(os.path.join(_OUT, f"cuts-{os.getpid()}.jsonl"), "a") as f:
            for r in done:
                f.write(json.dumps(r) + "\n")

def _patch_seg(mod):
    cls = mod.Qwen38SegmentReplayer
    orig = cls.service_host_routed
    @functools.wraps(orig)
    def service(self, *a, **k):
        if self.cut_trace is not None and self.cut_trace_kernel is None and _state["experts"] is not None:
            cpu = _state["experts"].cpu
            self.cut_trace_kernel = lambda cpu=cpu: getattr(cpu, "last_call_ns", (0, 0))
            _state["replayers"].append(self)
        r = orig(self, *a, **k)
        if self.cut_trace is not None and len(self.cut_trace) >= 4000:
            _dump(self)
        return r
    cls.service_host_routed = service

def _patch_hyb(mod):
    cls = mod.Qwen38HybridExperts
    orig = cls.place
    @functools.wraps(orig)
    def place(self, *a, **k):
        r = orig(self, *a, **k)
        _state["experts"] = self
        if _OUT:
            with open(os.path.join(_OUT, f"plan-{os.getpid()}.json"), "w") as f:
                json.dump(self.summary(), f, default=str)
        return r
    cls.place = place

_CPU = "models.demos.blackhole.qwen38_flash_next.cpu.moe"
_mlog = {"masks": {}, "recs": []}

def _mlog_dump():
    recs, _mlog["recs"] = _mlog["recs"], []
    if recs:
        with open(os.path.join(_OUT, f"mlog-{os.getpid()}.jsonl"), "a") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")

def _patch_cpu(mod):
    """Q38_C1_MLOG=1 (diagnostic runs only: adds the id extraction to the host window): per routed_packed call of a
    masked layer, (layer, rows, D distinct, M missed, kernel us)."""
    import numpy as np
    cls = mod.Qwen38CpuMoE
    orig_mask, orig_rp = cls.set_layer_mask, cls.routed_packed
    def set_layer_mask(self, layer, experts):
        _mlog["masks"][int(layer)] = None if experts is None else set(int(e) for e in experts)
        return orig_mask(self, layer, experts)
    def routed_packed(self, layer, bits, out, during=None):
        r = orig_rp(self, layer, bits, out, during=during)
        m = _mlog["masks"].get(int(layer)) or set()
        if True:
            w = int(bits.shape[-1]); rows = bits.numel() // w
            ids = (bits.reshape(rows, w)[:, 2570:2580].numpy().astype(np.int64) & 0xFFFF)
            e = set(np.unique(ids).tolist())
            t0, t1 = self.last_call_ns
            _mlog["recs"].append([int(layer), rows, len(e), len(e - m), (t1 - t0) / 1e3])
            if len(_mlog["recs"]) >= 4000:
                _mlog_dump()
        return r
    cls.set_layer_mask = set_layer_mask
    cls.routed_packed = routed_packed

_PATCHES = {_SEG: _patch_seg, _HYB: _patch_hyb}
if os.environ.get("Q38_C1_MLOG") == "1":
    _PATCHES[_CPU] = _patch_cpu

class _Finder2(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in _PATCHES:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is None or spec.loader is None:
            return spec
        orig = spec.loader.exec_module
        def exec_module(module, orig=orig, name=name):
            orig(module)
            _PATCHES[name](module)
        spec.loader.exec_module = exec_module
        return spec

if _OUT:
    sys.meta_path.insert(0, _Finder2())
    def _final():
        for r in _state["replayers"]:
            _dump(r, keep=0)
        _mlog_dump()
    atexit.register(_final)
    def _periodic2():
        while True:
            time.sleep(10)
            for r in list(_state["replayers"]):
                try:
                    _dump(r)
                except Exception:
                    pass
    threading.Thread(target=_periodic2, daemon=True).start()
