# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 under vLLM (N35): the TT model class the plugin loads (vllm_bundle/nemochonk) and its device backend.

    NC95ForCausalLM.initialize_vllm_model(hf_config, mesh, max_batch_size, max_seq_len)
        NC95Device(mesh, max_ctx, lanes, load_mtp) + one state per lane + the decoders (per lane: SpecDecoder and the
        plain Decoder; 2 lanes: the LaneSpecDecoder), then tt/serving.open_serving (every program warmed at the prefill
        segment the model's rule picks, NC95Device.prefill_seg; program-cache misses forbidden for the server's life).

The host-side logic (commit queue, lanes, sampling rows, stops) is tools/nc95_vllm_core.py; launch with
tools/nc95_vllm_serve.sh.
"""

from __future__ import annotations

import contextlib
import multiprocessing
import os
import time
from typing import Any

import ttnn

from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
from models.demos.blackhole.nc95.tt import runtime as R

logger = core.logger

# qwen38 contracts.FABRIC_CONFIG at TP2 (tt/runtime.open_mesh applies it); written out so that importing this class
# (the plugin reads the capabilities at config time) does not import contracts before set_tp
FABRIC_CONFIG = {
    "config": ttnn.FabricConfig.FABRIC_1D,
    "reliability_mode": ttnn.FabricReliabilityMode.STRICT_INIT,
    "fabric_tensix_config": ttnn.FabricTensixConfig.DISABLED,
}


@contextlib.contextmanager
def host_logits():
    """Capture the fp32 head logits the model's host fallback samples from (NC95Device.sample_first, Decoder kind
    "h"): yields a list that receives each logits vector; the fallback's own draw is skipped (vLLM samples)."""
    from models.demos.blackhole.nc95.tt import sampling as SM

    got = []
    real = SM.host_sample

    def capture(logits, p, pos):
        got.append(logits.detach().float().reshape(-1).clone())
        return int(logits.argmax())

    SM.host_sample = capture
    try:
        yield got
    finally:
        SM.host_sample = real


class NC95DeviceBackend:
    """The device side of NC95VLLMAdapter (tools/nc95_vllm_core.py) on one NC95Device."""

    def __init__(self, m: Any, lanes: int, depth: int, spec: bool, seg: int | None = None, open_serving: bool = True):
        from models.demos.blackhole.nc95.tt.decode import Decoder, SpecDecoder
        from models.demos.blackhole.nc95.tt.lanes import LaneSpecDecoder
        from models.demos.blackhole.nc95.tt.sampling import SamplingParams

        self.m, self.lanes, self.k, self.spec, self.seg = m, lanes, depth, spec, seg
        # top_p < 1: the host fallback kind ("h"), whose logits host_logits() captures
        self.logits_params = SamplingParams(temperature=1.0, top_p=0.5, seed=0)
        self.states = [m.new_state(mtp=spec) for _ in range(lanes)]
        self.one = [SpecDecoder(m, st, depth=depth) for st in self.states] if spec else None
        self.multi = LaneSpecDecoder(m, self.states, depth=depth) if spec and lanes > 1 else None
        self.plain = [Decoder(m, st) for st in self.states]
        self.serving = None
        if open_serving:
            from models.demos.blackhole.nc95.tt.serving import open_serving as _open

            decs = [d for d in ((self.one or [None])[0], self.multi, self.plain[0]) if d is not None]
            self.serving = _open(m, self.states, decs, seg=seg)
        # the prefill segment: the model's rule (NC95Device.prefill_seg: NC95_PREFILL_SEG, else the largest segment whose
        # worst-case transient fits the free DRAM after the states and decoders), the rule the n23_bench references use
        self.seg = self.serving["seg"] if self.serving is not None else (seg or m.prefill_seg())
        self.seg_info = getattr(m, "prefill_seg_info", None)
        self.stats = {"spec_b1": 0, "spec_multi": 0, "plain": 0, "prefill": 0}

    def prefill(self, lane, prompt, params, spec, logits):
        m, st = self.m, self.states[lane]
        m.reset_state(st)
        for d in ((self.one or [None])[lane], self.multi):
            if d is not None:
                d._dev_next = None  # a new sequence on the lane: no decoder's device inputs continue it
        self.stats["prefill"] += 1
        if logits:
            with host_logits() as got:
                m.prefill(prompt, st, seg=self.seg, mtp=spec, params=self.logits_params)
            return None, got[-1], None
        t0, g_last = m.prefill(prompt, st, seg=self.seg, mtp=spec, params=params)
        nxt = self.one[lane].start(g_last, len(prompt)) if spec else None
        return int(t0), None, nxt

    def spec_step(self, steps):
        if len(steps) > 1:
            lanes = sorted(steps)
            assert lanes == list(range(self.lanes)), lanes
            t0s = [steps[l][0] for l in lanes]
            drafts = [steps[l][1] for l in lanes]
            ps = [steps[l][2] for l in lanes]
            params = [steps[l][3] for l in lanes]
            em, nd = self.multi.step(t0s, drafts, ps, params=params if any(p is not None for p in params) else None)
            self.stats["spec_multi"] += 1
            return {l: (list(em[i]), list(nd[i])) for i, l in enumerate(lanes)}
        (lane, (t0, drafts, p, params)), = steps.items()
        em, nd = self.one[lane].step(t0, drafts, p, params=params)
        self.stats["spec_b1"] += 1
        return {lane: (list(em), list(nd))}

    def plain_step(self, lane, t0, p, params):
        d = self.plain[lane]
        self.stats["plain"] += 1
        if params is None:
            with host_logits() as got:
                d.step([t0], p, params=self.logits_params)
            return got[-1]
        return int(d.step([t0], p, params=params)[0])

    def release(self, lane):
        pass  # the state stays for N34's reuse (stage 5); the next prefill on the lane resets it

    def close(self):
        from models.demos.blackhole.nc95.tt.serving import close_serving

        self.m.release_traces()
        if self.serving is not None:
            close_serving(self.m)
            self.serving = None


def require_spawned_engine() -> None:
    parent = multiprocessing.parent_process()
    method = os.environ.get("VLLM_WORKER_MULTIPROC_METHOD", "").strip() or "fork"
    if parent is not None and method != "spawn":
        raise core.NC95VLLMError("export VLLM_WORKER_MULTIPROC_METHOD=spawn (a forked EngineCore hangs in the model "
                                 "build; tools/nc95_vllm_serve.sh sets it)")


def launch_speculative_config() -> Any:
    try:
        from vllm.config import get_current_vllm_config_or_none
    except ImportError:
        return None
    config = get_current_vllm_config_or_none()
    return None if config is None else getattr(config, "speculative_config", None)


class NC95ForCausalLM(core.NC95VLLMAdapter):
    """nc95 (NemoChonk-Nano-95B-A7B) on two p150 cards (TP2) under vLLM."""

    model_capabilities = {**core.BASE_CAPABILITIES, "fabric_config": dict(FABRIC_CONFIG)}

    @classmethod
    def initialize_vllm_model(cls, hf_config: Any, mesh_device: Any, max_batch_size: int, max_seq_len: int,
                              tt_data_parallel: int = 1, optimizations: str | None = None,
                              **kwargs: Any) -> "NC95ForCausalLM":
        started = time.perf_counter()
        require_spawned_engine()
        R.require_sim_or_card()
        R.require_kernel_root()
        if tt_data_parallel != 1:
            raise core.NC95VLLMError(f"tt data parallel {tt_data_parallel}: nc95 runs one TP2 replica")
        tp = int(mesh_device.get_num_devices())
        if tp != 2:
            raise core.NC95VLLMError(f"nc95 serves the 1x2 mesh (TP2), got {tp} devices")
        for name, want in (("num_hidden_layers", 72), ("hidden_size", 3072), ("vocab_size", core.VOCAB)):
            have = getattr(hf_config, name, want)
            if int(have) != want:
                raise core.NC95VLLMError(f"config.json {name} {have}: this port serves NemoChonk-Nano-95B-A7B ({want})")
        R.set_tp(tp)
        mesh_device.enable_program_cache()
        lanes = int(max_batch_size)
        spc = launch_speculative_config()
        depth = core.spec_depth()
        spec = spc is not None
        if spec:
            d = core.spec_plan_decision(str(getattr(spc, "method", None)), lanes,
                                        int(getattr(spc, "num_speculative_tokens", 0)), depth)
            if "reject" in d:
                raise core.NC95VLLMError(d["reject"])
        max_ctx = core.max_ctx_for(max_seq_len, lanes)
        from models.demos.blackhole.nc95.tt.model import NC95Device

        m = NC95Device(mesh_device, max_ctx=max_ctx, lanes=lanes, load_mtp=spec)
        logger.info("nc95: model loaded (%.1f s), max_ctx %d per lane, %d lane(s)", m.load_s, max_ctx, lanes)
        backend = NC95DeviceBackend(m, lanes, depth, spec)
        model = cls(backend, lanes=lanes, depth=depth, speculative=spec, max_model_len=int(max_seq_len))
        model.serving = backend.serving
        logger.info("nc95: prefill segment %s rows (%s)", backend.seg, backend.seg_info)
        logger.info("%s; serving open: %s programs, %.1f s; up in %.1f s", model.startup_summary(),
                    (backend.serving or {}).get("programs"), (backend.serving or {}).get("open_s", 0.0),
                    time.perf_counter() - started)
        return model
