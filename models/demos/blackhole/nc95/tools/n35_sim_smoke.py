# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""N35 simulator smoke: the vLLM adapter (tools/nc95_vllm_core.NC95VLLMAdapter) on the real device backend
(tools/nc95_vllm.NC95DeviceBackend) on a block subset, driven the way the plugin drives it (prefill, ordinary first
decode, verify / propose with the id walk), against the bench's own loop (prefill, start, step on the device's drafts)
on the same model: the tokens must be identical. Also the host-sampled path (logits from the prefill and the plain
decoder) against the greedy plain decoder.

    TT_METAL_SIMULATOR=/data/config/libttsim_bh_x2.so TT_METAL_DISABLE_SFPLOADMACRO=1 NC95_MIN_BUCKET=32 \
        PYTHONPATH=$PWD TT_METAL_HOME=/data/tt-metal python models/demos/blackhole/nc95/tools/n35_sim_smoke.py --out /tmp/n35_smoke.json
"""

import argparse
import json
import sys
import time
from dataclasses import dataclass
from types import SimpleNamespace

import torch

from models.demos.blackhole.nc95.tools import nc95_vllm_core as core
from models.demos.blackhole.nc95.tools.common import load_avg
from models.demos.blackhole.nc95.tt import runtime as R
from models.demos.blackhole.nc95.tt import sampling as S

CORPUS = "/data/q38fn-ws/validation/nc95-n0/n1/corpus.json"


@dataclass
class DraftOutput:
    draft_token_ids: torch.Tensor
    num_valid: torch.Tensor | None = None


@dataclass
class VerifyOutput:
    spec_mode: str
    argmax_ids: torch.Tensor


def tt_params(temperature, seed, min_p):
    """the plugin's TTMinPSamplingParams row (device_min_p)"""
    return SimpleNamespace(temperature=[temperature], top_k=[core.VOCAB], top_p=[1.0], presence_penalty=[0.0],
                           frequency_penalty=[0.0], repetition_penalty=[1.0], seed=[seed], enable_log_probs=[False],
                           min_p=[min_p])


def serve_one(m, prompt, n_new, sp, k):
    """the plugin's flow for one request at B=1 (verify whenever drafts or an unresolved commit exist)"""
    P = len(prompt)
    host = sp is None
    res = m.prefill_forward(tokens=torch.tensor([prompt]), prompt_lens=[P], empty_slots=[0], sampling_params=sp)
    out = [int(res[0, 0].argmax()) if host else int(res[0, 0])]
    drafts, count, kinds = [], 1, []
    while len(out) < n_new:
        p = P + len(out) - 1
        if not host and (drafts or count > 1):
            toks = torch.full((1, k + 1), 0, dtype=torch.int64)
            toks[0, 0] = out[-1]
            toks[0, 1 : 1 + len(drafts)] = torch.tensor(drafts)
            r = m.decode_forward(tokens=toks, start_pos=torch.arange(p, p + k + 1).view(1, -1), sampling_params=sp,
                                 spec_mode="argmax_ids", num_valid_drafts=torch.tensor([len(drafts)]),
                                 accepted_counts=torch.tensor([count]))
            ans = r.argmax_ids[0].tolist()
            a = 0
            while a < len(drafts) and ans[a] == drafts[a]:
                a += 1
            com = ans[: a + 1]
            kinds.append("verify")
        else:
            r = m.decode_forward(tokens=torch.tensor([[out[-1]]]), start_pos=torch.tensor([p]), sampling_params=sp)
            com = [int(r[0, 0].argmax())] if host else [int(r[0, 0])]
            kinds.append("ordinary")
        block = torch.full((1, k + 1), -1, dtype=torch.int64)
        block[0, : len(com)] = torch.tensor(com)
        pos = torch.full((1, k + 1), -1, dtype=torch.int64)
        pos[0, : len(com)] = torch.arange(p + 1, p + 1 + len(com))
        if not host:
            prop = m.propose_draft_tokens(k, block, pos, torch.tensor([len(com)]))
            drafts = prop.draft_token_ids[0, : int(prop.num_valid[0])].tolist()
            count = len(com) if kinds[-1] == "verify" else 1
        out += com
    m.release_request(0)
    return out[:n_new], kinds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--blocks", type=int, nargs="*", default=[2, 3],
                    help="must include a GDP block and a DSA block (2: GDP; 3: DSA + MoE)")
    ap.add_argument("--prompt-len", type=int, default=40)
    ap.add_argument("--new", type=int, default=7)
    ap.add_argument("--max-ctx", type=int, default=1024)
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--trace-mb", type=int, default=256)
    a = ap.parse_args()
    core.spec_types = lambda: SimpleNamespace(DraftOutput=DraftOutput, VerifyOutput=VerifyOutput)
    prompt = next(c for c in json.load(open(CORPUS)) if c["id"] == "long")["tokens"][: a.prompt_len]
    P = len(prompt)
    out = {"args": vars(a), "load_start": load_avg(), "checks": {}}
    t_start = time.time()
    mesh = R.open_mesh(2, trace_region_size=a.trace_mb << 20)
    from models.demos.blackhole.nc95.tools.nc95_vllm import NC95DeviceBackend
    from models.demos.blackhole.nc95.tt.model import NC95Device

    ok_all = True
    try:
        m = NC95Device(mesh, max_ctx=a.max_ctx, blocks=a.blocks, load_mtp=True, load_head=True, lanes=1)
        be = NC95DeviceBackend(m, 1, a.depth, True, seg=None, open_serving=False)
        ad = core.NC95VLLMAdapter(be, lanes=1, depth=a.depth, speculative=True, max_model_len=a.max_ctx - core.HEADROOM)
        # sampled at the default min_p 0.005 and at a request's own min_p 0 (per-row min_p reaches the sampler)
        for name, temp, seed, min_p in (("greedy", 0.0, -1, 0.005), ("sampled", 1.0, 4242, 0.005),
                                        ("sampled_min_p0", 1.0, 4242, 0.0)):
            got, kinds = serve_one(ad, prompt, a.new, tt_params(temp, seed, min_p), a.depth)
            # the bench's loop on the same decoder and state
            prm = S.GREEDY if temp == 0 else S.SamplingParams(temperature=1.0, min_p=min_p, seed=seed)
            st, d = be.states[0], be.one[0]
            m.reset_state(st)
            d._dev_next = None
            t0, g_last = m.prefill(prompt, st, seg=be.seg, mtp=True, params=prm)
            drafts, ref = d.start(g_last, P), [t0]
            while len(ref) < a.new:
                em, drafts = d.step(ref[-1], drafts, P + len(ref) - 1, params=None if prm.greedy else prm)
                ref += em
            ok = got == ref[: a.new]
            out["checks"][name] = {"ok": ok, "adapter": got, "bench": ref[: a.new], "calls": kinds}
            ok_all &= ok
            print(name, out["checks"][name], flush=True)
        # host-sampled: logits rows; vLLM's argmax of them == the plain greedy decoder
        got, kinds = serve_one(ad, prompt, 4, None, a.depth)
        st, d = be.states[0], be.plain[0]
        m.reset_state(st)
        t0, _ = m.prefill(prompt, st, seg=be.seg, mtp=False, params=None)
        ref = [t0]
        while len(ref) < 4:
            ref.append(int(d.step([ref[-1]], P + len(ref) - 1)[0]))
        ok = got == ref
        out["checks"]["host_logits"] = {"ok": ok, "adapter": got, "plain_greedy": ref, "calls": kinds}
        ok_all &= ok
        print("host_logits", out["checks"]["host_logits"], flush=True)
        out["counters"] = dict(ad.counters)
        out["backend"] = be.stats
    finally:
        R.close_mesh(mesh)
    out.update({"ok": ok_all, "wall_s": time.time() - t_start, "load_end": load_avg()})
    json.dump(out, open(a.out, "w"), indent=1)
    print("N35 sim smoke", "PASS" if ok_all else "FAIL", round(out["wall_s"], 1), "s", flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
