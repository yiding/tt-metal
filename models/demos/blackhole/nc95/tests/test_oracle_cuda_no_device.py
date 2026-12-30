# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The oracle for many sequences at once (tools/oracle_cuda.py) against the CPU oracle (reference/model.py), on a small
made-up checkpoint with every kind of block. On CUDA where there is one, and the same class on the CPU everywhere."""

import math

import pytest
import torch

from models.demos.blackhole.nc95.reference import model as R
from models.demos.blackhole.nc95.tools import oracle_cuda as C

D, LATENT, HIDDEN, EXPERTS, TOPK, VOCAB = 64, 64, 96, 24, 12, 80
PATTERN = "M-MM*EME*EM"  # gdp + dense, gdp alone, dsa + moe, gdp + moe, dsa + moe, gdp alone
SLOTS = 50  # of 3 x 24 experts, so the pool has to evict; a layer never asks for more than 24
# Largest KL of a row. On the real model it reaches 3e-3 where more keys than places compete: they lie close together,
# and rounding decides which one is last. Here the last place is clear (see the indexer's weights), so only fp32's
# rounding is left: 5e-12 at most, measured on both devices. The planted errors give more than 1e-6.
LIMIT = 1e-9


class FakeCheckpoint:
    """The names and shapes that the oracle asks for, random values"""

    params = {
        "hybrid_layer_pattern": PATTERN,
        "dim": D,
        "moe": {"routed_scale": R.ROUTED_SCALE},
        "gdp": {"num_householder": R.NH},
        "dsa": {"topk": TOPK, "sharing": ",".join(["full"] * len(PATTERN))},
    }

    def __init__(self):
        g = torch.Generator("cpu").manual_seed(5)
        self.t = {}

        def lin(name, *shape):
            x = torch.randn(shape, generator=g, device="cpu") / math.sqrt(shape[-1])
            self.t[name + ".weight"] = x.to(torch.bfloat16)

        def vec(name, *shape, at=0.0, by=0.3):
            self.t[name] = at + by * torch.randn(shape, generator=g, device="cpu")

        def conn(p):
            vec(p + ".reader.read_logit", 3)
            vec(p + ".writer.write_logit", 3)
            vec(p + ".writer.discount.retention_logit", 3)

        def ones(name, n):
            vec(name, n, at=1.0, by=0.1)

        lin("tok_embeddings", VOCAB, D)
        lin("output", VOCAB, D)
        vec("wide_residual_readout.read_logit", 3)
        ones("norm.weight", D)
        for b in R.parse_blocks(PATTERN):
            p, a = f"layers.{b['mixer_idx']}.", f"layers.{b['mixer_idx']}.attention."
            ones(p + "attention_norm.weight", D)
            conn(p + "attention_connection")
            if b["mixer"] == "gdp":
                for n, out in (
                    ("wq", 3072),
                    ("wk", 9216),
                    ("wv", 4608),
                    ("wo_gate", 1536),
                    ("w_decay", 24),
                    ("w_beta", 72),
                ):
                    lin(a + n, out, D)
                lin(a + "wo", D, 1536)
                for n, c in (("q", 3072), ("k", 9216), ("v", 4608)):
                    vec(a + n + "_conv1d.weight", c, 4)
                vec(a + "decay.A_log", 24, at=-2.0)
                vec(a + "decay.dt_bias", 24)
                ones(a + "o_norm.weight", 1536)
            else:
                for n, out in (("wq", 4096), ("wk", 256), ("wv", 256), ("indexer.wq_b", 512), ("indexer.wk", 128)):
                    lin(a + n, out, D)
                lin(a + "wo", D, 4096)
                lin(a + "indexer.weights_proj", 4, D)
                for n, width in (("q_input_norm", D), ("k_norm", 128)):
                    ones(a + f"indexer.{n}.weight", width)
                    vec(a + f"indexer.{n}.bias", width, at=2.0 if n == "q_input_norm" else 1.0)
                # Keys and queries that point the same way: every score is above 0. With plain random weights the relu
                # makes many of them exactly 0, and which of several equal keys is taken differs between CPU and CUDA.
                self.t[a + "indexer.wq_b.weight"] = (self.t[a + "indexer.wq_b.weight"] + 0.02).to(torch.bfloat16)
            if b["ffn"] == "dense":
                f = f"layers.{b['ffn_idx']}."
                ones(f + "ffn_norm.weight", D)
                conn(f + "ffn_connection")
                lin(f + "ffn.ffn.w1", 128, D)
                lin(f + "ffn.ffn.w2", D, 128)
            elif b["ffn"] == "moe":
                ones(p + "ffn_norm.weight", D)
                conn(p + "ffn_connection")
                vec(p + "shortcut_moe_reader.read_logit", 3)
                ones(p + "shortcut_moe_pre_norm.weight", D)
                lin(p + "gate", EXPERTS, D)
                vec(p + "router_biases", EXPERTS, by=0.05)
                lin(p + "routed_expert_down_proj", LATENT, D)
                ones(p + "routed_expert_norm.weight", LATENT)
                lin(p + "routed_expert_up_proj", D, LATENT)
                lin(p + "shared_experts.w1", 128, D)
                lin(p + "shared_experts.w2", D, 128)
                for e in range(EXPERTS):
                    for w, n, k in (("w1", HIDDEN, LATENT), ("w2", LATENT, HIDDEN)):
                        for part, high, low, width in (("weight", 256, 0, k // 2), ("weight_scale", 125, 121, k // 32)):
                            self.t[f"{p}experts.{e}.{w}.{part}"] = torch.randint(
                                low, high, (n, width), generator=g, dtype=torch.uint8, device="cpu"
                            )

    def __contains__(self, name):
        return name in self.t

    def get(self, name):
        return self.t[name]

    def f32(self, name):
        return self.t[name].float()


@pytest.fixture(params=["cpu", "cuda"])
def pair(request, monkeypatch):
    """(CPU oracle, the oracle under test on its device)"""
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip(f"torch {torch.__version__} sees no CUDA device; the same class ran on the CPU")
    for name, value in (("D", D), ("LATENT", LATENT), ("IDX_TOPK", TOPK), ("N_EXPERTS", EXPERTS)):
        monkeypatch.setattr(R, name, value)
    before, tf32 = torch.get_default_device(), torch.backends.cuda.matmul.allow_tf32
    try:
        ck = FakeCheckpoint()
        cpu = R.NC95(ck, load_mtp=False)  # made while the default device is still the CPU
        yield cpu, C.NC95Cuda(ck, device=request.param)
    finally:
        torch.set_default_device(before)
        torch.backends.cuda.matmul.allow_tf32 = tf32
        if request.param == "cuda":
            torch.cuda.empty_cache()
    assert torch.get_default_device() == before  # other tests run in this process


def sequences():
    g = torch.Generator("cpu").manual_seed(6)
    seqs = [torch.randint(14, VOCAB, (n,), generator=g, device="cpu").tolist() for n in (19, 45, 7, 1)]
    seqs[1][3:9] = [R.IMG] * 6
    return seqs, [None, torch.randn(6, D, generator=g, device="cpu"), None, None]


def on(device, run):
    """run() with `device` as torch's default: the CPU oracle makes its tensors on the default device, too"""
    before = torch.get_default_device()
    torch.set_default_device(device)
    try:
        with torch.no_grad():
            return run()
    finally:
        torch.set_default_device(before)


def far(want, got):
    """largest KL of a row"""
    a, b = want.double().log_softmax(-1), got.double().cpu().log_softmax(-1)
    return float((a.exp() * (a - b)).sum(-1).max())


def differences(pair, slots=SLOTS):
    """KL of each stage: one pass, continued from the saved states, then token by token without and with the pool"""
    cpu, m = pair
    seqs, rows = sequences()
    cut = [12, 30, 7, 1]
    g = torch.Generator("cpu").manual_seed(7)
    more = [s[c:] or [20 + i] for i, (s, c) in enumerate(zip(seqs, cut))]
    steps = torch.randint(14, VOCAB, (6, len(seqs)), generator=g, device="cpu").tolist()

    def run(m, logits, pool=None):
        out = {}
        hs = m.forward_multi([(s, m.new_state(), x) for s, x in zip(seqs, rows)])
        out["one pass"] = torch.cat([logits(h) for h in hs])
        sts = [m.new_state() for _ in seqs]
        m.forward_multi([(s[:c], st, x) for s, c, st, x in zip(seqs, cut, sts, rows)])
        hs = m.forward_multi([(t, st) for t, st in zip(more, sts)])
        out["continued"] = torch.cat([logits(h) for h in hs])
        for name in ("no pool", "pool"):
            if name == "pool" and pool:
                pool()
            branch = [{"pos": st["pos"], "layers": [dict(x) for x in st["layers"]], "mtp": {}} for st in sts]
            hs = [torch.cat(m.forward_multi([([t], st) for t, st in zip(step, branch)])) for step in steps]
            out[name] = torch.cat([logits(h) for h in hs])
        return out

    one = sum(m.ck.get(f"layers.4.experts.0.{p}").numel() for p in C.PARTS)
    want = on("cpu", lambda: run(cpu, lambda h: torch.nn.functional.linear(h, cpu.head)))
    got = on(m.dev, lambda: run(m, m.logits, lambda: m.pool((slots + 0.5) * one / 1e9)))
    assert all(x.device.type == m.dev for x in got.values())
    return {k: far(want[k], got[k]) for k in want}


def test_same_logits_as_the_cpu_oracle(pair):
    d = differences(pair)
    print(pair[1].dev, d)
    assert max(d.values()) < LIMIT, d
    m = pair[1]
    assert m.misses > SLOTS and m.hits > 0, (m.hits, m.misses)  # the pool was used, and slots were given to others


def test_a_state_that_goes_on_past_its_sequence_s_end_is_noticed(pair, monkeypatch):
    """shorter sequences are padded to the longest: if their states decay in the padding, the next pass is wrong"""
    right = C._recur
    monkeypatch.setattr(C, "_recur", lambda S, eg, *a: right(S, torch.where(eg == 1, 0.99, eg), *a))
    d = differences(pair)
    assert d["one pass"] < LIMIT < 1e3 * LIMIT < d["continued"], d


def test_a_wrong_slot_of_the_pool_is_noticed(pair, monkeypatch):
    right = C.NC95Cuda._slots_of
    monkeypatch.setattr(C.NC95Cuda, "_slots_of", lambda self, *a: right(self, *a).roll(1))
    d = differences(pair)
    assert max(d["continued"], d["no pool"]) < LIMIT < 1e3 * LIMIT < d["pool"], d
