# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""gdp_prefill's C++ and Rust programs in the model, two cards, both in one opening (NC95_GDP_PREFILL_RUST is changed between
the calls). Parts:

  layers  the pass over tokens 2048 to 4095 of a text: in each GDP layer both kernels run on copies of the model's own state,
          with its own inputs; then the model's call. The C++ copy has to give the model's bits. All is kept in x_TEXT.pt for
          --judge, which compares outputs and states with float64, without cards.
  kl      a whole text as a prompt, in passes of 8192: KL(oracle || kernel) of the rows of its replies. Then --seeds more runs
          of each kernel in passes of 2048 with a random change of the states after the first pass, as large as the kernels'
          own error: how far the numbers move by themselves.
  fronts  a prompt cut at a token that isn't at the start of a tile: the state at its end against that of the whole prompt,
          each with the same kernel.
  cuts    (only if asked for) the same with many short prompts: 32 cuts with one token before the cut in its tile, 64 with 2 to
          31. The last hidden row, more rows at the prompt's end and behind the cut, the states, and in each GDP layer the output
          in the first 4 rows behind the cut. And C++ once more with a random change of the states at the cut, as in kl.
          With --cut-texts a second set, from the texts in that file: 96 cuts, all with one token before them.

    run_model.py x.ran.json gdp_prefill_rust_model --dir <oracle> --out x.json
    ... gdp_prefill_rust_model.py --judge x.json --out verdict.json     # --workers processes on the host

The rules (lab note "2026-12-27 - nc95 gdp_prefill in rust", L, M1, M3 and M3b) are in judge() and judge_cuts().
"""

import argparse
import json
import math
import multiprocessing
import os
import sys
import time

import torch

from models.demos.blackhole.nc95.tools.common import load_avg

ARMS = {"cpp": "0", "rust": "1"}
SPAN, DK, DV, NH = 2048, 128, 64, 3
FRONTS = ((33, 700), (97, 2300), (1026, 1500), (2051, 5000), (2053, 2090), (4113, 6100), (4126, 8000), (6175, 6900))
RULES = {"layers pooled": 1.02, "layers each": 1.10, "kl pooled": 1.02, "kl each": 1.10, "fronts": 1.10}


def use(arm):
    os.environ["NC95_GDP_PREFILL_RUST"] = ARMS[arm]


def cards(t):
    """a mesh tensor's value on each card, [2, ...]"""
    import ttnn

    return torch.stack([ttnn.to_torch(x) for x in ttnn.get_device_tensors(t)])


class Both:
    """in place of gdp_prefill.run: both kernels on copies of the state, then the model's own call (with C++)"""

    def __init__(self, module):
        self.module, self.real, self.layers = module, module.run, []

    def __enter__(self):
        self.module.run = self
        return self

    def __exit__(self, *_):
        self.module.run = self.real

    def __call__(self, P, db, win, taps, gc, o_norm, S, **form):
        import ttnn

        state = lambda w, s: {"win": cards(w)[:, 0, 0], "S": cards(s)[:, 0]}  # noqa: E731
        r = {"P": cards(P)[:, 0, 0], "db": cards(db)[:, 0, 0], "gc": cards(gc)[:, 0, 0], "onw": cards(o_norm)[:, 0, 0, 0],
             "taps": torch.stack([cards(t)[:, 0, 0, 0] for t in taps], 1), "before": state(win, S)}
        for arm in ARMS:
            use(arm)
            w, s = ttnn.clone(win), ttnn.clone(S)
            o = self.real(P, db, w, taps, gc, o_norm, s, **form)
            r[arm] = {"out": cards(o)[:, 0, 0], **state(w, s)}
            for t in (o, w, s):
                ttnn.deallocate(t)
        use("cpp")
        o = self.real(P, db, win, taps, gc, o_norm, S, **form)
        model = {"out": cards(o)[:, 0, 0], **state(win, S)}
        r["the model's bits"] = all(torch.equal(r["cpp"][k], v) for k, v in model.items())
        self.layers.append(r)
        return o


def one_pass(m, st, toks, a, n, F, seg):
    """a served pass (tokens a .. a+n-1 on a form of F rows): the hidden rows, on the cards"""
    from models.demos.blackhole.nc95.tt import model as MODEL

    h = m.forward_x(m.embed(toks[a : a + n] + [MODEL.PAD_TOKEN] * (F - n)), st, m.pass_pos(a, n, F, seg))
    st["pos"] = a + n
    m.masks.clear()
    return h


def layers(m, st, text, toks, file):
    import ttnn

    from models.demos.blackhole.nc95.tt.fused import gdp_prefill

    use("cpp")
    m.reset_state(st)
    ttnn.deallocate(one_pass(m, st, toks, 0, SPAN, SPAN, SPAN))
    with Both(gdp_prefill) as both:
        ttnn.deallocate(one_pass(m, st, toks, SPAN, SPAN, SPAN, SPAN))
    torch.save(both.layers, file)
    return {"file": file, "layers": len(both.layers), "not the model's bits": [i for i, r in enumerate(both.layers) if not r["the model's bits"]]}


def rows_logits(m, st, toks, spans, seg, seed, noise):
    """the logits of the rows of `spans`, after a prefill of all of toks in passes of seg"""
    import ttnn

    from models.demos.blackhole.nc95.tools.gdp_seeds_tf import change
    from models.demos.blackhole.nc95.tt.model import plan_prefill

    m.reset_state(st)
    got = []
    for a, n, F in plan_prefill(spans[-1][1], seg, m.cache_rows()):
        h = one_pass(m, st, toks, a, n, F, seg)
        for r0, r1 in spans:
            r0, r1 = max(r0, a) - a, min(r1, a + n) - a
            if r0 < r1:
                hs = ttnn.slice(h, [0, 0, r0, 0], [1, 1, r1, m.d.dim])
                got.append(m.logits(hs).float()[: r1 - r0])
                ttnn.deallocate(hs)
        ttnn.deallocate(h)
        if seed and a == 0:
            change(m, st, noise, seed)
    return torch.cat(got)


def score(logits, ref):
    """KL(ref || logits) of each row and its first token"""
    kl = []
    for a in range(0, len(ref), 256):
        r, x = ref[a : a + 256].log_softmax(-1), logits[a : a + 256].log_softmax(-1)
        kl += (r.exp() * (r - x)).sum(-1).tolist()
    return {"kl": kl, "first": logits.argmax(-1).tolist()}


def state_of(m, st):
    return {f"{k} {bi}": cards(st["layers"][bi][k])[:, 0].double() for bi, L in m.layers.items() if L["kind"] == "gdp" for k in ("S", "win")} \
        | {"last hidden": cards(st["h_last"]).double()}


def difference(x, y):
    """rms(y - x) / rms(x), pooled over all tensors of a kind"""
    each = {}
    for k in x:
        each.setdefault(k.split()[0], []).append(float((y[k] - x[k]).square().mean() / x[k].square().mean()))
    return {k: math.sqrt(sum(v) / len(v)) for k, v in each.items()}


def cuts():
    """(text's number, its first token, cut, tokens): 32 with cut % 32 == 1, 64 with 2 to 31"""
    g, r = torch.Generator().manual_seed(27), []
    pick = lambda a, b: int(torch.randint(a, b, (1,), generator=g))  # noqa: E731
    for i, front in enumerate([1] * 32 + [2 + n % 30 for n in range(64)]):
        tokens = pick(300, 1501)
        r.append((i % 5, pick(0, 1900), 32 * pick(1, (tokens - 32 - front) // 32 + 1) + front, tokens))
    return r


def more_cuts(texts):
    """the same for a second set: 4 places in each of 24 texts that don't overlap, all with cut % 32 == 1"""
    g, r = torch.Generator().manual_seed(270), []
    pick = lambda a, b: int(torch.randint(a, b, (1,), generator=g))  # noqa: E731
    for i in range(96):
        quarter, tokens = len(texts[i % 24]["tokens"]) // 4, pick(300, 1501)
        r.append((i % 24, i // 24 * quarter + pick(0, quarter - tokens + 1), 32 * pick(1, (tokens - 33) // 32 + 1) + 1, tokens))
    return r


class Seen:
    """keeps the hidden rows of a prefill's last pass, and each GDP layer's output there"""

    def __init__(self, m, module):
        self.m, self.module, self.run, self.first = m, module, module.run, m._first_token

    def __enter__(self):
        def run(*x, **form):
            o = self.run(*x, **form)
            self.out.append(cards(o)[:, 0, 0])
            return o

        def first(h, *x):
            self.hidden = cards(h)[0, 0, 0]
            return self.first(h, *x)

        self.module.run, self.m._first_token = run, first
        return self

    def __exit__(self, *_):
        self.module.run = self.run
        del self.m._first_token

    def prefill(self, toks, st, seg):
        self.out = []
        self.m.prefill(toks, st, seg=seg)


def one_cut(m, st, seen, toks, cut, arm, noise=None, seed=0, whole=None):
    """How far the cut prompt is from the whole one (or from `whole`, of an earlier call), both with one kernel. noise: change
    the states at the cut"""
    from models.demos.blackhole.nc95.tools.gdp_seeds_tf import change

    use(arm)
    P, got = len(toks), []
    for stops in ((P,), (cut, P))[whole is not None :]:
        m.reset_state(st)
        for stop in stops:
            if stop > cut and len(stops) == 2 and noise:
                change(m, st, noise, seed)
            seen.prefill(toks[:stop], st, 4 * SPAN)
        at = cut % 32 if len(stops) == 2 else cut  # the first token behind the cut: the last pass starts at its tile
        got.append({"last": seen.hidden[at + P - cut - 1].double(), "last 32": seen.hidden[at + P - cut - 32 : at + P - cut].double(),
                    "behind": seen.hidden[at : at + 32].double(), "layers": [o[:, at : at + 4].double() for o in seen.out],
                    "state": {k: v for k, v in state_of(m, st).items() if k != "last hidden"}})
    whole, part = whole or got[0], got[-1]
    apart = lambda x, y: math.sqrt(float((y - x).square().mean() / x.square().mean()))  # noqa: E731
    assert len(whole["layers"]) == len(part["layers"]) > 0
    return {**{k: apart(whole[k], part[k]) for k in ("last", "last 32", "behind")}, **difference(whole["state"], part["state"]),
            "layers": [[apart(x[:, n], y[:, n]) for n in range(4)] for x, y in zip(whole["layers"], part["layers"])]}, whole


def measure(a):
    from models.demos.blackhole.nc95.tt import runtime as RT

    corpus = {c["id"]: c for c in json.load(open(f"{a.dir}/corpus.json"))}
    top = max(len(corpus[t]["tokens"]) for t in (*a.kl, *a.layers, a.front_text))
    out = {"args": vars(a), "load": [load_avg()], "layers": {}, "kl": {}, "fronts": [], "cuts": [], "seconds": {}, "done": False}
    save = lambda: json.dump(out, open(a.out, "w"), indent=1)  # noqa: E731
    head = None
    if "kl" in a.parts:
        from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint

        head = Checkpoint().f32("output.weight")
    begun = time.time()
    mesh = RT.open_mesh(2)
    try:
        from models.demos.blackhole.nc95.tt.fused.gdp_prefill import rust
        from models.demos.blackhole.nc95.tt.model import NC95Device

        m = NC95Device(mesh, max_ctx=(top + 1023) // 1024 * 1024, load_mtp=False)
        st = m.new_state(mtp=False)
        out["seconds"]["open"] = round(time.time() - begun, 1)
        for part in a.parts:
            t0 = time.time()
            if part == "layers":
                for text in a.layers:
                    out["layers"][text] = layers(m, st, text, corpus[text]["tokens"], a.out.replace(".json", f"_{text}.pt"))
                    print(text, out["layers"][text], flush=True)
            if part == "kl":
                for text in a.kl:
                    c = corpus[text]
                    h = torch.load(f"{a.dir}/{text}.pt").float()
                    ref = torch.cat([h[r0:r1] for r0, r1 in c["rows"]]) @ head.t()
                    runs = out["kl"][text] = {"first of the oracle": ref.argmax(-1).tolist()}
                    for seed in range(a.seeds + 1):
                        for arm in ARMS:
                            use(arm)
                            x = rows_logits(m, st, c["tokens"], c["rows"], SPAN if seed else 4 * SPAN, seed, a.noise)
                            assert x.shape == ref.shape and bool(torch.isfinite(x).all()), (text, arm, seed, x.shape, ref.shape)
                            s = runs[f"{arm} {seed}"] = score(x, ref)
                            print(text, arm, seed, "KL", sum(s["kl"]) / len(s["kl"]), "seconds", round(time.time() - t0, 1), flush=True)
                    save()
            if part == "fronts":
                toks = corpus[a.front_text]["tokens"]
                for cut, P in FRONTS:
                    r = {"cut": cut, "front": cut % 32, "tokens": P}
                    for arm in ARMS:
                        use(arm)
                        got = []
                        for stops in ((P,), (cut, P)):
                            m.reset_state(st)
                            for stop in stops:
                                m.prefill(toks[:stop], st, seg=4 * SPAN)
                            got.append(state_of(m, st))
                        r[arm] = difference(*got)
                    out["fronts"].append(r)
                    print(json.dumps(r), flush=True)
            if part == "cuts":
                from models.demos.blackhole.nc95.tt.fused import gdp_prefill

                texts, places = [corpus[t] for t in ("ctx8k_s", "ifb93", "ifb204", "ifb195", "long")], cuts()
                if a.cut_texts:
                    texts = json.load(open(a.cut_texts))[:24]
                    places = more_cuts(texts)
                with Seen(m, gdp_prefill) as seen:
                    for i, (text, at, cut, P) in enumerate(places):
                        toks = texts[text]["tokens"][at : at + P]
                        r = {"text": texts[text]["id"], "at": at, "cut": cut, "front": cut % 32, "tokens": P}
                        r["cpp"], whole = one_cut(m, st, seen, toks, cut, "cpp")
                        r["noise"], _ = one_cut(m, st, seen, toks, cut, "cpp", a.noise, (2000 if a.cut_texts else 1000) + i, whole)
                        r["rust"], _ = one_cut(m, st, seen, toks, cut, "rust")
                        out["cuts"].append(r)
                        print(texts[text]["id"], cut, P, *(f"{x} {r[x]['last']:.4f}" for x in ("cpp", "noise", "rust")), flush=True)
            out["seconds"][part] = round(time.time() - t0, 1)
            save()
        out["ran"], out["plans"], out["done"] = rust.RAN, rust.STATS, True
    finally:
        out["seconds"]["cards"] = round(time.time() - begun, 1)
        out["load"].append(load_avg())
        save()
        RT.close_mesh(mesh)
    ran = out["ran"]
    ok = all(ran[n][arm] > 0 and not ran[n]["cpp_because"] for n in ran for arm in ARMS) and not any(t["not the model's bits"] for t in out["layers"].values())
    print("ok", ok, json.dumps(ran), json.dumps(out["seconds"]), flush=True)
    return 0 if ok else 1


# ---------------------------------------------------------------------------------------------------- without cards
def reference(P, db, win, taps, gc, onw, S):
    """one layer on one card in float64: the outputs [rows, 64 H] and the last state [H, 128, 64]"""
    N, H = len(P), S.shape[0]
    C, d = H * (DK + NH * (DK + DV)), lambda x: x.double()
    x = torch.cat([d(win), d(P[:, :C])])
    y = sum(d(taps[j]) * x[j : j + N] for j in range(4))
    y = y * torch.sigmoid(y)
    unit = lambda v: v / torch.sqrt(v.square().sum(-1, keepdim=True) + 1e-6)  # noqa: E731
    q = unit(y[:, : H * DK].view(N, H, DK))
    k = unit(y[:, H * DK : H * DK * (1 + NH)].reshape(N, H, NH, DK))
    v = y[:, H * DK * (1 + NH) :].reshape(N, H, NH, DV)
    keep = torch.exp(d(gc[0, 32 : 32 + H]) * torch.nn.functional.softplus(d(db[:, :H]) + d(gc[0, :H]), threshold=40))
    beta = torch.sigmoid(d(db[:, H : H * (1 + NH)])).view(N, H, NH)
    s, o = d(S).clone(), torch.empty(N, H, DV, dtype=torch.float64)
    for t in range(N):
        s *= keep[t].view(H, 1, 1)
        for i in range(NH):
            ki = k[t, :, i]
            step = (v[t, :, i] - torch.bmm(ki[:, None], s)[:, 0]) * beta[t, :, i, None]
            s.baddbmm_(ki[:, :, None], step[:, None])
        o[t] = torch.bmm(q[t][:, None], s)[:, 0] * DK**-0.5
    z = d(P[:, C : C + H * DV]).view(N, H, DV)
    g = o * z * torch.sigmoid(z)
    g = g / torch.sqrt(g.square().mean(-1, keepdim=True) + 1e-5)
    return g.reshape(N, H * DV) * d(onw), s


def layer_errors(job):
    """rms error / rms of output and state, for C++ and Rust, and how many numbers differ between them"""
    torch.set_num_threads(1)
    file, layer, card = job
    r = torch.load(file, mmap=True)[layer]
    out, S = reference(*(r[n][card] for n in ("P", "db")), r["before"]["win"][card], *(r[n][card] for n in ("taps", "gc", "onw")), r["before"]["S"][card])
    res = {"layer": layer, "card": card, "window": all(torch.equal(r[arm]["win"][card], r["cpp"]["win"][card]) for arm in ARMS)}
    for name, want in (("out", out), ("S", S)):
        res[name] = [float((r[arm][name][card].double() - want).square().mean().sqrt() / want.square().mean().sqrt()) for arm in ARMS]
        res[f"{name}, other numbers"] = int((r["cpp"][name][card] != r["rust"][name][card]).sum())
    return res


def pooled(pairs):
    c, r = (math.sqrt(sum(x[i] ** 2 for x in pairs) / len(pairs)) for i in (0, 1))
    return {"cpp": c, "rust": r, "ratio": r / c}


def ratio(pairs):
    """the geometric mean of y / x over the pairs, and that times and by 2 standard errors of the logarithm"""
    d = torch.tensor([math.log(y / x) for x, y in pairs], dtype=torch.float64)
    mean, two = float(d.mean()), 2 * float(d.std()) / math.sqrt(len(d))
    return [math.exp(mean), math.exp(mean - two), math.exp(mean + two)]


def judge_cuts(rows):
    """M3b, fixed before the run. Rust / C++ of the last hidden row's difference, paired by cut, for all cuts and for those with one
    token before them: a fault if the mean logarithm is above 0 by more than 2 standard errors, undecided if it isn't but the
    geometric mean is above 1.10 (then more cuts), else it passes. All else is only for information."""
    v = {}
    for name, group in (("all", rows), ("front 1", [r for r in rows if r["front"] == 1])):
        each = lambda arm, get: ratio([[get(r["cpp"]), get(r[arm])] for r in group])  # noqa: B023, E731
        x = v[name] = {"cuts": len(group)}
        for arm in ("rust", "noise"):
            x[arm] = {k: each(arm, lambda r: r[k]) for k in ("last", "last 32", "behind", "S")}  # noqa: B023
            x[f"{arm}, layers, rows 0 to 3"] = [[each(arm, lambda r: r["layers"][i][n]) for n in range(4)] for i in range(len(group[0]["cpp"]["layers"]))]  # noqa: B023
        mean, low, _ = x["rust"]["last"]
        x["verdict"] = "fault" if low > 1 else "undecided" if mean > 1.10 else "passes"
    return v | {"ok": all(x["verdict"] == "passes" for x in v.values())}


def judge(d, errors):
    """The rules, fixed before the run. d: measure()'s record; errors: per text layer_errors() of every layer and card."""
    v, bad = {"layers": {}, "kl": {}, "fronts": {}}, []

    def rule(ok, what):
        if not ok:
            bad.append(what)

    for text, es in errors.items():
        rule(not d["layers"][text]["not the model's bits"], f"{text}: the replay with C++ isn't the model")
        rule(all(e["window"] for e in es), f"{text}: another window")
        for name in ("out", "S"):
            p, each = pooled([e[name] for e in es]), {}
            for e in es:
                each.setdefault(e["layer"], []).append(e[name])
            worst = max((pooled(x)["ratio"], n) for n, x in each.items())
            v["layers"][f"{text} {name}"] = p | {"worst": worst, "other numbers": sum(e[f"{name}, other numbers"] for e in es)}
            rule(p["ratio"] <= RULES["layers pooled"] and worst[0] <= RULES["layers each"], f"{text} {name}: error against float64")
    total = {}
    for text, runs in d["kl"].items():
        want, seeds = runs["first of the oracle"], sorted({int(k.split()[1]) for k in runs if k.split()[0] in ARMS})
        mean = lambda arm, seed: sum(runs[f"{arm} {seed}"]["kl"]) / len(want)  # noqa: E731
        first = {arm: runs[f"{arm} 0"]["first"] for arm in ARMS}
        r = v["kl"][text] = {"rows": len(want), **{arm: mean(arm, 0) for arm in ARMS}, "ratio": mean("rust", 0) / mean("cpp", 0),
                             "as the oracle": [sum(x == y for x, y in zip(first[arm], want)) for arm in ARMS],
                             "other first token than C++": sum(x != y for x, y in zip(*first.values())),
                             "seeds": {arm: [round(mean(arm, s), 6) for s in seeds if s] for arm in ARMS}}
        for arm in ARMS:
            for s in seeds:
                total.setdefault((arm, s), []).append(sum(runs[f"{arm} {s}"]["kl"]))
        rule(r["ratio"] <= RULES["kl each"], f"{text}: KL")
    if total:
        rows = sum(r["rows"] for r in v["kl"].values())
        mean = {k: sum(x) / rows for k, x in total.items()}
        v["kl pooled"] = {"rows": rows, **{arm: mean[arm, 0] for arm in ARMS}, "ratio": mean["rust", 0] / mean["cpp", 0],
                          "seeds, no rule": {arm: [mean[k] for k in sorted(mean) if k[0] == arm and k[1]] for arm in ARMS}}
        rule(v["kl pooled"]["ratio"] <= RULES["kl pooled"], "KL, all texts")
    for name in d["fronts"][0]["cpp"] if d["fronts"] else ():
        p = pooled([[r[arm][name] for arm in ARMS] for r in d["fronts"]]) if any(r["cpp"][name] for r in d["fronts"]) else None
        v["fronts"][name] = p or {"cpp": 0, "rust": max(r["rust"][name] for r in d["fronts"])}
        rule(p["ratio"] <= RULES["fronts"] if p else v["fronts"][name]["rust"] == 0, f"cut prompts: {name}")
    return v | {"bad": bad, "ok": not bad and d["done"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", help="n43_oracle.py's output (corpus.json, TEXT.pt)")
    ap.add_argument("--parts", nargs="+", default=["layers", "kl", "fronts"], choices=["layers", "kl", "fronts", "cuts"])
    ap.add_argument("--layers", nargs="+", default=["ifb93", "ctx8k_s"], help="texts: one of prose, one with code")
    ap.add_argument("--kl", nargs="+", default=["long", "ifb195", "ifb93", "ifb204", "ctx8k_g", "ctx8k_s", "ctx32k_g", "ctx32k_s"])
    ap.add_argument("--front-text", default="ctx8k_s")
    ap.add_argument("--cut-texts", help="cuts: the second set, from the first 24 texts of this file ([{id, tokens}])")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--noise", type=float, default=4e-5)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--judge", help="a record of this tool: compare with float64 and apply the rules, no cards")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not a.judge:
        torch.set_num_threads(a.threads)
        return measure(a)
    d, errors = json.load(open(a.judge)), {}
    with multiprocessing.get_context("spawn").Pool(a.workers) as pool:
        for text, t in d["layers"].items():
            errors[text] = pool.map(layer_errors, [(t["file"], n, c) for n in range(t["layers"]) for c in range(2)], chunksize=1)
    v = judge(d, errors)
    if d.get("cuts"):
        v["cuts"] = judge_cuts(d["cuts"])
        v["ok"] = v["ok"] and v["cuts"]["ok"]
    json.dump(v | {"errors": errors}, open(a.out, "w"), indent=1)
    for part in ("layers", "kl", "kl pooled", "fronts"):
        for k, x in v.get(part, {}).items() if part != "kl pooled" else [("all", v.get(part))]:
            print(part, k, json.dumps(x))
    for k in ("all", "front 1") if "cuts" in v else ():
        print("cuts", k, json.dumps({n: x for n, x in v["cuts"][k].items() if "layers" not in n}))
    print("ok", v["ok"], v["bad"])
    return 0 if v["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
