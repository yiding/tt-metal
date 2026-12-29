# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prompts with images on the cards against the CPU oracle (tools/vision_oracle.py; note `2026-12-29 - nc95 images in
the server`). One opening in the server's configuration, the server's own backend, the images' rows as the oracle used them
(rows_<--rows>.pt: nothing is encoded here).

serve  all image cases and some text prompts arrive while others decode, 1 to 4 live streams, greedy: replies as text,
       where each leaves the oracle's greedy reply and the oracle's margin there, accepted drafts beside the oracle's
cont   prompts that start inside an image, right before one and right after one (from the lane's own rows; the drafter's
       row before the start is rewritten): 24 greedy tokens and the drafts beside the cold prompt's
       After these two parts: no program that the open didn't make, no recording, no dropped miss.
tf     the oracle's reply fed, 3 rows per step, at 1 to 4 lanes, image and text cases mixed: KL(oracle || cards) and top
       token on reply rows. The text cases (tools/n43_oracle.py's corpus) show what the cards cost without images.
       Then the starts of `cont` again: KL to the oracle and to the cold prompt.
       Planted: the bare [IMG] embedding, rows one place late, two places swapped, the rows of two pictures exchanged.
places in every prefill pass of all parts: the rows that embed() put on each card, read back, for the target and the
       drafter's shifted input, against rows made here from the oracle's files by POSITION in the prompt: the saved rows at
       the [IMG] places, the table's everywhere else; and every row from the start to the end was given exactly once

Verdict. The places: bit for bit, no difference in any pass, and every planted error of places noticed by the same check.
The logits: each picture case's mean KL at most the upper end (95 %) of the highest text case of the run; a start from the
cache within 0.02 of cold; the bare [IMG] at least 5 times the case's KL. The KL of the other planted errors is only printed:
a run on two cases showed that KL can't see an error of one place (1.2 to 1.6 times the case's own, two places swapped: nothing),
so the verdict on places was moved from KL to the bits before the run on all cases."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import torch

from models.demos.blackhole.nc95.tools import n38_target_run as TR
from models.demos.blackhole.nc95.tools import n52_target_ref as REF
from models.demos.blackhole.nc95.tools.common import EOS, load_avg
from models.demos.blackhole.nc95.tt.image_ids import IMAGE_BIT, PLACE_BITS, PromptImage, PromptImages, place_ids

IMG = 10
ROWS = {"fp32": "fp32 pixels, fp32 encoder on the 4090, not rounded", "round": "those rounded to bf16",
        "px_tf": "bf16 pixels, tools/vision_check.py's tf32-fp16 on the 4090", "px_cuda": "bf16 pixels, bf16 encoder on the 4090"}
CASES = ("photo", "drawn", "two", "page", "receipt", "turn2", "three")
SERVE = ("photo", "math", "receipt", "page", "three", "ctx1k", "two", "drawn", "code", "turn2")  # page beside three: pictures of one size
MIXES = (("photo",), ("drawn",), ("two",), ("page",), ("receipt",), ("turn2",), ("three",), ("long",), ("ifb195",),
         ("ctx8k_g",), ("photo", "long"), ("two", "ctx8k_g", "receipt"), ("page", "long", "turn2", "three"),
         ("ifb195", "drawn", "photo", "two"))


class Set:
    """the oracle's cases with image ids in place of [IMG]"""

    def __init__(self, folder, rows, text, names=CASES):
        self.folder, self.images, self.cases, self.encodes = folder, {}, {}, {}
        n = 0
        for name in names:
            d = f"{folder}/{name}"
            if not os.path.exists(f"{d}/reply.json"):
                continue
            info, reply = json.load(open(d + "/prompt.json")), json.load(open(d + "/reply.json"))["tokens"]
            x, toks, used = torch.load(f"{d}/rows_{rows}.pt").float(), list(info["prompt"]), 0
            for im in info["images"]:
                at = [i for i in range(im["start"], im["start"] + im["tokens"]) if toks[i] == IMG]
                n += 1
                for i, v in zip(at, place_ids(n, len(at))):
                    toks[i] = v
                self.images[n], used = x[used : used + len(at)], used + len(at)
            assert used == x.shape[0], (name, used, x.shape)
            self.cases[name] = dict(P=len(toks), plain=list(info["prompt"]), rows=x, tokens=toks + reply, reply=reply, spans=info["images"],
                                    result=json.load(open(d + "/result.json")))
        C = {c["id"]: c for c in json.load(open(f"{text}/corpus.json"))}
        self.text, self.head = text, None
        for name in ("long", "ifb195", "ctx8k_g"):
            a, b = C[name]["rows"][0]
            self.cases[name] = dict(P=a + 1, tokens=C[name]["tokens"][: b + 1], reply=C[name]["tokens"][a + 1 : b + 1], spans=None)

    def prompt(self, name):
        c = self.cases[name]
        return c["tokens"][: c["P"]]

    def truth(self, name, table, stop=None):
        """[P, D] by position, from the oracle's files alone: the k-th [IMG] of the prompt has the k-th saved row"""
        c = self.cases[name]
        t = torch.tensor(c.get("plain") or self.prompt(name))
        x = table[t].float()
        if c.get("plain"):
            x[t == IMG] = c["rows"]
        return x[:stop]

    def of(self, tokens, change=None):
        """a new PromptImages for this list, as the adapter makes one per request (None: text)"""
        at = {}
        for i, t in enumerate(tokens):
            if t >= IMAGE_BIT:
                at.setdefault((t - IMAGE_BIT) >> PLACE_BITS, []).append(i)

        def enc(n):
            self.encodes[n] = self.encodes.get(n, 0) + 1
            return self.images[n] if change is None else change(n, self.images[n])

        # an image cut off by the list's end keeps all its rows: the places say which are read
        class Cut(PromptImage):
            def load(im):  # noqa: N805
                im.rows = im.encode()

        return PromptImages([Cut(n, str(n).encode(), p, lambda n=n: enc(n)) for n, p in at.items()]) if at else None

    def oracle(self, name, n):
        """logits [n, V] of the rows that predict reply tokens 1..n (row 0 is the prompt's own last row)"""
        if self.cases[name]["spans"] is not None:
            return torch.load(f"{self.folder}/{name}/logits_fp32.pt", mmap=True)[1 : n + 1].float()
        if self.head is None:
            from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint

            self.head = Checkpoint().f32("output.weight")
        P = self.cases[name]["P"]
        return torch.load(f"{self.text}/{name}.pt", mmap=True)[P : P + n].float() @ self.head.t()


def words(tokens):
    """the text, where mistral_common is installed (not in tt-metal's environment); else the ids"""
    try:
        from models.demos.blackhole.nc95.tools.common import decode

        return decode(tokens)
    except ImportError:
        return [int(t) for t in tokens]


class Places:
    """Reads back what embed() put on the cards and compares it, by position, with the truth of the prompt that loads now"""

    def __init__(self, table, read=None):
        self.table, self.read, self.now, self.given, self.done, self.passes = table, read, None, {}, [], 0

    def install(self, m):
        embed, fwd, mtp = m.embed, m.forward_x, m.mtp_x

        def my_embed(tokens):
            t = embed(tokens)
            self.given[id(t)] = (self.read(t), [int(v) for v in torch.as_tensor(tokens, dtype=torch.long).reshape(-1)])
            return t

        def my_fwd(x, st, pos, *a, **k):
            self.check("target", x, pos)
            return fwd(x, st, pos, *a, **k)

        def my_mtp(e, hidden, st, pos, *a, **k):
            self.check("drafter", e, pos)
            return mtp(e, hidden, st, pos, *a, **k)

        m.embed, m.forward_x, m.mtp_x = my_embed, my_fwd, my_mtp

    def prompt(self, name, truth):
        """a record; `now` is set to it whenever this prompt's passes run"""
        return {"name": name, "truth": truth, "target": [], "drafter": [], "wrong": {"target": 0, "drafter": 0}, "passes": 0}

    def check(self, kind, x, pos):
        got = self.given.pop(id(x), None)
        if got is None or self.now is None or not hasattr(pos, "nreal"):  # decode rows; no prompt of the gate
            return
        self.compare(kind, *got, int(pos), int(pos.front), int(pos.nreal))

    def compare(self, kind, cards, tokens, a, front, end):
        rec, P = self.now, len(self.now["truth"])
        want = self.table[0].float().expand(cards[0].shape[0], -1).clone()  # rows in front and behind: the pad token's
        at = torch.arange(a + front, a + end) + (kind == "drafter")
        inside = at < P
        r = want[front:end]
        r[inside] = rec["truth"][at[inside]]
        if not bool(inside.all()):  # the drafter's last row takes the reply's first token, a text token
            t0 = tokens[front:end][-1]
            r[-1] = self.table[t0].float() if int((~inside).sum()) == 1 and t0 < IMAGE_BIT else float("nan")
        bad = torch.zeros(len(want), dtype=torch.bool)
        for c in cards:
            bad |= (c != want).any(-1)
        rec["wrong"][kind] += int(bad.sum())
        rec[kind] += range(a + front, a + end)
        rec["passes"] += 1
        self.passes += 1

    def end(self, rec, start, rewritten=False, drafter=True):
        self.now = None
        P = len(rec["truth"])
        want = {"target": list(range(start, P)), "drafter": list(range(start - bool(rewritten), P)) if drafter else []}
        out = {"case": rec["name"], "P": P, "start": start, "passes": rec["passes"], "wrong": rec["wrong"],
               "all_given_once": all(rec[k] == want[k] for k in want)}
        out["ok"] = out["all_given_once"] and not any(rec["wrong"].values())
        self.done.append(out)
        return out


def kl(a, b):
    a, b = a.log_softmax(-1), b.log_softmax(-1)
    return (a.exp() * (a - b)).sum(-1).double()


def judge(ref, got):
    k, ta, tb = kl(ref, got), ref.argmax(-1), got.argmax(-1)
    top2 = ref.topk(2, -1).values
    sure = top2[:, 0] - top2[:, 1] >= 1.0
    blocks = [float(b.mean()) for b in k.split(32) if len(b) >= 16]  # neighbours are alike: the spread over blocks of 32
    g = torch.randint(0, max(1, len(blocks)), (4000, max(1, len(blocks))), generator=torch.Generator().manual_seed(0))
    ci = [float(torch.tensor(blocks)[g].mean(1).quantile(q)) for q in (0.025, 0.975)] if len(blocks) > 1 else None
    return {"rows": len(k), "kl_mean": float(k.mean()), "kl_blocks": [round(b, 4) for b in blocks], "kl_ci95": ci, "kl_median": float(k.median()), "kl_max": float(k.max()),
            "top1": float((ta == tb).double().mean()), "top1_where_sure": float((ta == tb)[sure].double().mean()) if sure.any() else None}


# ------------------------------------------------------------------------------------------------- serve, cont


class ServeRun(REF.RefRun):
    """RefRun whose prompts carry images: the backend is given them as the adapter does"""

    def __init__(self, a, m, be, prompts, plan, S, places):
        super().__init__(a, m, be, prompts, plan)
        chunk, last, per = be.prefill_chunk, be.prefill, {}
        self.undo = lambda: (be.__dict__.pop("prefill_chunk"), be.__dict__.pop("prefill"))
        names = {id(p["tokens"]): p["id"] for p in prompts}

        def im(t):  # one PromptImages for all chunks of a prompt
            if id(t) not in per:
                name = names[id(t)]
                truth = S.truth(name, places.table) if name in S.cases else places.table[torch.tensor(t)].float()
                per[id(t)] = (S.of(t), places.prompt(name, truth))
            places.now = per[id(t)][1]
            return per[id(t)][0]

        def my_chunk(lane, t, stop):
            chunk(lane, t, stop, images=im(t))
            places.now = None

        def my_last(lane, t, *r):
            out = last(lane, t, *r, images=im(t))
            d = be.last_prefix or {}
            places.end(per[id(t)][1], d.get("start", 0), d.get("drafter") == "rewrite")
            return out

        be.prefill_chunk, be.prefill = my_chunk, my_last


def serve(a, m, be, S, texts, places):
    order = [i for i in SERVE if i in S.cases or i in texts]
    prompts = [{"id": i, "tokens": S.prompt(i) if i in S.cases else list(texts[i]["tokens"])} for i in order]
    run = ServeRun(a, m, be, prompts, [(i, False, a.serve_tokens) for i in order], S, places)
    try:
        run.run()
    finally:
        run.undo()
    out = {}
    for s in run.done:
        steps = [st["emitted"][st["ids"].index(s["id"])] for st in run.steps if s["id"] in st["ids"]]
        r = {"P": s["P"], "end": s["end"], "tokens": s["gen"], "text": words(s["gen"]), "prefix": run.decisions.get(s["id"]),
             "tokens_per_step": round(sum(steps) / max(1, len(steps)), 3), "steps": len(steps)}
        if s["id"] in S.cases:
            c = S.cases[s["id"]]
            want = c["reply"]
            at = next((i for i, (x, y) in enumerate(zip(s["gen"], want)) if x != y), None)
            r["leaves_oracle_at"], r["oracle_tokens"] = at, len(want)
            if at:
                v = S.oracle(s["id"], at)[at - 1].log_softmax(-1)
                r["oracle_logprobs_there"] = {"oracle": float(v[want[at]]), "cards": float(v[s["gen"][at]])}
            if c["spans"] is not None:
                r["oracle_drafts"] = c["result"]["arms"]["fp32"].get("drafts")
        out[s["id"]] = r
        print("serve", s["id"], json.dumps({k: v for k, v in r.items() if k != "tokens"}, ensure_ascii=False), flush=True)
    return {"replies": out, "live": sorted({st["n"] for st in run.steps}), "not_done": [i for i in order if i not in out],
            "steps_with_page_and_three": sum({"page", "three"} <= set(st["ids"]) for st in run.steps),
            "chunks_beside_decode": sum(1 for x in run.chunks if not x["final"])}


def fresh(be):
    """nothing cached, on no lane and not on the host"""
    be.drop_holds()
    for l in range(be.lanes):
        be.cache.forget(l)
        be._lane_idle(l)
    for k in list(be.cache.store.entries):
        be.cache.store._drop(k)


def greedy_reply(be, S, places, name, tokens, n):
    from models.demos.blackhole.nc95.tt.sampling import GREEDY

    P, seg = len(tokens), be.seg
    lane = be.choose_lane(tokens, list(range(be.lanes)), True)
    if lane != 0:  # packed: a single stream decodes on lane 0
        be.swap_lanes(0, lane)
    im, rec = S.of(tokens), places.prompt(name, S.truth(name, places.table, P))
    places.now = rec
    for stop in range(seg, P, seg):
        be.prefill_chunk(0, tokens, stop, images=im)
    t0, _, drafts = be.prefill(0, tokens, GREEDY, True, False, images=im)
    first, d = [int(x) for x in drafts], dict(be.last_prefix or {})
    places.end(rec, d.get("start", 0), d.get("drafter") == "rewrite")
    gen, raw, verify = [int(t0)], [int(t0)], None
    while len(gen) < n and gen[-1] != EOS:
        p = P + len(gen) - 1
        em, drafts = be.spec_step({0: (gen[-1], drafts, p, GREEDY)})[0]
        em = [int(t) for t in em]
        raw += em
        gen += em
        verify = (p, len(em) - 1)
    be.release(0, emitted=gen, raw=raw, verify=verify)
    return {"tokens": gen, "first_drafts": first, "mode": d.get("mode"), "start": d.get("start"), "drafter": d.get("drafter")}


def to_host(m, be, lane=0):
    """the pool's release of an idle lane: its history goes to the host, the next prompt starts from there"""
    m._pools.pool._release_idle(lane)
    m._pools.sync()


def cuts(c):
    """starts worth testing: in the middle of an image, on its first place, right after its end, and (long prompts) 8192"""
    out = []
    for s in c["spans"]:
        out += [s["start"], s["start"] + s["tokens"] // 2, s["start"] + s["tokens"]]
    return sorted({x for x in out if 0 < x < c["P"]})


def cont(m, be, S, names, places):
    out = []
    for name in names:
        c, toks = S.cases[name], S.prompt(name)
        fresh(be)
        cold = greedy_reply(be, S, places, name, toks, 24)
        for cut, host in [(x, h) for x in cuts(c) for h in (False, True)]:  # the lane's own rows; from the host
            fresh(be)
            greedy_reply(be, S, places, name, toks[:cut], 1)
            if host:
                to_host(m, be)
            r = greedy_reply(be, S, places, name, toks, 24)
            r.update(case=name, cut=cut, cold_start=cold["start"], same_tokens=r["tokens"] == cold["tokens"],
                     same_first_drafts=r["first_drafts"] == cold["first_drafts"],
                     same_for=next((i for i, (x, y) in enumerate(zip(r["tokens"], cold["tokens"])) if x != y), 24))
            r["ok"] = r["start"] == cut and cold["start"] == 0 and r["same_for"] > 0 and (r["mode"], r["drafter"]) == (("host", "rewrite") if host else ("own", "stale"))
            out.append(r)
            print("cont", json.dumps({k: v for k, v in r.items() if k != "tokens"}), flush=True)
    return out


# ------------------------------------------------------------------------------------------------- tf


def feed(m, be, S, names, ready, n, rows):
    """ready(l, name) -> the lane's prompt is in, rows 0..P-1. Feeds reply tokens 0..n-1, returns [n, V] per lane"""
    from models.demos.blackhole.nc95.tt.decode import StepInputs, step_bucket
    from models.demos.blackhole.nc95.tt.lanes import LaneInputs
    import ttnn

    K, st = len(names), be.states[: len(names)]
    smax = be.one[0].smax
    key_ar = m.key_arange(smax)
    for l, i in enumerate(names):
        ready(l, i)
    inp = StepInputs(m, rows) if K == 1 else LaneInputs(m, K, rows)
    got = [[] for _ in names]
    for j in range(0, n, rows):
        ps = [S.cases[i]["P"] + j for i in names]
        for l, p in enumerate(ps):
            m.kv_grow(st[l], p + rows)
        x = torch.cat([m.emb[torch.tensor(S.cases[i]["tokens"][p : p + rows])].float() for i, p in zip(names, ps)])
        if K == 1:
            inp.set(x, ps[0])
            h = m.forward_x(inp.x, st[0], inp.devpos(key_ar, step_bucket(ps[0] + rows, smax)))
        else:
            inp.set(x, ps)
            h = m.forward_x(inp.x, st, inp.lanepos(key_ar, tuple(step_bucket(p + rows, smax) for p in ps)))
        lg = m.logits(h).float()
        ttnn.deallocate(h)
        for l in range(K):
            got[l].append(lg[l * rows : (l + 1) * rows].clone())
    return [torch.cat(g) for g in got]


def tf(a, m, be, S, names, places):
    out = {"mixes": [], "starts": [], "planted": []}
    n_of = lambda ids: min([a.tf_tokens] + [len(S.cases[i]["reply"]) - 1 for i in ids]) // a.tf_rows * a.tf_rows  # noqa: E731

    def cold(change=None, blind=False):
        def f(l, name):
            be.cache.forget(l)
            m.reset_state(be.states[l])
            be._state_changed(l)
            toks = S.prompt(name)
            if blind:
                toks = [IMG if t >= IMAGE_BIT else t for t in toks]
            im = S.of(toks, change)
            planted = blind or change is not None
            places.now = rec = places.prompt(name, S.truth(name, places.table))
            with be._image_rows().using(im):
                m.prefill(toks, be.states[l], seg=be.seg, mtp=True)
            f.places = places.end(rec, 0)
            if planted:
                places.done.pop()  # (judged with the planted errors)
        return f

    fresh(be)
    alone = {}
    for mix in MIXES:
        mix = tuple(i for i in mix if i in S.cases)
        if not mix:
            continue
        n = n_of(mix)
        for l, (name, lg) in enumerate(zip(mix, feed(m, be, S, mix, cold(), n, a.tf_rows))):
            assert bool(torch.isfinite(lg).all()), (mix, name, "non-finite logits")
            ref = S.oracle(name, n)
            r = dict(lanes=len(mix), lane=l, case=name, image=S.cases[name]["spans"] is not None, **judge(ref, lg))
            k = kl(ref, lg)
            worst = [(int(i), round(float(k[i]), 3), words(S.cases[name]["reply"][max(0, int(i) - 5) : int(i) + 2])) for i in k.topk(5).indices]
            print("tf", json.dumps(r), "worst rows", json.dumps(worst, ensure_ascii=False), flush=True)
            out["mixes"].append(dict(r, kl=[round(float(x), 5) for x in k], worst=worst))
            if len(mix) == 1:
                alone[name] = lg
    for name in names:
        own = next(r for r in out["mixes"] if r["case"] == name and r["lanes"] == 1)
        n, ref = own["rows"], S.oracle(name, own["rows"])
        mine, mark = [], len(out["planted"])
        nums = sorted({(t - IMAGE_BIT) >> PLACE_BITS for t in S.prompt(name) if t >= IMAGE_BIT})

        def swapped(_, x):
            x, i, j = x.clone(), len(x) // 3, 2 * len(x) // 3
            x[[i, j]] = x[[j, i]]
            return x

        def second(k, x):  # the first two pictures get each other's rows (cut, or repeated, to the size)
            if k not in nums[:2]:
                return x
            y = S.images[nums[1] if k == nums[0] else nums[0]]
            return y.repeat(-(-len(x) // len(y)), 1)[: len(x)]

        plants = [("one place late", cold(lambda _, x: x.roll(1, 0))), ("bare [IMG]", cold(blind=True)), ("two places swapped", cold(swapped))]
        if len(nums) > 1:
            plants.append(("two pictures exchanged", cold(second)))
        for kind, f in plants:
            lg = feed(m, be, S, (name,), f, n, a.tf_rows)[0]
            r = dict(case=name, kind=kind, to_cold=float(kl(alone[name], lg).mean()), **judge(ref, lg))
            r["places"], r["times_own_kl"] = f.places, round(r["kl_mean"] / own["kl_mean"], 2)
            w = f.places["wrong"]
            r["ok"] = w["target"] > 0 and w["drafter"] > 0 and (kind != "bare [IMG]" or r["kl_mean"] >= 5 * own["kl_mean"])
            out["planted"].append(r)
        for cut in cuts(S.cases[name]):
            fresh(be)
            greedy_reply(be, S, places, name, S.prompt(name)[:cut], 1)
            to_host(m, be)

            def cached(l, i):
                toks = S.prompt(i)
                places.now = rec = places.prompt(i, S.truth(i, places.table))
                t0, g, d = be.cache.prefill(0, toks, mtp=True, ready=None)
                places.end(rec, d.start, d.drafter == "rewrite")
                be._state_changed(0)
                cached.start, cached.how = d.start, (d.mode, d.drafter)

            with be._image_rows().using(S.of(S.prompt(name))):
                lg = feed(m, be, S, (name,), cached, n, a.tf_rows)[0]
            j, c = judge(ref, lg), judge(alone[name], lg)
            r = dict(case=name, cut=cut, start=cached.start, how=cached.how, to_oracle=j, cold_to_oracle=own["kl_mean"], to_cold=c)
            r["ok"] = cached.start == cut and abs(j["kl_mean"] - own["kl_mean"]) <= 0.02
            out["starts"].append(r)
            mine.append(c["kl_mean"])
            print("start", json.dumps(r), flush=True)
        for r in out["planted"][mark:]:
            r["starts_to_cold"] = max(mine)
            print("planted", json.dumps(r), flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, help="the oracle set (tools/vision_oracle.py)")
    ap.add_argument("--rows", default="fp32", choices=list(ROWS))
    ap.add_argument("--text", default="/data/q38fn-ws/validation/nc95-n43/oracle")
    ap.add_argument("--prompts", default="/data/q38fn-ws/validation/nc95-dp11/prompts.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parts", nargs="*", default=["serve", "cont", "tf"])
    ap.add_argument("--cases", nargs="*", default=list(CASES))
    ap.add_argument("--start-cases", nargs="*", default=["two", "three", "receipt", "drawn"], help="cases of cont, of the starts and planted errors in tf")
    ap.add_argument("--serve-tokens", type=int, default=200)
    ap.add_argument("--tf-tokens", type=int, default=240)
    ap.add_argument("--tf-rows", type=int, default=3)
    for k, v in dict(lanes=4, depth=2, pool=TR.POOL, trace_mb=192, gap_steps=8, seed=1).items():
        ap.add_argument("--" + k.replace("_", "-"), type=int, default=v)
    ap.add_argument("--dry", action="store_true", help="read the set and the plan, no cards")
    a = ap.parse_args(argv)
    a.prefill_only, a.cut_trace, a.fit_check, a.grammar, a.max_new = False, False, True, True, a.serve_tokens
    S = Set(a.dir, a.rows, a.text, a.cases)
    texts = {p["id"]: p for p in json.load(open(a.prompts))}
    names = [i for i in a.start_cases if i in S.cases]
    have = [i for i in CASES if i in S.cases]
    print("cases", {i: (c["P"], len(c["reply"])) for i, c in S.cases.items()}, "starts", {i: cuts(S.cases[i]) for i in names}, flush=True)
    if a.dry:
        return 0 if have == list(a.cases) and names else 3
    from models.demos.blackhole.nc95.tt import residency as RS

    print("the images' rows:", f"rows_{a.rows}.pt,", ROWS[a.rows], "| the oracle's logits from rows_fp32.pt", flush=True)
    out, t0 = {"args": vars(a), "load_start": load_avg(), "cases": have, "error": None,
                 "rows": {"file": f"rows_{a.rows}.pt", "made_with": ROWS[a.rows], "oracle_logits": "logits_fp32.pt"}}, time.time()
    mesh = m = be = None
    try:
        mesh, m, be, out["open"] = TR.open_target(a)
        import ttnn

        places = Places(m.emb, lambda t: [ttnn.to_torch(d).float().reshape(-1, m.d.dim) for d in ttnn.get_device_tensors(t)])
        places.install(m)
        e0, c0 = int(mesh.num_program_cache_entries()), TR.counters(m, be)
        if "serve" in a.parts:
            out["serve"] = serve(a, m, be, S, texts, places)
        if "cont" in a.parts:
            out["cont"] = cont(m, be, S, names, places)
        out["served"] = dict(new_programs=int(mesh.num_program_cache_entries()) - e0, d=TR.delta(c0, TR.counters(m, be)),
                             late_rows=be._image_rows().late, retries=be.stats["prefill_retries"],
                             hand_back_errors=be.stats["hand_back_errors"], seconds=round(time.time() - t0, 1))
        print("served", json.dumps(out["served"], default=str), flush=True)
        if "tf" in a.parts:
            mesh.set_program_cache_misses_allowed(True)  # (this part's own passes; the server never runs them)
            try:
                with RS.section(m, "tf"):
                    out["tf"] = tf(a, m, be, S, names, places)
            finally:
                mesh.set_program_cache_misses_allowed(False)
        out["places"] = dict(prompts=places.done, passes=places.passes, bad=[x for x in places.done if not x["ok"]],
                             pictures=sum(S.cases.get(x["case"], {}).get("plain") is not None for x in places.done))
        print("places", json.dumps({k: v for k, v in out["places"].items() if k != "prompts"}), "prompts", len(places.done), flush=True)
    except Exception as e:  # noqa: BLE001 (recorded; the verdict fails)
        out["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        out["load_end"], out["wall_s"] = load_avg(), round(time.time() - t0, 1)
        if mesh is not None:
            try:
                TR.close_target(mesh, m, be)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
    sv, d = out.get("served") or {}, (out.get("served") or {}).get("d") or {}
    v = {"no_error": out["error"] is None, "all_cases": have == list(a.cases), "parts": all(p in out for p in a.parts),
         "nothing_new_after_open": sv.get("new_programs") == 0 and not d.get("captures") and not d.get("mismatch"),
         "no_dropped": not d.get("dropped"), "clean": not (sv.get("late_rows") or sv.get("retries") or sv.get("hand_back_errors"))}
    pl = out.get("places") or {}
    v["places"] = bool(pl.get("pictures")) and not pl["bad"]
    if "serve" in out:
        v["served_1_to_4"] = out["serve"]["live"] == [1, 2, 3, 4] and not out["serve"]["not_done"]
        v["one_size_together"] = not {"page", "three"} <= set(have) or out["serve"]["steps_with_page_and_three"] > 0
    if "cont" in out:
        v["starts_served"] = bool(out["cont"]) and all(r["ok"] for r in out["cont"])
    if "tf" in out:
        mixes = out["tf"]["mixes"]
        top = max((r for r in mixes if not r["image"] and r["lanes"] == 1), key=lambda r: r["kl_mean"], default=None)
        out["kl_bound"] = top and top["kl_ci95"][1]
        v["pictures_as_text"] = bool(top) and any(r["image"] for r in mixes) and all(r["kl_mean"] <= out["kl_bound"] for r in mixes if r["image"])
        v["starts"] = bool(out["tf"]["starts"]) and all(r["ok"] for r in out["tf"]["starts"])
        v["planted_seen"] = bool(out["tf"]["planted"]) and all(r["ok"] for r in out["tf"]["planted"])
    out["verdict"], out["ok"] = v, all(v.values())
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    print("vision card gate", "PASS" if out["ok"] else "FAIL", v, "wall", out["wall_s"], out["error"] or "", flush=True)
    return 0 if out["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
