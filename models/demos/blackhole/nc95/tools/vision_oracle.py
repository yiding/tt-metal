# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Prompts with images for the CPU oracle: what the reference numbers of the cards' gate are made from.

    export TT_METAL_SIMULATOR=... PYTHONPATH=$PWD
    /data/venvs/vllm-q38fn-cuda/bin/python -m models.demos.blackhole.nc95.tools.vision_oracle build --dir D
    /data/venvs/nc95-cpu/bin/python       -m models.demos.blackhole.nc95.tools.vision_oracle run   --dir D

build  draws or copies the images, tokenizes the chats with the served mistral_common (images included) and encodes
       every image in the ways of ARMS (vision_check.kinds): the base is fp32 pixels, fp32 encoder, rows not rounded.
run    per arm one pass over the prompt with its rows; on the base the greedy reply; then the reply's tokens after each
       arm's prompt: logits, KL to the base, where the arm's greedy reply would leave the base's, and for --reply-arms
       that do leave it their own greedy reply. The drafter's chains on the base, with and without the images' rows.
       The arm "blind" leaves the [IMG] places at the token's own embedding: how much the logits owe to the image.
       One process per --only group is the way to use many cores (the GDP recurrence is serial).
"""

import argparse
import json
import os
import shutil
import time

import torch
import torch.nn.functional as F

from models.demos.blackhole.nc95.tools.common import EOS, TOKENIZER, load_avg

ARMS = {  # name: kind of rows (vision_check.kinds); "round": the base's rows rounded to bf16
    "fp32": "fp32 cuda",
    "floor": "fp32 cpu",  # another device's rounding: what a KL of "nothing" looks like
    "round": None,
    "px": "bf16 pixels, fp32",
    "tf": "tf32-fp16",
    "px_tf": "bf16 pixels, tf32-fp16",
    "px_cuda": "bf16 pixels, bf16 cuda",  # the same rows as from fp32 pixels: the encoder casts them first
    "px_cpu": "bf16 pixels, bf16 cpu",
    "px_ref": "bf16 pixels, bf16 reference",
    "blind": None,
}
FEW = {"three": ("fp32", "round", "px", "px_tf", "px_cuda")}  # 9291 tokens: only the arms that decide something
PHOTOS = "/data/q38fn-ws/validation/e2/data/realworldqa/images"
WORDS = "ANCHOR BASALT CANDLE DOLPHIN EMBER FALCON GRANITE HARBOR INDIGO JUNIPER KETTLE LANTERN MARBLE NECTAR ORCHID PEBBLE QUARTZ RAVEN SADDLE THISTLE UMBER VELVET WALNUT XENON YARROW ZEPHYR".split()  # fmt: skip
COLORS = {"red": (214, 40, 40), "blue": (30, 80, 200), "green": (30, 140, 60), "orange": (240, 140, 20)}


def simple():
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("RGB", (448, 448), "white")
    d = ImageDraw.Draw(im)
    d.text((70, 30), "HELLO 42", fill="black", font=ImageFont.load_default(64))
    d.ellipse([50, 180, 200, 330], fill=COLORS["red"])
    d.rectangle([250, 180, 400, 330], fill=COLORS["blue"])
    d.polygon([(224, 350), (170, 435), (278, 435)], fill=COLORS["green"])
    return im


def page(seed):
    """1540 x 1540, 3 x 3 cells: in each a word, a number and a colored shape. Returns the image and what is in it."""
    from PIL import Image, ImageDraw, ImageFont

    g = torch.Generator().manual_seed(seed)
    words = [WORDS[i] for i in torch.randperm(len(WORDS), generator=g)[:9]]
    im = Image.new("RGB", (1540, 1540), (250, 248, 240))
    d = ImageDraw.Draw(im)
    cells = []
    for n, word in enumerate(words):
        r, c = divmod(n, 3)
        x, y = 20 + c * 505, 20 + r * 505
        number = int(torch.randint(100, 1000, (1,), generator=g))
        color = list(COLORS)[int(torch.randint(0, 4, (1,), generator=g))]
        shape = ("circle", "square")[int(torch.randint(0, 2, (1,), generator=g))]
        d.rectangle([x, y, x + 490, y + 490], outline=(90, 90, 90), width=4)
        d.text((x + 30, y + 30), word, fill="black", font=ImageFont.load_default(70))
        d.text((x + 30, y + 130), str(number), fill="black", font=ImageFont.load_default(60))
        (d.ellipse if shape == "circle" else d.rectangle)([x + 180, y + 240, x + 380, y + 440], fill=COLORS[color])
        cells.append([word, number, color, shape])
    return im, cells


def receipt():
    """A till receipt in small print: 620 x 900 pixels, letters 11 pixels high and less."""
    from PIL import Image, ImageDraw, ImageFont

    g = torch.Generator().manual_seed(9)
    im = Image.new("RGB", (620, 900), (252, 252, 250))
    d = ImageDraw.Draw(im)
    f = ImageFont.load_default(15)
    d.text((190, 20), "NORTH PIER STORES No. 5817", fill=(40, 40, 40), font=f)
    items, y = [], 70
    names = "rye bread,oat milk,plums 1kg,feta,green tea,soap,batteries AA,matches,lentils,paper towels,honey,razor blades,olives,yeast,candles,rice 2kg,mustard".split(",")  # fmt: skip
    for name in names:
        n, cents = int(torch.randint(1, 5, (1,), generator=g)), int(torch.randint(79, 1299, (1,), generator=g))
        items.append([n, name, f"{n * cents / 100:.2f}"])
        d.text((40, y), f"{n} x", fill=(60, 60, 60), font=f)
        d.text((100, y), name, fill=(60, 60, 60), font=f)
        d.text((330, y), f"{cents / 100:.2f}", fill=(60, 60, 60), font=f)
        d.text((480, y), items[-1][2], fill=(60, 60, 60), font=f)
        y += 42
    total = f"{sum(float(i[2]) for i in items):.2f}"
    d.text((330, y + 10), f"TOTAL          {total}", fill=(20, 20, 20), font=f)
    return im, {"items": items, "total": total}


def cases():
    from PIL import Image

    def photo(name):
        return Image.open(os.path.join(PHOTOS, name)).convert("RGB")

    p1, c1 = page(1)
    p2, c2 = page(2)
    p3, c3 = page(3)
    p4, c4 = page(4)
    yield "photo", [("user", [photo("0737.webp"), "Describe this photo in two or three sentences. Which animals are in it, and how many?"])], "a slope with ivy, deer (about five), a fence behind them"  # fmt: skip
    yield "drawn", [("user", [simple(), "What text is written in this picture, and which shapes in which colors are below it? Say where each one is."])], "HELLO 42; red circle left, blue square right, green triangle at the bottom"  # fmt: skip
    yield "two", [("user", ["First image:", photo("0151.webp"), "Second image:", photo("0142.webp"), "What does the sign in the first image say, and what animal is in the second image? Answer in full sentences."])], "sign: 1, 101-116; a dog (brown, black collar) on wet asphalt"  # fmt: skip
    yield "page", [("user", [p1, "This page has nine cells. List them row by row: the word, the number, and the color and shape in each cell."])], c1  # fmt: skip
    till, bought = receipt()
    yield "receipt", [("user", [till, "Copy the lines of this receipt as a table: quantity, article, price per piece, sum. Then give the number of the shop and the total."])], bought  # fmt: skip
    yield "turn2", [
        ("user", [photo("0000.webp"), "What are the three objects in this photo?"]),
        ("assistant", "They are three game consoles standing side by side on a desk."),
        ("user", ["Which one is the smallest, and what color is it? Describe the other two as well."]),
    ], "the middle one, white; a black one on its left and a black one on its right"  # fmt: skip
    yield "three", [("user", [p2, p3, p4, "These are three pages of nine cells each. For every page give the word and the number in the last cell (bottom right), and say what color and shape is in it."])], [c2[8], c3[8], c4[8]]  # fmt: skip


def build(args):
    from mistral_common.protocol.instruct.chunk import ImageChunk, TextChunk
    from mistral_common.protocol.instruct.messages import AssistantMessage, UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from PIL import Image

    from models.demos.blackhole.nc95.tools.nc95_vision_host import NC95VisionEncoder
    from models.demos.blackhole.nc95.tools.vision_check import encode_kinds

    tok = MistralTokenizer.from_file(TOKENIZER)
    grid, todo, every = NC95VisionEncoder("off").grid, [], {}
    for name, chat, content in cases():
        d = os.path.join(args.dir, name)
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d)
        msgs, shown, files = [], [], []
        for role, parts in chat:
            if role == "assistant":
                msgs.append(AssistantMessage(content=parts))
                shown.append([role, parts])
                continue
            chunks, line = [], []
            for p in parts:
                if isinstance(p, Image.Image):
                    files.append(f"image{len(files)}.png")
                    p.save(os.path.join(d, files[-1]))
                    chunks.append(ImageChunk(image=Image.open(os.path.join(d, files[-1]))))
                    line.append({"image": files[-1], "pixels": [p.height, p.width]})
                else:
                    chunks.append(TextChunk(text=p))
                    line.append(p)
            msgs.append(UserMessage(content=chunks))
            shown.append([role, line])
        out = tok.encode_chat_completion(ChatCompletionRequest(messages=msgs, reasoning_effort=args.effort))
        ids, images = out.tokens, [torch.tensor(im) for im in out.images]
        spans, at = [], 0
        for im in images:
            r, c = grid(im)
            at = ids.index(10, at)
            want = ([10] * c + [12]) * r
            want[-1] = 13
            assert ids[at : at + len(want)] == want
            spans.append({"start": at, "tokens": len(want), "grid": [r, c]})
            at += len(want)
            every[name, len(spans) - 1] = im
        todo.append((name, len(images), ids.count(10)))
        torch.save([im.clone() for im in images], os.path.join(d, "pixels.pt"))
        info = {"id": name, "effort": args.effort, "chat": shown, "content": content, "prompt": ids, "images": spans}
        with open(os.path.join(d, "prompt.json"), "w") as f:
            json.dump(info, f, indent=1)
        print(name, len(ids), "tokens,", spans, flush=True)
    for name, count, places in todo:
        arms = [a for a in arms_of(name, ARMS) if a != "blind"]
        ims = {k: im for k, im in every.items() if k[0] == name}
        got = encode_kinds(ims, [ARMS[a] for a in arms if ARMS[a]], args)
        for arm in arms:
            kind = ARMS[arm]
            x = torch.cat([got[kind or ARMS["fp32"]][name, i] for i in range(count)])
            assert x.shape == (places, 3072)
            if arm == "round":
                x = x.to(torch.bfloat16)
            torch.save(x.float(), os.path.join(args.dir, name, f"rows_{arm}.pt"))


def kl(ref, got):
    a, b = F.log_softmax(ref.double(), -1), F.log_softmax(got.double(), -1)
    return (a.exp() * (a - b)).sum(-1)


def copy_state(st):
    """The oracle replaces the tensors of a state, it never writes into them: copying the dicts is enough."""
    return {"pos": st["pos"], "layers": [dict(x) for x in st["layers"]], "mtp": dict(st["mtp"])}


def greedy(m, jobs, max_new):
    """jobs: [(state after the prompt, logits of its last row)], continued together. Returns tokens and logits of each."""
    out = [([], [lg]) for _, lg in jobs]
    states = [copy_state(st) for st, _ in jobs]
    active, t0 = list(range(len(jobs))), time.time()
    for step in range(max_new):
        for i in active:
            out[i][0].append(int(out[i][1][-1].argmax()))
        active = [i for i in active if out[i][0][-1] != EOS and len(out[i][0]) < max_new]
        if not active:
            break
        hs = m.forward_multi([([out[i][0][-1]], states[i]) for i in active])
        for i, h in zip(active, hs):
            out[i][1].append(F.linear(h.float(), m.head)[0])
        if step % 50 == 0:
            print(f"step {step}, {len(active)} running, {time.time() - t0:.0f} s, load {load_avg()}", flush=True)
    return [(toks, torch.stack(lgs)) for toks, lgs in out]


def arms_of(name, wanted):
    return [a for a in wanted if a in FEW.get(name, ARMS)]


def run(args):
    from models.demos.blackhole.nc95.reference.model import NC95, chain_acceptance
    from models.demos.blackhole.nc95.tools.common import decode

    torch.set_num_threads(args.threads)
    m = NC95()
    for name in args.only or [c for c in sorted(os.listdir(args.dir)) if os.path.exists(f"{args.dir}/{c}/prompt.json")]:
        d = os.path.join(args.dir, name)
        prompt = json.load(open(d + "/prompt.json"))["prompt"]
        P, arms = len(prompt), arms_of(name, args.arms)
        rows = {a: None if a == "blind" else torch.load(f"{d}/rows_{a}.pt") for a in arms}
        after, first, hidden = {}, {}, {}
        m.ecache_cap = 0
        for arm in arms:
            t0, st = time.time(), m.new_state()
            h = m.forward_multi([(prompt, st, rows[arm])])[0]
            after[arm], first[arm] = st, F.linear(h[-1].float(), m.head)
            hidden[arm] = h if arm == "fp32" else h[-1:].clone()
            print(f"{name} {arm}: prompt {P} tokens {time.time() - t0:.0f} s, load {load_avg()}", flush=True)
        m.ecache_cap = args.ecache
        gen, dec = greedy(m, [(after["fp32"], first["fp32"])], args.max_new)[0]
        n = len(gen)
        print(f"=== {name} ({n} tokens)\n{decode(gen)}\n", flush=True)
        with open(d + "/reply.json", "w") as f:
            json.dump({"tokens": gen, "text": decode(gen), "ended": gen[-1] == EOS}, f, indent=1)
        m.ecache_cap = 0
        m.ecache.clear()

        res, ref, want = {"prompt_tokens": P, "reply_tokens": n, "arms": {}}, None, torch.tensor(gen)
        hs = m.forward_multi([(gen[:-1], copy_state(after[a])) for a in arms]) if n > 1 else []
        for arm, h in zip(arms, hs):
            lg = torch.cat([first[arm][None], F.linear(h.float(), m.head)])  # row j predicts reply token j
            torch.save(lg, f"{d}/logits_{arm}.pt")
            off = (lg.argmax(-1) != want).nonzero().flatten().tolist()
            r = {"nll": float(-F.log_softmax(lg.double(), -1).gather(1, want[:, None]).mean())}
            r["top_token_differs"], r["reply_leaves_at"] = len(off), off[0] if off else None
            if arm == "fp32":
                ref = lg
                r["kl_token_by_token"] = [float(x) for x in (kl(lg, dec).mean(), kl(lg, dec).max())]
                full = torch.cat([hidden[arm], h])
                torch.save(full[P - 1 :].clone(), f"{d}/hidden_{arm}.pt")
                seq = prompt + gen[:-1]
                drafts = m.mtp_chain(seq, full, images=rows[arm])
                torch.save(drafts[P - 1 :].clone(), f"{d}/drafts_{arm}.pt")
                r["drafts"] = chain_acceptance(drafts, seq, start=P - 1)
                r["drafts, drafter without the rows"] = chain_acceptance(m.mtp_chain(seq, full), seq, start=P - 1)
            else:
                k = kl(ref, lg)
                torch.save(k, f"{d}/kl_{arm}.pt")
                r["kl_mean"], r["kl_max"], r["kl_median"] = float(k.mean()), float(k.max()), float(k.median())
            res["arms"][arm] = r
            print(name, arm, json.dumps(r), flush=True)
        with open(d + "/result.json", "w") as f:
            json.dump(res, f, indent=1)

        left = [a for a in args.reply_arms if a in arms and res["arms"][a]["reply_leaves_at"] is not None]
        m.ecache_cap = args.ecache
        for arm, (toks, _) in zip(left, greedy(m, [(after[a], first[a]) for a in left], args.max_new) if left else []):
            res["arms"][arm]["own_reply"] = {"tokens": toks, "text": decode(toks)}
            print(f"=== {name}, greedy reply with {arm}\n{decode(toks)}\n", flush=True)
        with open(d + "/result.json", "w") as f:
            json.dump(res, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["build", "run"])
    ap.add_argument("--dir", required=True)
    ap.add_argument("--effort", default="low")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--ecache", type=int, default=2400, help="expert LRU while decoding (25 MB each)")
    ap.add_argument("--max-new", type=int, default=400)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--arms", nargs="*", default=list(ARMS), help="fp32 comes first")
    ap.add_argument("--reply-arms", nargs="*", default=["px_tf", "px_cuda", "px_cpu", "px_ref"])
    ap.add_argument("--ref", default="/data/nemochonk-eval/ref", help="build: the reference's source tree")
    args = ap.parse_args()
    (build if args.mode == "build" else run)(args)


if __name__ == "__main__":
    main()
