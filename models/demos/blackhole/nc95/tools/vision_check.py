# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The image encoder (tools/nc95_vision_host.py) on the real weights against code that isn't ours, and its times.

    P=/data/venvs/vllm-q38fn-cuda/bin/python;  export TT_METAL_SIMULATOR=... PYTHONPATH=$PWD
    $P -m models.demos.blackhole.nc95.tools.vision_check ref   --out ref.json     # the reference's own classes
    $P -m models.demos.blackhole.nc95.tools.vision_check hf    --out hf.json      # Transformers' PixtralVisionModel
    $P -m models.demos.blackhole.nc95.tools.vision_check variants --out variants.json  # every precision against fp64 and fp32
    $P -m models.demos.blackhole.nc95.tools.vision_check odd   --out odd.json     # odd pictures: is fp16 wide enough in the attention?
    $P -m models.demos.blackhole.nc95.tools.vision_check prep  --out prep.json    # mistral_common's tokens and grid()
    $P -m models.demos.blackhole.nc95.tools.vision_check time  --out time.json    # medians, memory, load time

ref   VisionTransformer, PatchMerger, VisionLanguageAdapter and RMSNorm imported from the reference's source tree
      (--ref) and filled by its own load_weights, run outside an engine on --device. Its import of
      PixtralVisionRotaryEmbedding, used only by its Transformers-format tower, gets an alias: the installed
      Transformers calls the class PixtralRotaryEmbedding. Use --device cpu: the tree isn't compiled, and its CPU platform's attention op
      has no CUDA version.
hf    PixtralVisionModel with q and k permuted for its pairs (i, i + half); norm, merge (F.unfold) and adapter written
      here with torch's functions.
Both also run with each error of PLANTED put into our encoder: the check must notice every one.
"""

import argparse
import contextlib
import dataclasses
import json
import math
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

from models.demos.blackhole.nc95.reference.checkpoint import Checkpoint
from models.demos.blackhole.nc95.tools import nc95_vision_host as V

SIZES = [(448, 448), (1024, 1024), (1540, 1540), (1540, 560)]


def photo(h, w, seed=0):
    """A drawn picture (PIL, h x w before mistral_common's resize): gradient, shapes, text."""
    from PIL import Image, ImageDraw

    y, x = torch.meshgrid(torch.linspace(0, 1, h), torch.linspace(0, 1, w), indexing="ij")
    im = Image.fromarray((torch.stack([x, y, 1 - x * y], -1) * 220).to(torch.uint8).numpy())
    d = ImageDraw.Draw(im)
    g = torch.Generator().manual_seed(seed)
    for k in range(12):
        a, b, s = (torch.rand(3, generator=g) * torch.tensor([w, h, min(h, w) / 4])).tolist()
        color = tuple(torch.randint(0, 255, (3,), generator=g).tolist())
        (d.ellipse if k % 2 else d.rectangle)([a, b, a + s, b + s], fill=color)
        d.text((b % w, a % h), f"nc95 {k}", fill=(0, 0, 0))
    return im


def image_encoder():
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    return MistralTokenizer.from_file(V.DEFAULT_DIR + "/tekken.json").instruct_tokenizer.mm_encoder


def preprocess(pil, enc=None):
    from mistral_common.protocol.instruct.chunk import ImageChunk

    r = (enc or image_encoder())(ImageChunk(image=pil))
    return r.tokens, torch.tensor(r.image)


def compare(a, b):
    a, b = a.double(), b.double()
    d = (a - b).norm(dim=1) / b.norm(dim=1)
    return {
        "rel_err": float((a - b).norm() / b.norm()),
        "worst_row_rel_err": float(d.max()),
        "median_row_rel_err": float(d.median()),
        "corr": float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1]),
        "max_abs": float((a - b).abs().max()),
        "ref_max_abs": float(b.abs().max()),
    }


# ----------------------------------------------------------------------------------------------- errors put in on purpose
_ROPE, _NORM, _GELU, _MERGE, _LINEAR = V.rope_2d, V.rms_norm, F.gelu, V.merge_patches, F.linear


def _axes(cfg, rows, cols, device):
    return tuple(torch.cat(t.chunk(2, -1)[::-1], -1) for t in _ROPE(cfg, rows, cols, device))


def _table(cfg, rows, cols, device):
    """Positions stretched to the full 110 patches, as if the table had been made for the image's size."""
    side = cfg.image_size // cfg.patch
    dim = cfg.hidden // cfg.heads
    f = 1.0 / (cfg.theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    r = torch.outer(torch.arange(rows, device=device) * (side / rows), f[::2])
    c = torch.outer(torch.arange(cols, device=device) * (side / cols), f[1::2])
    a = torch.cat([r[:, None].expand(-1, cols, -1), c[None].expand(rows, -1, -1)], -1).flatten(0, 1)
    return a.cos(), a.sin()


def _halves(x, cos, sin):
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


def _biased(x, w, bias=None):
    return _LINEAR(x, w) + (0.01 if w.shape[0] == 3072 else 0)


def _eps(value):
    return lambda x, w, eps: _NORM(x, w, value)


PLANTED = {
    "rope axes swapped": (V, "rope_2d", _axes),
    "rope positions stretched": (V, "rope_2d", _table),
    "rope pairs (i, i + half)": (V, "rotate", _halves),
    "merge patch by patch": (
        V,
        "merge_patches",
        lambda x, r, c, m: x.view(r // m, m, c // m, m, -1).permute(0, 2, 1, 3, 4).flatten(0, 1).flatten(1),
    ),
    "merge order of the four": (
        V,
        "merge_patches",
        lambda x, r, c, m: x.view(r // m, m, c // m, m, -1).permute(0, 2, 4, 3, 1).flatten(0, 1).flatten(1),
    ),
    "exact gelu": (F, "gelu", lambda x, approximate="none": _GELU(x)),
    "a bias of 0.01 in the adapter": (F, "linear", _biased),
}


@contextlib.contextmanager
def planted(name):
    owner, attr, wrong = PLANTED[name]
    right = getattr(owner, attr)
    setattr(owner, attr, wrong)
    try:
        yield
    finally:
        setattr(owner, attr, right)


# --------------------------------------------------------------------------------------------------- code that isn't ours
def reference_model(path, device, dtype):
    """The reference's image half, filled by its own PixtralForConditionalGeneration.load_weights."""
    import types

    import transformers.models.pixtral.modeling_pixtral as mp

    if not hasattr(mp, "PixtralVisionRotaryEmbedding"):
        mp.PixtralVisionRotaryEmbedding = mp.PixtralRotaryEmbedding
    # The tree isn't compiled, so its CUDA platform can't be imported (vllm._C_stable_libtorch). Its CPU platform takes
    # the same classes with plain torch operations (RMSNorm, scaled_dot_product_attention); the tensors are on --device.
    os.environ["VLLM_TARGET_DEVICE"] = "cpu"
    sys.path.insert(0, path)
    import vllm

    assert vllm.__file__.startswith(path), vllm.__file__
    from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config
    from vllm.distributed import init_distributed_environment, initialize_model_parallel
    from vllm.model_executor.layers.layernorm import RMSNorm
    from vllm.model_executor.models import pixtral as px

    params = Checkpoint().params
    v, eps = params["vision_encoder"], params["norm_eps"]
    names = {f for f in px.VisionEncoderArgs.__dataclass_fields__}
    args = px.VisionEncoderArgs(**{k: x for k, x in v.items() if k in names})
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
            if not torch.distributed.is_initialized():
                init_distributed_environment(1, 0, "tcp://127.0.0.1:29577", 0, backend="gloo")
                initialize_model_parallel(1, 1)
            with torch.device(device):
                m = types.SimpleNamespace(
                    vision_args=args,
                    vision_encoder=px.VisionTransformer(args),
                    pre_mm_projector_norm=RMSNorm(args.hidden_size, eps=1e-5),
                    patch_merger=px.PatchMerger(args.hidden_size, args.spatial_merge_size, use_mlp_bias=False),
                    vision_language_adapter=px.VisionLanguageAdapter(args, dim=params["dim"]),
                    language_model=types.SimpleNamespace(load_weights=lambda ws: [w for w in ws]),
                )
    finally:
        torch.set_default_dtype(old)
    # MistralLarge5ForConditionalGeneration.__init__ (model.py:1237)
    m.vision_language_adapter.gelu.approximate = "tanh" if v["projector_gelu_tanh_approximate"] else "none"
    m.pre_mm_projector_norm.variance_epsilon = eps
    ck = Checkpoint()
    filled = [n for n in ck.names() if n.startswith(V.PREFIXES)]
    px.PixtralForConditionalGeneration.load_weights(m, ((n, ck.get(n)) for n in filled))
    # Its CPU platform packs linear weights with its compiled kernels; take its own fallback (layers/utils.py) instead.
    for part in (m.vision_encoder, m.patch_merger, m.vision_language_adapter):
        for layer in part.modules():
            if hasattr(layer, "quant_method"):
                layer.cpu_linear = F.linear
    attn = m.vision_encoder.attn_backend
    print(f"reference: {px.__file__}, attention backend {attn}, {len(filled)} tensors", flush=True)

    @torch.no_grad()
    def run(image):
        im = image.to(device, dtype)
        out = px.PixtralForConditionalGeneration._process_image_input(m, {"images": [im]})[0]
        return out.float().cpu()

    run.info = {"file": px.__file__, "attention": str(attn), "tensors": len(filled), "projector_eps": eps}
    run.owner = m.vision_encoder.transformer
    run.set_eps = lambda e: setattr(m.pre_mm_projector_norm, "variance_epsilon", e)
    return run


def transformers_model(device, dtype):
    from transformers import PixtralVisionConfig, PixtralVisionModel

    ck = Checkpoint()
    v, eps = ck.params["vision_encoder"], ck.params["norm_eps"]
    d, heads = v["hidden_size"], v["num_attention_heads"]
    cfg = PixtralVisionConfig(
        hidden_size=d,
        intermediate_size=v["intermediate_size"],
        num_hidden_layers=v["num_hidden_layers"],
        num_attention_heads=heads,
        num_channels=3,
        image_size=v["image_size"],
        patch_size=v["patch_size"],
        hidden_act="silu",
        rope_theta=v["rope_theta"],
        rope_parameters={"rope_type": "default", "rope_theta": v["rope_theta"]},
        attn_implementation="sdpa",
    )
    m = PixtralVisionModel(cfg)
    names = {
        "attention.wo": "attention.o_proj",
        "attention.wq": "attention.q_proj",
        "attention.wk": "attention.k_proj",
        "attention.wv": "attention.v_proj",
        "feed_forward.w1": "feed_forward.gate_proj",
        "feed_forward.w2": "feed_forward.down_proj",
        "feed_forward.w3": "feed_forward.up_proj",
    }
    sd = {}
    for n in ck.names():
        if not n.startswith("vision_encoder."):
            continue
        t, k = ck.f32(n).clone(), n.removeprefix("vision_encoder.")
        if ".wq." in k or ".wk." in k:  # neighbouring pairs -> (i, i + half)
            t = t.view(heads, d // heads // 2, 2, d).transpose(1, 2).reshape(d, d)
        for a, b in names.items():
            k = k.replace(a, b)
        sd[k] = t
    m.load_state_dict(sd, strict=True)
    m = m.to(device, dtype).eval()
    W = {
        n: ck.get(n + ".weight").to(device, dtype)
        for n in (
            "pre_mm_projector_norm",
            "patch_merger.merging_layer",
            "vision_language_adapter.w_in",
            "vision_language_adapter.w_out",
        )
    }

    use = {"eps": eps}

    @torch.no_grad()
    def run(image):
        rows, cols = image.shape[1] // 14, image.shape[2] // 14
        x = m(image[None].to(device, dtype)).last_hidden_state[0]
        x = F.rms_norm(x, (d,), W["pre_mm_projector_norm"], use["eps"])
        x = F.unfold(x.T.reshape(1, d, rows, cols), kernel_size=2, stride=2)[0].T
        x = F.linear(F.linear(x, W["patch_merger.merging_layer"]), W["vision_language_adapter.w_in"])
        x = 0.5 * x * (1 + torch.tanh(math.sqrt(2 / math.pi) * (x + 0.044715 * x**3)))
        return F.linear(x, W["vision_language_adapter.w_out"]).float().cpu()

    run.info = {"class": "transformers PixtralVisionModel", "projector_eps": eps}
    run.owner = m.transformer
    run.set_eps = lambda e: use.update(eps=e)
    return run


# ---------------------------------------------------------------------------------------------------------------- modes
def against(run, args):
    out = {"info": run.info, "device": args.device, "sizes": {}}
    enc = image_encoder()
    ours = V.NC95VisionEncoder(args.device, precision="fp32", round_rows=False, threads=args.threads)
    for h, w in SIZES[: args.sizes]:
        im = preprocess(photo(h, w), enc)[1]
        out["sizes"][f"{h}x{w}"] = r = compare(ours.encode(None, im), run(im))
        print(h, w, json.dumps(r), flush=True)
    im = preprocess(photo(448, 672), enc)[1]
    tower = ours._tower

    def errors(want):
        r = {"none": compare(ours.encode(None, im), want)["rel_err"]}
        for name in PLANTED:
            with planted(name):
                r[name] = compare(ours.encode(None, im), want)["rel_err"]
        return r

    def eps(value):
        tower.cfg = dataclasses.replace(tower.cfg, projector_eps=value)

    out["planted, 30 layers"] = errors(run(im))
    # 30 layers of fp32 blow rounding up; with the first layer alone the parts around it are compared to a few 1e-7
    all_ours, all_theirs = tower.blocks, run.owner.layers
    tower.blocks, run.owner.layers = all_ours[:1], all_theirs[:1]
    out["planted, 1 layer"] = r = errors(run(im))
    # This checkpoint's text norm_eps (1e-5) is also the projector norm's default, so nothing can tell the two apart
    # here. That the eps is used in the same place shows with a value that matters, first in both and then in one.
    right = tower.cfg.projector_eps
    big = 1.0
    eps(big), run.set_eps(big)
    r[f"projector eps {big} in both (must agree)"] = compare(ours.encode(None, im), run(im))["rel_err"]
    eps(right)
    r[f"projector eps {big} in the other only"] = compare(ours.encode(None, im), run(im))["rel_err"]
    run.set_eps(right)
    tower.blocks, run.owner.layers = all_ours, all_theirs
    for k in ("planted, 30 layers", "planted, 1 layer"):
        print(k, json.dumps(out[k], indent=1), flush=True)
    return out


def kinds():
    """name: (pixels, device, precision). Pixels in bf16 is what vLLM hands to a model (its processor casts to the
    model's dtype), here and in the reference's server. "reference": its own classes."""
    b, f = torch.bfloat16, torch.float32
    return {
        "fp32 cuda": (f, "cuda", "fp32"),
        "fp32 cpu": (f, "cpu", "fp32"),
        "tf32": (f, "cuda", "tf32"),
        "tf32-fp16": (f, "cuda", "tf32-fp16"),
        "bf16 cuda": (f, "cuda", "bf16"),
        "bf16 cpu": (f, "cpu", "bf16"),
        "bf16 reference": (f, "reference", "bf16"),
        "bf16 pixels, fp32": (b, "cuda", "fp32"),
        "bf16 pixels, tf32-fp16": (b, "cuda", "tf32-fp16"),
        "bf16 pixels, bf16 cuda": (b, "cuda", "bf16"),
        "bf16 pixels, bf16 cpu": (b, "cpu", "bf16"),
        "bf16 pixels, bf16 reference": (b, "reference", "bf16"),
    }


def encode_kinds(ims, names, args):
    """{kind: {image: rows}}, not rounded; one encoder in memory at a time."""
    got = {}
    for (dev, prec), group in _by_encoder(names).items():
        if dev == "reference":
            torch.set_num_threads(args.threads)
            run = reference_model(args.ref, "cpu", torch.bfloat16)
        else:
            e = V.NC95VisionEncoder(dev, precision=prec, round_rows=False, threads=args.threads)
            run = lambda im: e.encode(None, im).float()  # noqa: E731, B023
        for name, px in group:
            got[name] = {k: run(im.to(px).float()) for k, im in ims.items()}
        run = e = None  # noqa: F841
        torch.cuda.empty_cache()
    return {n: got[n] for n in names}


def _by_encoder(names):
    out = {}
    for n in names:
        px, dev, prec = kinds()[n]
        out.setdefault((dev, prec), []).append((n, px))
    return out


def variants(args):
    """Every kind of rows against fp64 (up to 1024 x 1024: fp64 has no memory-saving attention) and against fp32."""
    from PIL import Image

    enc, out = image_encoder(), {"fp64": {}, "fp32": {}, "cuda against cpu": {}}
    ims = {f"{h}x{w}": preprocess(photo(h, w), enc)[1] for h, w in SIZES[: args.sizes]}
    for p in args.photos:
        im = preprocess(Image.open(p).convert("RGB"), enc)[1]
        ims[f"{os.path.basename(p)} {im.shape[1]}x{im.shape[2]}"] = im
    run = transformers_model("cuda", torch.float64)
    truth = {k: run(im.double()) for k, im in ims.items() if im.shape[1] * im.shape[2] <= 1036**2}
    del run
    torch.cuda.empty_cache()
    got = encode_kinds(ims, list(kinds()), args)
    base = got["fp32 cuda"]
    got["fp32, rows rounded"] = {k: x.to(torch.bfloat16).float() for k, x in base.items()}
    for name, rows in got.items():
        for k in ims:
            if k in truth:
                out["fp64"][f"{k} {name}"] = compare(rows[k], truth[k])
            if name != "fp32 cuda":
                out["fp32"][f"{k} {name}"] = compare(rows[k], base[k])
    for k in ims:
        out["cuda against cpu"][k + " bf16"] = compare(got["bf16 cuda"][k], got["bf16 cpu"][k])
        out["cuda against cpu"][k + " tf32-fp16 / fp32"] = compare(got["tf32-fp16"][k], got["fp32 cpu"][k])
    for against, rs in out.items():
        print("against", against)
        for k, r in rs.items():
            print(
                f"  {k:52s} rel {r['rel_err']:.5f} median {r['median_row_rel_err']:.5f} worst {r['worst_row_rel_err']:.3f} corr {r['corr']:.5f}",
                flush=True,
            )
    return out


def odd(args):
    """Is fp16 wide enough for the attention of tf32-fp16? The largest |q|, |k|, |v| and |score| (in fp32) on pictures
    nobody would send, and the rows against fp32."""
    import numpy as np
    from PIL import Image

    enc, out = image_encoder(), {}
    rng = np.random.default_rng(0)
    checker = lambda h, w, n=1: np.repeat(((np.indices((h, w)) // n).sum(0) % 2 * 255)[..., None], 3, 2)  # noqa: E731
    pics = {
        "black 1540x1540": np.zeros((1540, 1540, 3)),
        "white 1540x1540": np.full((1540, 1540, 3), 255),
        "noise 1540x1540": rng.integers(0, 256, (1540, 1540, 3)),
        "noise black/white 1540x1540": np.repeat(rng.integers(0, 2, (1540, 1540, 1)) * 255, 3, 2),
        "checkerboard, 1 pixel 1540x1540": checker(1540, 1540),
        "checkerboard, 14 pixels 1540x1540": checker(1540, 1540, 14),
        "red 448x448": np.full((448, 448, 3), (255, 0, 0)),
        "black 28x28": np.zeros((28, 28, 3)),
        "white 28x28": np.full((28, 28, 3), 255),
        "noise 28x28": rng.integers(0, 256, (28, 28, 3)),
        "noise 1540x28": rng.integers(0, 256, (1540, 28, 3)),
        "white 1540x28": np.full((1540, 28, 3), 255),
        "noise 28x1540": rng.integers(0, 256, (28, 1540, 3)),
    }
    ims = {k: preprocess(Image.fromarray(a.astype(np.uint8)), enc)[1] for k, a in pics.items()}
    ims["drawn 1540x1540"] = preprocess(photo(1540, 1540), enc)[1]
    ims["pixels 1000 times too large 448x448"] = preprocess(photo(448, 448), enc)[1] * 1000
    most, sdpa = {}, F.scaled_dot_product_attention

    def spy(q, k, v):
        for n, t in (("q", q), ("k", k), ("v", v)):
            most[n] = max(most.get(n, 0), float(t.abs().max()))
        for part in q.split(1024, 2):
            most["score"] = max(most.get("score", 0), float((part @ k.mT).abs().max()) / q.shape[-1] ** 0.5)
        return sdpa(q, k, v)

    fp32 = V.NC95VisionEncoder("cuda", precision="fp32", round_rows=False)
    want = {}
    for k, im in ims.items():
        most.clear()
        F.scaled_dot_product_attention = spy
        want[k] = fp32.encode(None, im)
        F.scaled_dot_product_attention = sdpa
        out[k] = dict(most)
    fast = V.NC95VisionEncoder("cuda", precision="tf32-fp16", round_rows=False)
    for k, im in ims.items():
        before = fast.stats()["repeated"]
        r = compare(fast.encode(None, im), want[k])
        out[k].update(
            rel_err=r["rel_err"], median_row=r["median_row_rel_err"], repeated=fast.stats()["repeated"] - before
        )
        print(f"{k:40s}", {n: round(x, 4) for n, x in out[k].items()}, flush=True)
    return out


def prep(args):
    enc, out = image_encoder(), {}
    grid = V.NC95VisionEncoder("off").grid
    sizes = [
        (448, 448),
        (1024, 1024),
        (1540, 1540),
        (1541, 1540),
        (4000, 3000),
        (600, 3000),
        (5000, 100),
        (1, 1),
        (29, 57),
        (20, 9000),
    ]
    for h, w in sizes:
        toks, im = preprocess(photo(h, w), enc)
        r, c = grid(im)
        want = ([10] * c + [12]) * r
        want[-1] = 13
        assert toks == want, (h, w)
        out[f"{h}x{w}"] = {"pixels": list(im.shape[1:]), "grid": [r, c], "img": toks.count(10), "tokens": len(toks)}
        print(h, w, out[f"{h}x{w}"], flush=True)
    return out


def timing(args):
    enc, out = image_encoder(), {"runs": []}
    ims = {f"{h}x{w}": preprocess(photo(h, w), enc)[1] for h, w in SIZES[: args.sizes]}
    plan = [("cuda", 24, p) for p in args.precisions]
    plan += [("cpu", t, p) for p in args.precisions if p in ("bf16", "fp32") for t in args.cpu_threads]
    for dev, threads, precision in plan:
        e = V.NC95VisionEncoder(dev, threads=threads, precision=precision)
        t0 = time.perf_counter()
        e.encode(None, ims["448x448"])
        first = time.perf_counter() - t0
        rec = {
            "device": dev,
            "precision": precision,
            "threads": threads,
            "load_s": e.stats()["load_seconds"],
            "first_s": first - e.stats()["load_seconds"],
            "sizes": {},
        }
        for k, im in ims.items():
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            ts = []
            load = os.getloadavg()[0]
            e.encode(None, im)  # the first call of a size apart
            slow = dev == "cpu" and precision == "fp32" and im.shape[1] * im.shape[2] > 2e6
            for _ in range(3 if slow else args.repeats):
                t0 = time.perf_counter()
                e.encode(None, im)
                ts.append(time.perf_counter() - t0)
            r = {
                "median_s": statistics.median(ts),
                "min_s": min(ts),
                "max_s": max(ts),
                "calls": len(ts),
                "load": [load, os.getloadavg()[0]],
            }
            if dev == "cuda":
                r["peak_mb"] = torch.cuda.max_memory_allocated() / 2**20
                r["held_mb"] = torch.cuda.memory_allocated() / 2**20
                r["reserved_mb"] = torch.cuda.memory_reserved() / 2**20
            rec["sizes"][k] = r
            print(dev, precision, threads, k, json.dumps(r), flush=True)
        out["runs"].append(rec)
        print({k: x for k, x in rec.items() if k != "sizes"}, flush=True)
        e = None
        torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["ref", "hf", "variants", "odd", "prep", "time"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--ref", default="/data/nemochonk-eval/ref")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--cpu-threads", type=int, nargs="*", default=[24, 12, 4], help="time")
    ap.add_argument("--precisions", nargs="*", default=list(V.PRECISIONS), help="time")
    ap.add_argument("--photos", nargs="*", default=[], help="variants: image files besides the drawn ones")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--sizes", type=int, default=len(SIZES))
    args = ap.parse_args()
    head = {"mode": args.mode, "load_start": os.getloadavg(), "torch": torch.__version__}
    if args.mode in ("ref", "hf"):
        run = (
            reference_model(args.ref, args.device, torch.float32)
            if args.mode == "ref"
            else transformers_model(args.device, torch.float32)
        )
        res = against(run, args)
    else:
        res = {"variants": variants, "odd": odd, "prep": prep, "time": timing}[args.mode](args)
    with open(args.out, "w") as f:
        json.dump({**head, "load_end": os.getloadavg(), "result": res}, f, indent=1)


if __name__ == "__main__":
    main()
