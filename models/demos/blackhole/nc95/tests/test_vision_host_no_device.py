# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""tools/nc95_vision_host.py on a tiny checkpoint with random weights: the math against a second version written patch by
patch from the reference's text, the planted errors that this comparison must notice, and the serving side (device
choice, lazy load, cache, threads, failures). The real weights and the reference's own classes: tools/vision_check.py.
"""

import json
import math

import pytest
import torch
from safetensors.torch import save_file

from models.demos.blackhole.nc95.tools import nc95_vision_host as V

PARAMS = {
    "dim": 40,
    "norm_eps": 3e-2,  # far from the blocks' 1e-5, so that a mix-up shows
    "vision_encoder": {
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 48, "patch_size": 14,
        "image_size": 140, "spatial_merge_size": 2, "rope_theta": 10000.0, "num_channels": 3,
        "mm_projector_id": "patch_merge", "add_pre_mm_projector_layer_norm": True, "adapter_bias": False,
        "projector_gelu_tanh_approximate": True,
    },
}  # fmt: skip


def weights():
    g = torch.Generator().manual_seed(5)
    out = {}
    for name, shape in V.VisionConfig.from_params(PARAMS).shapes().items():
        t = torch.randn(shape, generator=g)
        out[name] = (1 + 0.2 * t if len(shape) == 1 else t * 1.5 / math.sqrt(math.prod(shape[1:]))).to(torch.bfloat16)
    return out


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    d = tmp_path_factory.mktemp("nc95-vision")
    save_file(weights(), str(d / "consolidated-00001-of-00001.safetensors"))
    (d / "params.json").write_text(json.dumps(PARAMS))
    return str(d)


def picture(h, w, seed=0):
    return torch.randn(3, h, w, generator=torch.Generator().manual_seed(seed))


def slow(image):
    """The reference's text once more, in fp64, patch by patch and with explicit attention."""
    W = {k: v.double() for k, v in weights().items()}
    v = PARAMS["vision_encoder"]
    P, H = v["patch_size"], v["num_attention_heads"]
    hd = v["hidden_size"] // H
    R, C = image.shape[1] // P, image.shape[2] // P

    def norm(x, w, eps):
        return x / (x.pow(2).mean(-1, keepdim=True) + eps).sqrt() * w

    x = []
    for r in range(R):
        for c in range(C):
            patch = image[:, r * P : (r + 1) * P, c * P : (c + 1) * P].double()
            x.append((W["vision_encoder.patch_conv.weight"] * patch).sum((1, 2, 3)))
    x = norm(torch.stack(x), W["vision_encoder.ln_pre.weight"], 1e-5)
    turn = torch.zeros(R * C, hd // 2, dtype=torch.complex128)
    for n in range(R * C):
        for j in range(hd // 4):
            turn[n, j] = torch.polar(torch.ones(()).double(), torch.tensor(n // C / 1e4 ** (4 * j / hd)).double())
            turn[n, hd // 4 + j] = torch.polar(
                torch.ones(()).double(), torch.tensor(n % C / 1e4 ** ((4 * j + 2) / hd)).double()
            )
    for i in range(v["num_hidden_layers"]):
        p = f"vision_encoder.transformer.layers.{i}."
        h = norm(x, W[p + "attention_norm.weight"], 1e-5)
        q, k, val = ((h @ W[p + f"attention.w{n}.weight"].T).view(R * C, H, hd) for n in "qkv")
        q, k = (
            torch.view_as_real(torch.view_as_complex(t.reshape(R * C, H, -1, 2)) * turn[:, None]).flatten(2)
            for t in (q, k)
        )
        a = torch.stack([(q[:, j] @ k[:, j].T / math.sqrt(hd)).softmax(-1) @ val[:, j] for j in range(H)], 1)
        x = x + a.flatten(1) @ W[p + "attention.wo.weight"].T
        h = norm(x, W[p + "ffn_norm.weight"], 1e-5)
        f = [h @ W[p + f"feed_forward.w{n}.weight"].T for n in "13"]
        x = x + (f[0] * torch.sigmoid(f[0]) * f[1]) @ W[p + "feed_forward.w2.weight"].T
    x = norm(x, W["pre_mm_projector_norm.weight"], PARAMS["norm_eps"]).view(R, C, -1)
    out = []
    for r in range(0, R, 2):
        for c in range(0, C, 2):
            four = torch.stack([x[r, c], x[r, c + 1], x[r + 1, c], x[r + 1, c + 1]], -1)  # [D, 4]
            y = W["vision_language_adapter.w_in.weight"] @ (W["patch_merger.merging_layer.weight"] @ four.flatten())
            y = 0.5 * y * (1 + torch.tanh(math.sqrt(2 / math.pi) * (y + 0.044715 * y**3)))
            out.append(W["vision_language_adapter.w_out.weight"] @ y)
    return torch.stack(out)


def rel(a, b):
    return float((a.double() - b).norm() / b.norm())


SIZES = [(56, 56), (28, 140), (112, 56)]


@pytest.mark.parametrize("size", SIZES)
def test_math_equals_the_text(ckpt, size):
    im = picture(*size)
    e = V.NC95VisionEncoder("cpu", ckpt, threads=2, precision="fp32", round_rows=False)
    assert e.grid(im) == (size[0] // 28, size[1] // 28)
    assert rel(e.encode("a", im), slow(im)) < 2e-6
    b = V.NC95VisionEncoder("cpu", ckpt, threads=2, precision="fp32").encode("b", im)
    assert torch.equal(b, e.encode("a", im).to(torch.bfloat16))
    b = V.NC95VisionEncoder("cpu", ckpt, threads=2, precision="bf16").encode("a", im)
    assert b.dtype == torch.bfloat16 and b.device.type == "cpu"
    assert rel(b, slow(im)) < 2e-2


def swap_axes(cfg, rows, cols, device):
    cos, sin = V_ROPE(cfg, rows, cols, device)
    q = cos.shape[1] // 2
    return tuple(torch.cat([t[:, q:], t[:, :q]], 1) for t in (cos, sin))


def even_only(cfg, rows, cols, device):
    """Both axes with the even frequencies."""
    dim = cfg.hidden // cfg.heads
    f = 1.0 / (cfg.theta ** (torch.arange(0, dim, 2).float() / dim))[::2]
    a = torch.cat(
        [torch.outer(torch.arange(rows * cols) // cols, f), torch.outer(torch.arange(rows * cols) % cols, f)], 1
    )
    return a.cos(), a.sin()


def halves(x, cos, sin):
    """Pairs (i, i + half) instead of neighbours: Transformers' order without its permuted weights."""
    a, b = x.chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1)


def merge_patch_major(x, rows, cols, m):
    return x.view(rows // m, m, cols // m, m, -1).permute(0, 2, 1, 3, 4).flatten(0, 1).flatten(1)


def merge_transposed(x, rows, cols, m):
    return x.view(rows // m, m, cols // m, m, -1).permute(0, 2, 4, 3, 1).flatten(0, 1).flatten(1)


V_ROPE, V_NORM, V_GELU = V.rope_2d, V.rms_norm, torch.nn.functional.gelu
PLANTED = {
    "rope axes swapped": ("rope_2d", swap_axes),
    "rope frequencies": ("rope_2d", even_only),
    "rope pairs": ("rotate", halves),
    "merge patch by patch": ("merge_patches", merge_patch_major),
    "merge order of the four": ("merge_patches", merge_transposed),
    "projector eps": ("rms_norm", lambda x, w, eps: V_NORM(x, w, 1e-5)),
    "exact gelu": ("F.gelu", lambda x, approximate: V_GELU(x)),
}


@pytest.mark.parametrize("name", PLANTED)
def test_planted_errors_are_noticed(ckpt, monkeypatch, name):
    where, wrong = PLANTED[name]
    monkeypatch.setattr(V.F if where.startswith("F.") else V, where.removeprefix("F."), wrong)
    im = picture(56, 84)
    e = V.NC95VisionEncoder("cpu", ckpt, threads=2, precision="fp32", round_rows=False)
    assert rel(e.encode("a", im), slow(im)) > 1e-4  # right: below 2e-6


def test_rows_of_an_image_do_not_depend_on_others(ckpt):
    a, b = picture(56, 56, 1), picture(28, 84, 2)
    one, two = (V.NC95VisionEncoder("cpu", ckpt, threads=2) for _ in range(2))
    two.encode("b", b)
    assert torch.equal(one.encode("a", a), two.encode("a", a))


def test_device_choice(ckpt, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert V.NC95VisionEncoder("auto").device == "cpu" and V.NC95VisionEncoder("off").device == "off"
    with pytest.raises(V.NC95VisionError, match="no CUDA device"):
        V.NC95VisionEncoder("cuda").device
    with pytest.raises(V.NC95VisionError, match="is off"):
        V.NC95VisionEncoder("off", ckpt).encode("a", picture(28, 28))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert V.NC95VisionEncoder("auto").device == "cuda" and V.NC95VisionEncoder("cpu").device == "cpu"
    with pytest.raises(V.NC95VisionError, match="one of auto"):
        V.NC95VisionEncoder("gpu")


def test_nothing_is_touched_before_the_first_image(monkeypatch):
    def no(*a, **k):
        raise AssertionError("touched")

    monkeypatch.setattr(torch.cuda, "is_available", no)
    monkeypatch.setattr(V, "Checkpoint", no)
    e = V.NC95VisionEncoder("auto", "/nowhere")
    assert e.stats() == {
        "images": 0,
        "encoded": 0,
        "hits": 0,
        "repeated": 0,
        "seconds": 0.0,
        "load_seconds": 0.0,
        "bytes": 0,
        "kept": 0,
        "device": None,
    }


def test_cache_is_an_lru_in_bytes(ckpt):
    size = 4 * 40 * 2  # a 56 x 56 image: 4 rows of 40 bf16 values
    e = V.NC95VisionEncoder("cpu", ckpt, threads=1, cache_bytes=2 * size)
    ims = [picture(56, 56, s) for s in range(3)]
    first = e.encode("0", ims[0])
    e.encode("1", ims[1])
    assert e.encode("0", ims[0]) is first  # 0 is now younger than 1
    e.encode("2", ims[2])
    s = e.stats()
    assert (s["images"], s["encoded"], s["hits"], s["bytes"], s["kept"]) == (4, 3, 1, 2 * size, 2)
    assert e.encode("0", ims[0]) is first
    assert e.encode("1", ims[1]) is not None and e.stats()["encoded"] == 4  # 1 had gone
    e.encode("big", picture(140, 140))  # larger than the limit: not kept, and nothing else goes
    e.encode(None, ims[0])
    assert e.stats()["bytes"] == 2 * size
    with pytest.raises(V.NC95VisionError, match="another size"):
        e.encode("1", picture(28, 28))


@pytest.mark.parametrize("im", [torch.zeros(3, 30, 28), torch.zeros(3, 28, 168), torch.zeros(1, 28, 28), torch.zeros(3, 0, 28), torch.zeros(28, 28),
                                torch.zeros(3, 28, 28, dtype=torch.uint8)])  # fmt: skip
def test_bad_images_are_refused(ckpt, im):
    with pytest.raises(V.NC95VisionError):
        V.NC95VisionEncoder("cpu", ckpt).encode("a", im)


def test_values_that_are_not_finite_are_refused_and_not_kept(ckpt):
    im = picture(56, 56)
    im[0, 3, 3] = float("nan")
    e = V.NC95VisionEncoder("cpu", ckpt, threads=1)
    with pytest.raises(V.NC95VisionError, match="finite"):
        e.encode("a", im)
    assert e.stats()["kept"] == 0


def test_threads_are_raised_for_the_call_only(ckpt, monkeypatch):
    before = torch.get_num_threads()
    seen = []
    call = V.VisionTower.__call__

    def spy(self, image):
        seen.append(torch.get_num_threads())
        if len(seen) == 2:
            raise RuntimeError("CUDA out of memory. Tried to allocate 2 GiB\nmore")
        return call(self, image)

    monkeypatch.setattr(V.VisionTower, "__call__", spy)
    e = V.NC95VisionEncoder("cpu", ckpt, threads=before + 1)
    e.encode("a", picture(28, 28))
    with pytest.raises(
        V.NC95VisionDeviceError, match="failed on cpu .RuntimeError: CUDA out of memory. Tried to allocate 2 GiB.$"
    ):
        e.encode("b", picture(28, 28))
    assert torch.get_num_threads() == before
    assert e.encode("b", picture(28, 28)).shape == (1, 40)  # usable again
    assert seen == [before + 1] * 3


def test_a_failure_on_cuda_does_not_change_the_device(ckpt, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    asked = []

    def tower(checkpoint, device, precision):
        asked.append(device)
        raise torch.OutOfMemoryError("CUDA out of memory.")

    monkeypatch.setattr(V, "VisionTower", tower)
    e = V.NC95VisionEncoder("auto", ckpt)
    for _ in range(2):
        with pytest.raises(V.NC95VisionDeviceError, match="failed on cuda .OutOfMemoryError: CUDA out of memory"):
            e.encode("a", picture(28, 28))
    assert asked == ["cuda", "cuda"] and e.device == "cuda"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_cuda_equals_the_text(ckpt):
    im = picture(112, 56)
    e = V.NC95VisionEncoder("cuda", ckpt, precision="fp32", round_rows=False)
    x = e.encode("a", im)
    assert x.device.type == "cpu" and rel(x, slow(im)) < 2e-6
    for p in V.PRECISIONS:
        x = V.NC95VisionEncoder("auto", ckpt, precision=p).encode("a", im)
        assert x.dtype == torch.bfloat16 and rel(x, slow(im)) < 2e-2
    assert not torch.backends.cuda.matmul.allow_tf32  # for the call only


def test_attention_that_overflows_is_repeated_in_fp32(ckpt, monkeypatch):
    monkeypatch.setitem(V.PRECISIONS, "half", (torch.float32, torch.float16, False))  # tf32-fp16 without CUDA
    im, asked, sdpa = picture(56, 56), [], torch.nn.functional.scaled_dot_product_attention
    want = V.NC95VisionEncoder("cpu", ckpt, threads=1, precision="fp32").encode("a", im)
    e = V.NC95VisionEncoder("cpu", ckpt, threads=1, precision="half")
    assert rel(e.encode("a", im), want.double()) < 1e-2 and e.stats()["repeated"] == 0

    def large(q, k, v):
        asked.append(q.dtype)
        return sdpa(q * 1e6, k, v) if q.dtype == torch.float16 else sdpa(q, k, v)

    monkeypatch.setattr(V.F, "scaled_dot_product_attention", large)
    assert torch.equal(e.encode("b", im), want)
    assert asked == [torch.float16] * 2 + [torch.float32] * 2
    assert e.stats()["repeated"] == 1 and e.stats()["encoded"] == 2


def test_precisions(ckpt):
    with pytest.raises(V.NC95VisionError, match="fp64"):
        V.NC95VisionEncoder("cpu", ckpt, precision="fp64")
    with pytest.raises(V.NC95VisionError, match="CUDA only"):
        V.NC95VisionEncoder("cpu", ckpt, precision="tf32").encode("a", picture(28, 28))


def test_other_checkpoints_are_refused(ckpt):
    p = json.loads(json.dumps(PARAMS))
    p["vision_encoder"]["adapter_bias"] = True
    with pytest.raises(V.NC95VisionError, match="adapter_bias"):
        V.VisionConfig.from_params(p)
