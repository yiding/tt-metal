# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95's image encoder on the host (CUDA, or the CPU as fallback): one preprocessed image in, one row of 3072 values
per [IMG] place out. The cards only ever see these rows. Needs torch and numpy only (no vLLM, no ttnn).

The math is ported from the reference (/data/nemochonk-eval/ref, vllm/model_executor/models/pixtral.py, and the wrapper
in vllm/models/mistral/mistral_large5/nvidia/model.py:1217, which sets the tanh GELU and the projector norm's eps):

    patches 14 x 14, row by row -> linear -> RMSNorm (ln_pre)
    30 blocks: x += wo(attention(RMSNorm(x)));  x += w2(silu(w1 h) * (w3 h)), h = RMSNorm(x);  no bias anywhere
        attention over the whole image, 2-D rope: the first half of a head's pairs turns with the patch's ROW and takes
        the even frequencies, the second half with its COLUMN and takes the odd ones
    RMSNorm (pre_mm_projector_norm, eps = the TEXT model's norm_eps)
    2 x 2 patches -> one row of 4 * 2048, channel by channel (c0 of the four patches, c1 of the four, ...) -> 2048
    adapter: w_out(gelu_tanh(w_in x)) -> 3072

Use (the vLLM adapter):

    enc = NC95VisionEncoder("auto")          # touches neither CUDA nor the checkpoint
    rows, cols = enc.grid(image)             # image: [3, H, W] float, as mistral_common's ImageEncoder gives it
    x = enc.encode(identifier, image)        # [rows * cols, 3072] bf16 on the CPU; shared with the cache: don't write

Every refusal is an NC95VisionError. A failure on CUDA (out of memory, a device error) is an NC95VisionDeviceError that
names the cause: the call is NOT repeated on the CPU, and the encoder stays usable for the next image.
"""

from __future__ import annotations

import os
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from models.demos.blackhole.nc95.reference.checkpoint import DEFAULT_DIR, Checkpoint

SETTINGS = ("auto", "cuda", "cpu", "off")
# name: (weights and stream, attention, CUDA's TF32 products). The stream reaches 500,000 in the last blocks, so it can't
# be fp16, and bf16's 7 bits of mantissa move the rows by 10-36 %. TF32 takes 10 bits into a product and keeps fp32's
# range; attention in fp16 has the same 10 bits and flash attention's fast kernel. Its q, k, v come from normed values
# (below 100 on every picture tried); an image that gives anything not finite is repeated with fp32 attention.
PRECISIONS = {
    "bf16": (torch.bfloat16, torch.bfloat16, False),
    "fp32": (torch.float32, torch.float32, False),
    "tf32": (torch.float32, torch.float32, True),
    "tf32-fp16": (torch.float32, torch.float16, True),
}
DEFAULT_CACHE_BYTES = 1 << 30  # 57 images of 1540 x 1540 (18.6 MB each); a prompt may have 32
BLOCK_EPS = 1e-5  # pixtral.py: ln_pre and both norms of a block
PREFIXES = ("vision_encoder.", "pre_mm_projector_norm.", "patch_merger.", "vision_language_adapter.")


AUTO = {"cuda": "tf32-fp16", "cpu": "bf16"}  # fp32 on the CPU costs much more than on CUDA


class NC95VisionError(ValueError):
    """An image, a setting or a checkpoint that the encoder refuses."""


class NC95VisionDeviceError(NC95VisionError):
    """The device failed while loading or encoding (for example CUDA out of memory). Only this image is lost."""


@dataclass(frozen=True)
class VisionConfig:
    hidden: int
    layers: int
    heads: int
    ffn: int
    patch: int
    image_size: int
    merge: int
    theta: float
    channels: int
    out: int  # the text model's width
    projector_eps: float  # the text model's norm_eps

    @classmethod
    def from_params(cls, params: dict) -> "VisionConfig":
        v = params["vision_encoder"]
        want = {"mm_projector_id": "patch_merge", "add_pre_mm_projector_layer_norm": True, "adapter_bias": False,
                "projector_gelu_tanh_approximate": True}  # fmt: skip
        for key, value in want.items():
            if v.get(key) != value:
                raise NC95VisionError(f"vision_encoder.{key} is {v.get(key)!r}; this encoder is written for {value!r}")
        return cls(hidden=v["hidden_size"], layers=v["num_hidden_layers"], heads=v["num_attention_heads"],
                   ffn=v["intermediate_size"], patch=v["patch_size"], image_size=v["image_size"],
                   merge=v["spatial_merge_size"], theta=v["rope_theta"], channels=v["num_channels"],
                   out=params["dim"], projector_eps=params["norm_eps"])  # fmt: skip

    @property
    def cell(self) -> int:
        """Pixels per side of one output row's square."""
        return self.patch * self.merge

    def shapes(self) -> dict[str, tuple[int, ...]]:
        d, f = self.hidden, self.ffn
        out = {
            "vision_encoder.patch_conv.weight": (d, self.channels, self.patch, self.patch),
            "vision_encoder.ln_pre.weight": (d,),
            "pre_mm_projector_norm.weight": (d,),
            "patch_merger.merging_layer.weight": (d, d * self.merge**2),
            "vision_language_adapter.w_in.weight": (self.out, d),
            "vision_language_adapter.w_out.weight": (self.out, self.out),
        }
        for i in range(self.layers):
            p = f"vision_encoder.transformer.layers.{i}."
            out.update({p + f"attention.w{n}.weight": (d, d) for n in "qkvo"})
            out.update({p + "attention_norm.weight": (d,), p + "ffn_norm.weight": (d,)})
            out.update({p + "feed_forward.w1.weight": (f, d), p + "feed_forward.w3.weight": (f, d)})
            out[p + "feed_forward.w2.weight"] = (d, f)
        return out


def rms_norm(x, w, eps):
    """In fp32, back in x's dtype."""
    y = x.float()
    return (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + eps) * w).to(x.dtype)


def rope_2d(cfg: VisionConfig, rows: int, cols: int, device) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin [rows * cols, head_dim / 2] of every patch, row by row (pixtral.py precompute_freqs_cis_2d)."""
    dim = cfg.hidden // cfg.heads
    freqs = 1.0 / (cfg.theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    by_row = torch.outer(torch.arange(rows, device=device).float(), freqs[::2])
    by_col = torch.outer(torch.arange(cols, device=device).float(), freqs[1::2])
    angle = torch.cat([by_row[:, None].expand(-1, cols, -1), by_col[None].expand(rows, -1, -1)], -1).flatten(0, 1)
    return angle.cos(), angle.sin()


def rotate(x, cos, sin):
    """x [1, heads, N, head_dim]: neighbouring values are a pair (real, imaginary)."""
    y = x.float().unflatten(-1, (-1, 2))
    re, im = y[..., 0], y[..., 1]
    return torch.stack((re * cos - im * sin, re * sin + im * cos), -1).flatten(-2).to(x.dtype)


def merge_patches(x, rows: int, cols: int, m: int):
    """[rows * cols, D] -> [rows / m * cols / m, D * m * m], channel by channel (pixtral.py PatchMerger.permute)."""
    x = x.view(rows // m, m, cols // m, m, -1).permute(0, 2, 4, 1, 3)
    return x.flatten(0, 1).flatten(1)


class VisionTower:
    """The weights on one device in one dtype, and the forward pass of one image."""

    def __init__(self, checkpoint: str, device: str, precision: str):
        ck = Checkpoint(checkpoint)
        self.cfg = cfg = VisionConfig.from_params(ck.params)
        dtype, self.attention, self.tf32 = PRECISIONS[precision]
        self.device, self.dtype = torch.device(device), dtype
        shapes = cfg.shapes()
        have = {n for n in ck.names() if n.startswith(PREFIXES)}
        if have != set(shapes):
            raise NC95VisionError(
                f"image tensors: missing {sorted(set(shapes) - have)[:4]}, unknown {sorted(have - set(shapes))[:4]}"
            )

        def get(name, dt=dtype):
            t = ck.get(name)
            if tuple(t.shape) != shapes[name]:
                raise NC95VisionError(f"{name}: shape {tuple(t.shape)}, expected {shapes[name]}")
            return t.to(device=self.device, dtype=dt, copy=True)  # never a view of the checkpoint's pages

        def vec(name):  # norm weights: used in fp32
            return get(name, torch.float32)

        self.patch = get("vision_encoder.patch_conv.weight").flatten(1)
        self.ln_pre = vec("vision_encoder.ln_pre.weight")
        self.blocks = []
        for i in range(cfg.layers):
            p = f"vision_encoder.transformer.layers.{i}."
            self.blocks.append(
                {
                    "norm_a": vec(p + "attention_norm.weight"),
                    "qkv": torch.cat([get(p + f"attention.w{n}.weight") for n in "qkv"]),
                    "wo": get(p + "attention.wo.weight"),
                    "norm_f": vec(p + "ffn_norm.weight"),
                    "w13": torch.cat([get(p + f"feed_forward.w{n}.weight") for n in "13"]),
                    "w2": get(p + "feed_forward.w2.weight"),
                }
            )
        self.norm = vec("pre_mm_projector_norm.weight")
        self.merging = get("patch_merger.merging_layer.weight")
        self.w_in = get("vision_language_adapter.w_in.weight")
        self.w_out = get("vision_language_adapter.w_out.weight")

    def __call__(self, image: torch.Tensor, attention: torch.dtype | None = None) -> torch.Tensor:
        """[3, H, W] fp32 -> [rows * cols, out] in the tower's dtype, on its device. attention: another type for it."""
        before = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = self.tf32
        try:
            with torch.no_grad():
                return self.forward(image, attention or self.attention)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = before

    def forward(self, image, attention):
        c = self.cfg
        rows, cols = image.shape[1] // c.patch, image.shape[2] // c.patch
        x = image.to(self.device, self.dtype).view(c.channels, rows, c.patch, cols, c.patch)
        x = F.linear(x.permute(1, 3, 0, 2, 4).reshape(rows * cols, -1), self.patch)
        x = rms_norm(x, self.ln_pre, BLOCK_EPS)
        cos, sin = rope_2d(c, rows, cols, self.device)
        for b in self.blocks:
            qkv = F.linear(rms_norm(x, b["norm_a"], BLOCK_EPS), b["qkv"])
            q, k, v = qkv.view(-1, 3, c.heads, c.hidden // c.heads).permute(1, 2, 0, 3).unsqueeze(1).unbind(0)
            q, k, v = (t.to(attention) for t in (rotate(q, cos, sin), rotate(k, cos, sin), v))
            a = F.scaled_dot_product_attention(q, k, v).to(self.dtype)
            x = x + F.linear(a[0].transpose(0, 1).flatten(1), b["wo"])
            gate, up = F.linear(rms_norm(x, b["norm_f"], BLOCK_EPS), b["w13"]).chunk(2, -1)
            x = x + F.linear(F.silu(gate) * up, b["w2"])
        x = rms_norm(x, self.norm, c.projector_eps)
        x = F.linear(merge_patches(x, rows, cols, c.merge), self.merging)
        return F.linear(F.gelu(F.linear(x, self.w_in), approximate="tanh"), self.w_out)


class NC95VisionEncoder:
    """See the module's text. precision: a name of PRECISIONS, or "auto": AUTO's choice for the device. round_rows: rows
    in bf16, the type the reference's text model takes them in; False (checks): as the encoder's last product gives them.
    """

    def __init__(
        self,
        setting: str = "auto",
        checkpoint: str | None = None,
        threads: int = 24,
        cache_bytes: int = DEFAULT_CACHE_BYTES,
        *,
        precision: str = "auto",
        round_rows: bool = True,
    ):
        setting = (setting or "auto").strip().lower()
        if setting not in SETTINGS:
            raise NC95VisionError(f"the image encoder's device must be one of {', '.join(SETTINGS)}, not {setting!r}")
        if threads < 1 or cache_bytes < 0:
            raise NC95VisionError(f"threads {threads} must be 1 or more and cache_bytes {cache_bytes} 0 or more")
        if precision not in ("auto", *PRECISIONS):
            raise NC95VisionError(f"precision must be auto, {', '.join(PRECISIONS)}, not {precision!r}")
        self.setting, self.threads, self.cache_bytes = setting, threads, cache_bytes
        self._precision, self.round_rows = precision, round_rows
        self.checkpoint = checkpoint or os.environ.get("NC95_CHECKPOINT") or DEFAULT_DIR
        self._device: str | None = None
        self._cfg: VisionConfig | None = None
        self._tower: VisionTower | None = None
        self._cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._bytes = 0
        self._lock = threading.RLock()
        self._stats = {"images": 0, "encoded": 0, "hits": 0, "repeated": 0, "seconds": 0.0, "load_seconds": 0.0}

    @property
    def device(self) -> str:
        """ "cuda" | "cpu" | "off", decided at the first use."""
        if self._device is None:
            if self.setting in ("off", "cpu"):
                self._device = self.setting
            elif torch.cuda.is_available():
                self._device = "cuda"
            elif self.setting == "cuda":
                raise NC95VisionError(
                    f"the image encoder is set to cuda, but torch {torch.__version__} sees no CUDA device"
                )
            else:
                self._device = "cpu"
        return self._device

    @property
    def precision(self) -> str:
        p = AUTO.get(self.device, "bf16") if self._precision == "auto" else self._precision
        if self.device == "cpu" and PRECISIONS[p][2]:
            raise NC95VisionError(f"precision {p} exists on CUDA only")
        return p

    @property
    def config(self) -> VisionConfig:
        if self._cfg is None:
            self._cfg = VisionConfig.from_params(Checkpoint(self.checkpoint).params)
        return self._cfg

    def grid(self, image: torch.Tensor) -> tuple[int, int]:
        """(rows, cols) of output rows: rows * cols [IMG] places, cols of them before each [IMG_BREAK] / [IMG_END]."""
        c = self.config
        if image.ndim != 3 or image.shape[0] != c.channels or not image.is_floating_point():
            raise NC95VisionError(
                f"image must be a float tensor [{c.channels}, H, W], not {image.dtype} {tuple(image.shape)}"
            )
        h, w = image.shape[1:]
        if h % c.cell or w % c.cell or not (0 < h <= c.image_size and 0 < w <= c.image_size):
            raise NC95VisionError(
                f"image of {h} x {w} pixels: each side must be a multiple of {c.cell} up to {c.image_size}"
            )
        return h // c.cell, w // c.cell

    def encode(self, key: str | None, image: torch.Tensor) -> torch.Tensor:
        """The image's rows, from the cache if `key` (its identifier; None: not kept) was encoded before."""
        rows, cols = self.grid(image)
        with self._lock:
            if self.device == "off":
                raise NC95VisionError("image input is off")
            self._stats["images"] += 1
            hit = self._cache.get(key) if key is not None else None
            if hit is not None:
                if hit.shape[0] != rows * cols:
                    raise NC95VisionError(f"identifier {key!r} was used for an image of another size")
                self._cache.move_to_end(key)
                self._stats["hits"] += 1
                return hit
            out = self._run(image)
            if out.shape != (rows * cols, self.config.out):
                raise NC95VisionError(f"encoder gave {tuple(out.shape)} for a grid of {rows} x {cols}")
            if not torch.isfinite(out).all():
                raise NC95VisionError("the image gives values that aren't finite")
            self._keep(key, out)
            return out

    def stats(self) -> dict:
        """images asked for, encoded, hits, repeated (with fp32 attention), seconds (encoding, without loading), load_seconds, bytes kept, device."""
        with self._lock:
            return {**self._stats, "bytes": self._bytes, "kept": len(self._cache), "device": self._device}

    # ------------------------------------------------------------------------------------------------------------
    def _run(self, image):
        before, cause = torch.get_num_threads(), None
        try:
            if self.device == "cpu" and before != self.threads:
                torch.set_num_threads(self.threads)
            if self._tower is None:
                t0 = time.perf_counter()
                self._tower = VisionTower(self.checkpoint, self.device, self.precision)
                self._stats["load_seconds"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            out = self._tower(image)
            if self._tower.attention == torch.float16 and not torch.isfinite(out).all():
                self._stats["repeated"] += 1
                out = self._tower(image, torch.float32)
            if self.round_rows:
                out = out.to(torch.bfloat16)
            out = out.cpu()  # waits for the device
            self._stats["seconds"] += time.perf_counter() - t0
            self._stats["encoded"] += 1
            return out
        except NC95VisionError:
            raise
        except (RuntimeError, MemoryError) as e:  # torch.OutOfMemoryError and CUDA errors are RuntimeErrors
            first = (str(e).strip().splitlines() or [""])[0]
            cause = f"{type(e).__name__}: {first}"
        finally:
            if torch.get_num_threads() != before:
                torch.set_num_threads(before)
        # outside the except block, so that the failed call's tensors are gone and their memory can be given back
        if self.device == "cuda":
            try:
                torch.cuda.empty_cache()
            except RuntimeError:
                pass  # the device itself is broken; the cause below says so
        raise NC95VisionDeviceError(f"the image encoder failed on {self.device} ({cause})")

    def _keep(self, key, rows):
        size = rows.numel() * rows.element_size()
        if key is None or size > self.cache_bytes:
            return
        self._cache[key] = rows
        self._bytes += size
        while self._bytes > self.cache_bytes:
            _, old = self._cache.popitem(last=False)
            self._bytes -= old.numel() * old.element_size()
