# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Images under vLLM (note `2026-12-29 - nc95 images in the server`).

vLLM's Pixtral processor (in the API server) resizes an image, normalizes it and writes its places into the prompt: for
every row of the grid [IMG] x cols and [IMG_BREAK], the last break an [IMG_END]. The plugin hands prefill_forward the
pixels and where the places are. Here (VisionInputs, in the engine):

  - the pixels travel as int32 with fp32's bits: vLLM casts every floating tensor of a processor to the model's dtype
    (bf16), which costs more than the encoder's own rounding. pixels() turns them back, bit for bit, where they are read;
  - the places are checked against the image's size (check_places; the request guard runs the same check before, as a 400:
    a refusal in the engine stops the server for everybody);
  - every [IMG] place gets its image's own id (tt/image_ids). The identity is the digest of the pixels that came, not
    vLLM's identifier: a client can name an image itself ("uuid"), and two images can have one name;
  - the encoder (tools/nc95_vision_host, on the host) runs in the prefill, before the cards are touched, and only for
    images that the cached prefix doesn't cover.

NC95_VLLM_VISION_DEVICE: auto (the launcher's default: CUDA if there is one, else the CPU), cuda, cpu, off (text only; also
when nothing is set, without the launcher). An image that fails on CUDA is encoded on the CPU; after CUDA_FAILURES in a row the CPU keeps the job until
the server restarts. If the CPU fails too, the request can't be served, and the prefill raises.
"""

from __future__ import annotations

import logging
import os
import time
from functools import cached_property, partial
from typing import Any, Mapping, Sequence

import torch

from models.demos.blackhole.nc95.tools.nc95_vision_host import (
    SETTINGS,
    NC95VisionDeviceError,
    NC95VisionEncoder,
    NC95VisionError,
)
from models.demos.blackhole.nc95.tt.image_ids import ImageNumbers, PromptImage, PromptImages, image_digest, place_ids

logger = logging.getLogger("vllm.nc95")

DEVICE_ENV = "NC95_VLLM_VISION_DEVICE"
IMAGE_LIMIT = 32  # images per prompt (earlier turns included) unless --limit-mm-per-prompt says otherwise
IMG, IMG_BREAK, IMG_END = 10, 12, 13
CUDA_FAILURES = 3
NO_HOST = "none.invalid"  # the launcher's --allowed-media-domains: a name that can't exist (RFC 2606)
CONNECTOR = "nc95"  # VLLM_MEDIA_CONNECTOR, set by the launcher
FIELDS = ("images", "mm_placeholder_offsets", "mm_placeholder_lengths")  # what the plugin hands over per row


def vision_setting(environ: Mapping[str, str] | None = None) -> str:
    environ = os.environ if environ is None else environ
    v = (environ.get(DEVICE_ENV) or "off").strip().lower()
    if v not in SETTINGS:
        raise NC95VisionError(f"{DEVICE_ENV} must be one of {', '.join(SETTINGS)}, got {v!r}")
    return v


# ------------------------------------------------------------------------------------------------ an image's places
def expected_places(rows: int, cols: int) -> list[int]:
    out = ([IMG] * cols + [IMG_BREAK]) * rows
    out[-1] = IMG_END
    return out


def check_places(ids: Sequence[int], offsets: Sequence[int], lengths: Sequence[int],
                 grids: Sequence[tuple[int, int]]) -> None:
    """every image's range of the prompt holds exactly the places of its grid; the ranges are in order"""
    if not len(offsets) == len(lengths) == len(grids):
        raise NC95VisionError(f"{len(grids)} images, but {len(offsets)} offsets and {len(lengths)} lengths")
    end = 0
    for i, (o, n, (rows, cols)) in enumerate(zip(offsets, lengths, grids)):
        want = expected_places(rows, cols)
        if o is None or n != len(want) or o < end or list(ids[o : o + n]) != want:
            raise NC95VisionError(f"image {i}: its places in the prompt (from {o}, {n} tokens) aren't the {rows} x {cols} "
                                  "places of its size")
        end = o + n


_grids = None


def pixels(image: Any) -> torch.Tensor:
    """the fp32 pixels of a processed image (no copy); anything but the int32 of our processor is refused"""
    if not isinstance(image, torch.Tensor) or image.dtype != torch.int32:
        raise NC95VisionError(f"an image must be a tensor of int32 (fp32's bits), not {getattr(image, 'dtype', type(image))}")
    return image.view(torch.float32)


def image_grid(image: Any) -> tuple[int, int]:
    """(rows, cols) of a processed image; NC95VisionError for a wrong type, shape or size"""
    global _grids
    if _grids is None:
        _grids = NC95VisionEncoder("cpu")  # reads params.json only
    return _grids.grid(pixels(image))


def request_refusal(processed: Mapping[str, Any], limit: int | None = None) -> str | None:
    """The guard's check of a request with images (vLLM's processed input): None, or why it is a 400. An item without
    data is one that vLLM's processor cache keeps for the engine, if somebody turned it on (the launcher turns it off):
    its pixels were checked when it came first."""
    places = list((processed.get("mm_placeholders") or {}).get("image") or ())
    items = list((processed.get("mm_kwargs") or {}).get("image") or [None] * len(places))
    ids = processed.get("prompt_token_ids") or ()
    if len(items) != len(places):
        return f"{len(items)} images with {len(places)} places in the prompt"
    if limit is not None and len(places) > limit:
        return f"at most {limit} images per prompt, got {len(places)}"
    end = 0
    try:
        for i, (p, item) in enumerate(zip(places, items)):
            o, n = int(p.offset), int(p.length)
            run = list(ids[o : o + n])
            if o < end or n < 2 or len(run) != n or run[-1] != IMG_END:
                return f"image {i}: no image places at {o} of the prompt"
            cols = next((j for j, t in enumerate(run) if t != IMG), 0)
            if cols < 1 or n % (cols + 1) or run != expected_places(n // (cols + 1), cols):
                return f"image {i}: the places at {o} of the prompt aren't those of an image"
            end = o + n
            if item is None:
                continue
            x = item["images"].data if "images" in item else None
            if x is None:
                return f"image {i}: no pixels"
            if image_grid(x) != (n // (cols + 1), cols):
                return f"image {i}: {tuple(x.shape)} pixels don't fit its {n // (cols + 1)} x {cols} places"
            if not bool(torch.isfinite(pixels(x)).all()):
                return f"image {i}: pixels that aren't finite"
    except NC95VisionError as e:
        return str(e)
    named = {j for p in places for j in range(int(p.offset), int(p.offset) + int(p.length))}
    if any(int(t) in (IMG, IMG_BREAK, IMG_END) and j not in named for j, t in enumerate(ids)):
        return "the prompt has image tokens without an image"
    return None


# ------------------------------------------------------------------------------------------------ the encoder
class HostEncoder:
    """NC95VisionEncoder with the CPU behind CUDA. key: the image's digest. The two devices don't give the same bits for an
    image: after a change its rows can differ from the ones a cached prefix was made with, which stays valid."""

    def __init__(self, setting: str, make=NC95VisionEncoder):
        self.setting, self.make = setting, make
        self.main = make(setting)
        self.in_a_row, self.cpu_only = 0, False
        self.stats = {"cuda_failures": 0, "cpu_instead": 0}

    @property
    def device(self) -> str:
        return self.main.device

    @cached_property
    def cpu(self):
        return self.make("cpu")

    def encode(self, digest: bytes, image: torch.Tensor) -> torch.Tensor:
        key = digest.hex()
        if self.main.device != "cuda":
            return self.main.encode(key, image)
        if not self.cpu_only:
            try:
                x = self.main.encode(key, image)
                self.in_a_row = 0
                return x
            except NC95VisionDeviceError as e:
                self.in_a_row += 1
                self.stats["cuda_failures"] += 1
                logger.warning("nc95 images: %s; this image is encoded on the CPU", e)
                if self.in_a_row >= CUDA_FAILURES:
                    self.cpu_only = True
                    logger.error("nc95 images: CUDA failed %d times in a row: the CPU encodes every image until the server "
                                 "restarts", self.in_a_row)
        self.stats["cpu_instead"] += 1
        return self.cpu.encode(key, image)

    def counters(self) -> dict:
        out = {**self.main.stats(), **self.stats, "cpu_only": self.cpu_only}
        if "cpu" in self.__dict__:
            out["cpu"] = self.cpu.stats()
        return out


# ------------------------------------------------------------------------------------------------ in the engine
class VisionInputs:
    """prefill_forward's images -> token lists with image ids and their PromptImages"""

    def __init__(self, encoder: Any, numbers: ImageNumbers | None = None, grid=image_grid):
        self.encoder, self.grid = encoder, grid
        self.numbers = numbers or ImageNumbers()
        self.stats = {"prompts": 0, "images": 0, "encoded": 0, "encode_s": 0.0, "digest_s": 0.0}

    def _encode(self, digest: bytes, image: torch.Tensor) -> torch.Tensor:
        t = time.perf_counter()
        x = self.encoder.encode(digest, pixels(image))
        s = time.perf_counter() - t
        self.stats["encoded"] += 1
        self.stats["encode_s"] += s
        logger.info("nc95 images: %d rows from the encoder in %.1f ms", x.shape[0], s * 1e3)
        return x

    def prompt(self, ids: list[int], kwargs: Mapping[str, Any], row: int, rows: int,
               before: PromptImages | None = None) -> tuple[list[int], PromptImages | None]:
        """Row `row`'s prompt. before: the images of the same prompt's last chunk; the same tensors keep their digests and
        the rows made so far. A place outside vLLM's ranges stays text, as without images (the model itself can have
        written the token, and a preempted reply comes back as a prompt)."""
        field = {}
        for key in FIELDS:
            v = kwargs.get(key)
            if v is not None and len(v) != rows:
                raise NC95VisionError(f"{key} has {len(v)} rows for a prefill of {rows}")
            field[key] = list((v[row] if v is not None else None) or ())
        images = field["images"]
        if not images:
            if field["mm_placeholder_offsets"]:
                raise NC95VisionError("places of images without their pixels")
            return ids, None
        if any(x is None for x in images):
            raise NC95VisionError("an image without its pixels")
        grids = [self.grid(x) for x in images]
        check_places(ids, field["mm_placeholder_offsets"], field["mm_placeholder_lengths"], grids)
        old = before.images if before is not None and len(before.images) == len(images) else [None] * len(images)
        out, made = list(ids), []
        for x, o, (r, c), was in zip(images, field["mm_placeholder_offsets"], grids, old):
            at = [o + i * (c + 1) + j for i in range(r) for j in range(c)]
            if was is not None and was.encode.args[1] is x and was.positions == at:
                im = was
            else:
                t = time.perf_counter()
                digest = image_digest(x)
                self.stats["digest_s"] += time.perf_counter() - t
                im = PromptImage(self.numbers.number(digest), digest, at, partial(self._encode, digest, x))
            for i, t in zip(at, place_ids(im.number, len(at))):
                out[i] = t
            made.append(im)
        if before is None:
            self.stats["prompts"] += 1
            self.stats["images"] += len(made)
        return out, PromptImages(made)

    def counters(self) -> dict:
        s = {k: round(v, 4) if isinstance(v, float) else v for k, v in self.stats.items()}
        c = getattr(self.encoder, "counters", None)
        return {**s, "encoder": c() if c is not None else None}


# ------------------------------------------------------------------------------------------------ vLLM
def register_multimodal(cls: type) -> type:
    """Declare `cls` multimodal with vLLM's Pixtral processor on the served tokenizer: images only, IMAGE_LIMIT by
    default. Nothing without vLLM."""
    try:
        from vllm.model_executor.models.pixtral import (
            PixtralDummyInputsBuilder,
            PixtralMultiModalProcessor,
            PixtralProcessingInfo,
        )
        from vllm.transformers_utils.processors.pixtral import MistralCommonImageProcessor
        from vllm.multimodal import MULTIMODAL_REGISTRY
    except ImportError:
        return cls

    class NC95ImageProcessor(MistralCommonImageProcessor):
        def __call__(self, images, return_tensors=None, **kwargs):
            out = super().__call__(images, return_tensors, **kwargs)
            if any(x.dtype != torch.float32 for x in out["images"]):
                raise NC95VisionError("mistral_common's pixels aren't fp32")
            out["images"] = [x.view(torch.int32) for x in out["images"]]  # see the module's text
            return out

    class NC95ProcessingInfo(PixtralProcessingInfo):
        def get_image_processor(self) -> NC95ImageProcessor:
            return NC95ImageProcessor(self.get_tokenizer().instruct.mm_encoder)

        @cached_property
        def allowed_mm_limits(self) -> Mapping[str, int]:
            mm = self.ctx.get_mm_config()
            explicit = mm.language_model_only or mm.limit_per_prompt.get("image") is not None
            return {"image": mm.get_limit_per_prompt("image") if explicit else IMAGE_LIMIT}

    def get_placeholder_str(_cls, modality: str, i: int) -> str | None:
        if modality.startswith("image"):
            return None  # the mistral tokenizer places the image itself
        raise ValueError(f"only images are served, not {modality}")

    cls.supports_multimodal = True
    cls.get_placeholder_str = classmethod(get_placeholder_str)
    return MULTIMODAL_REGISTRY.register_processor(
        PixtralMultiModalProcessor, info=NC95ProcessingInfo, dummy_inputs=PixtralDummyInputsBuilder)(cls)


def url_refusal(url: str, hosts: Sequence[str] | None, local_path: Any) -> str | None:
    """Why a picture's address isn't followed: a 400 with the way out, before anything is fetched. Only the text is ours:
    what this lets through still meets vLLM's own checks (the hosts of --allowed-media-domains, the local path)."""
    scheme = url.strip()[:5].lower()
    if scheme.startswith("http") and list(hosts or ()) == [NO_HOST]:
        return ("this server doesn't fetch pictures from the web: send the picture inside the request as a data: URL "
                "(data:image/png;base64,...), or start the server with --allowed-media-domains HOST")
    if scheme == "file:" and local_path is None:
        return "this server doesn't read files by their address: send the picture inside the request as a data: URL"
    return None


def register_media_connector() -> bool:
    """vLLM's connector (the way it offers: VLLM_MEDIA_CONNECTOR names a registered class) with url_refusal in front"""
    try:
        from vllm.exceptions import VLLMValidationError
        from vllm.multimodal.media import MEDIA_CONNECTOR_REGISTRY, MediaConnector
    except ImportError:
        return False

    @MEDIA_CONNECTOR_REGISTRY.register(CONNECTOR)
    class NC95MediaConnector(MediaConnector):
        def _refuse(self, url: str) -> None:
            why = url_refusal(url, self.allowed_media_domains, self.allowed_local_media_path)
            if why is not None:
                raise VLLMValidationError(why)

        def load_from_url(self, url, *args, **kwargs):
            self._refuse(url)
            return super().load_from_url(url, *args, **kwargs)

        async def load_from_url_async(self, url, *args, **kwargs):
            self._refuse(url)
            return await super().load_from_url_async(url, *args, **kwargs)

    return True


def host_top_k_top_p_without_triton() -> bool:
    """q38fn's switch (qwen38_vllm.host_top_k_top_p_without_triton): the CUDA environment has Triton, and vLLM's Triton
    kernel fails on host logits and takes the engine down at the first top-k / top-p request. True if it was switched."""
    try:
        from vllm.v1.sample.ops import topk_topp_sampler
    except ImportError:
        return False
    if not getattr(topk_topp_sampler, "HAS_TRITON", False):
        return False
    topk_topp_sampler.HAS_TRITON = False
    logger.info("nc95: vLLM's top-k / top-p stay on PyTorch for the host sampler (this environment has Triton)")
    return True
