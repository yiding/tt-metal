# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Image input for the vLLM adapter (VS5): the processor registration, the request's image inputs, the host tower.

The vision tower runs on the host, inside the EngineCore's ``prefill_forward`` (VS1: [[2026-11-22 - q38fn vision
tower]]): ``tools/qwen38_vision_host.Qwen38VisionEncoder`` on ``QWEN38_VLLM_VISION_DEVICE`` (``auto``: CUDA when torch
sees one, else the CPU; ``cuda``, ``cpu`` or ``off``), BF16, loaded on the first image, 24 CPU threads during a CPU
call (``QWEN38_VLLM_VISION_THREADS``), an LRU of features by vLLM's ``mm_identifier``
(``QWEN38_VLLM_VISION_CACHE_MB``, 256). The chain takes the features through its chunk prefill's feature-row splice
with the prompt's MRoPE positions (``vision_splice.Qwen38VisionPrompt``), as the chat server does at TP4.

* Registration (:func:`register_multimodal`): vLLM's Qwen3-VL processor (the checkpoint's own processor, run in the API
  server; for a checkpoint whose processor config names its own code, :func:`stock_hf_processor`) with :class:`Qwen38ProcessingInfo` (the ``Qwen4ExpConfig``; images only; the default caps below) and vLLM's
  Qwen3-VL dummy inputs; ``get_placeholder_str`` is the chat template's image marker. Without vLLM (the no-device
  suites in python_env) nothing is registered.
* Caps (user decision 2026-11-22): at most ``DEFAULT_MAX_PIXELS`` = 1792² pixels per image (larger images are resized
  by the processor's ``smart_resize`` to fit) and ``DEFAULT_IMAGE_LIMIT`` = 4 images per prompt (more are refused with
  vLLM's own error). Both are defaults: ``--mm-processor-kwargs '{"max_pixels": N}'`` (or ``size``) and
  ``--limit-mm-per-prompt '{"image": N}'`` override them. ``QWEN38_VLLM_VISION_DEVICE=off`` allows no image.
* Request inputs (:func:`vision_inputs`): the plugin's per-request lists of ``pixel_values`` (the processor's FP32
  ``[patches, 1536]``), ``image_grid_thw``, ``mm_placeholder_offsets`` / ``_lengths`` and ``mm_identifiers``. Every
  image's placeholder range must be exactly one run of ``<|image_pad|>`` in the prompt, its length the grid's merged
  tokens; the prompt must end with text after its last image (the chat template's assistant header does).
* Prefix reuse: the image spans with their identifiers are the reuse key beside the ids (the chat session's
  ``reusable_prefix``); a continuation whose images all lie in the reused prefix runs no tower. Features are computed
  only for the images the prefill writes (:meth:`Qwen38VLLMVisionInputs.prompt`).
* Rope deltas: ``prefill_forward`` returns the prompt's MRoPE delta (``positions.delta``, <= 0; 0 for text); the
  device position already carries the shift ``S = -delta`` (the chunk prefill's hand-off writes it), so a decode accepts
  ``rope_deltas_all_users`` equal to the request's delta (:func:`check_rope_deltas`) and needs nothing else.

Debug: ``QWEN38_VLLM_VISION_DUMP=<dir>`` saves each image prefill's ids, grids, identifiers and features
(``torch.save``) for the VS6 token comparison against the chat session.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch

from models.demos.blackhole.qwen38_flash_next import mrope, vision_splice
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vision_host as vision_host

logger = logging.getLogger("vllm.qwen38_flash_next")

VISION_DEVICE_VARIABLE = "QWEN38_VLLM_VISION_DEVICE"  # auto (default) | cuda | cpu | off
VISION_THREADS_VARIABLE = "QWEN38_VLLM_VISION_THREADS"  # CPU tower threads during a call (default 24)
VISION_CACHE_VARIABLE = "QWEN38_VLLM_VISION_CACHE_MB"  # the feature LRU's bound (default 256 MB)
VISION_DUMP_VARIABLE = "QWEN38_VLLM_VISION_DUMP"  # a directory: save each image prefill's inputs and features

DEFAULT_MAX_PIXELS = 1792 * 1792  # per image (3136 merged tokens); --mm-processor-kwargs max_pixels / size override
DEFAULT_IMAGE_LIMIT = 4  # per prompt; --limit-mm-per-prompt overrides
IMAGE_PLACEHOLDER = "<|vision_start|><|image_pad|><|vision_end|>"
PATCH_DIM = 1536  # 3 channels x 2 frames x 16 x 16
FEATURE_DIM = vision_splice.HIDDEN_SIZE
MM_FIELDS = ("pixel_values", "image_grid_thw", "mm_placeholder_offsets", "mm_placeholder_lengths", "mm_identifiers")


class Qwen38VLLMVisionError(ValueError):
    """An image request this adapter does not serve (refused before the device is touched)."""


# -- settings and the encoder ----------------------------------------------------------------------------------------


def _positive_int(environ: Mapping[str, str], name: str, default: int, *, allow_zero: bool = False) -> int:
    raw = environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if value < 0 or (value == 0 and not allow_zero):
        raise Qwen38VLLMVisionError(f"{name} must be a {'non-negative' if allow_zero else 'positive'} int, got {raw!r}")
    return value


@dataclass(frozen=True)
class Qwen38VLLMVisionSettings:
    """The host tower's launch configuration (environment)."""

    device: str = "auto"
    threads: int = vision_host.DEFAULT_CPU_THREADS
    cache_bytes: int = vision_host.DEFAULT_CACHE_BYTES
    dump_dir: Path | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "Qwen38VLLMVisionSettings":
        environ = os.environ if environ is None else environ
        try:
            device = vision_host.parse_vision_device(environ.get(VISION_DEVICE_VARIABLE), name=VISION_DEVICE_VARIABLE)
        except vision_host.Qwen38VisionEncoderError as error:
            raise Qwen38VLLMVisionError(str(error)) from error
        dump = environ.get(VISION_DUMP_VARIABLE, "").strip()
        return cls(
            device=device,
            threads=_positive_int(environ, VISION_THREADS_VARIABLE, vision_host.DEFAULT_CPU_THREADS),
            cache_bytes=_positive_int(
                environ, VISION_CACHE_VARIABLE, vision_host.DEFAULT_CACHE_BYTES >> 20, allow_zero=True
            )
            << 20,
            dump_dir=Path(dump) if dump else None,
        )

    @property
    def enabled(self) -> bool:
        return self.device != "off"

    def encoder(self, checkpoint: str | Path, **kwargs: Any) -> vision_host.Qwen38VisionEncoder:
        """The serving encoder (nothing loads until the first image)."""

        return vision_host.Qwen38VisionEncoder(
            self.device, root=checkpoint, threads=self.threads, cache_bytes=self.cache_bytes, **kwargs
        )


def images_enabled(environ: Mapping[str, str] | None = None) -> bool:
    """Whether this launch accepts images (the processor's supported limit; read in the API server process)."""

    try:
        return Qwen38VLLMVisionSettings.from_env(environ).enabled
    except Qwen38VLLMVisionError:
        return True  # the engine refuses the bad setting at load with the message; the frontend stays permissive


# -- a request's image inputs ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Qwen38VLLMImage:
    """One image of a request: its pad run ``[start, stop)``, grid, vLLM identifier and pixel patches (None when vLLM
    stripped the payload: served from the LRU only)."""

    start: int
    stop: int
    grid: mrope.Qwen38ImageGrid
    identifier: str
    patches: torch.Tensor | None

    @property
    def tokens(self) -> int:
        return self.stop - self.start


@dataclass
class Qwen38VLLMVisionInputs:
    """An image prompt's inputs: the images in prompt order and the MRoPE positions of every token."""

    images: tuple[Qwen38VLLMImage, ...]
    positions: mrope.Qwen38MRoPEPositions
    encoder: Any = None  # a Qwen38VisionEncoder (or a test's stand-in with ``features(identifier, patches, grid)``)
    tower_s: float = 0.0  # the last prompt() call's feature time
    computed: int = 0  # images the last prompt() call asked the encoder for
    clock: Any = field(default=time.perf_counter, repr=False)

    @property
    def spans(self) -> tuple[tuple[int, int, str], ...]:
        """``(start, stop, identifier)`` per image: the chat session's reuse key."""

        return tuple((image.start, image.stop, image.identifier) for image in self.images)

    @property
    def delta(self) -> int:
        return self.positions.delta

    @property
    def digest(self) -> str:
        return hashlib.sha256("\0".join(image.identifier for image in self.images).encode()).hexdigest()[:32]

    def image_features(self, image: Qwen38VLLMImage) -> torch.Tensor:
        if self.encoder is None:
            raise Qwen38VLLMVisionError("image input is off: no vision encoder on this launch")
        if image.patches is None:
            cached = getattr(self.encoder, "cached", lambda identifier: None)(image.identifier)
            if cached is None:
                raise Qwen38VLLMVisionError(
                    f"image {image.identifier}: vLLM sent no pixels (prefix caching on?) and its features are not "
                    "cached"
                )
            return cached
        grid = torch.tensor([image.grid.as_tuple()], dtype=torch.long)
        try:
            features = self.encoder.features(image.identifier, image.patches, grid)
        except vision_host.Qwen38VisionEncoderError as error:
            raise Qwen38VLLMVisionError(str(error)) from error
        if tuple(features.shape) != (image.tokens, FEATURE_DIM) or features.dtype != torch.bfloat16:
            raise Qwen38VLLMVisionError(
                f"the tower returned {features.dtype} {tuple(features.shape)} for an image of {image.tokens} tokens"
            )
        return features

    def prompt(self, common: int = 0) -> vision_splice.Qwen38VisionPrompt:
        """The chain's vision input for a prefill from position ``common``: every position, and the features of the
        images at or after ``common`` (those below are already on the device; the reuse rule keeps them whole)."""

        started = self.clock()
        wanted = [image for image in self.images if image.start >= common]
        if any(image.start < common < image.stop for image in self.images):
            raise Qwen38VLLMVisionError(f"a prefill from {common} would split an image (spans {self.spans})")
        self.computed = len(wanted)
        rows = [self.image_features(image) for image in wanted]
        features = torch.cat(rows) if rows else torch.empty((0, FEATURE_DIM), dtype=torch.bfloat16)
        self.tower_s = self.clock() - started
        return vision_splice.Qwen38VisionPrompt(
            self.positions, features, self.digest, tuple(image.identifier for image in self.images)
        )


ROW_FIELDS = MM_FIELDS + ("pixel_values_videos",)  # the per-request lists vision_inputs reads


def row_kwargs(kwargs: Mapping[str, Any], row: int, rows: int) -> dict[str, Any]:
    """Row ``row``'s multimodal kwargs of a batched prefill (D22, the MTP lanes) as one request's: the plugin passes
    each field as a list over the step's ``rows`` requests (``_gather_multi_modal_inputs``: None for a text request,
    else one value per item), so each field becomes the one-request list ``[values[row]]`` :func:`vision_inputs`
    reads. Fields absent (or None) stay absent."""

    if not 0 <= row < rows:
        raise Qwen38VLLMVisionError(f"row {row} outside a prefill of {rows} rows")
    out: dict[str, Any] = {}
    for key in ROW_FIELDS:
        values = kwargs.get(key)
        if values is None:
            continue
        values = list(values)
        if len(values) != rows:
            raise Qwen38VLLMVisionError(f"{key} holds {len(values)} requests for a prefill of {rows} rows")
        out[key] = [values[row]]
    return out


def admission_rope_shift(vision: "Qwen38VLLMVisionInputs | None", position: int) -> int:
    """The rotary shift the device position carries after a prefill of ``position`` tokens (0 for text): the chunk
    prefill's hand-off value ``min(shift_at(P), P & ~3)`` (``streamed_prefill`` / ``qwen38_prefill_driver``; the
    forced tail after it is plain text, so the shift is the prompt end's)."""

    if vision is None:
        return 0
    position = int(position)
    return min(vision.positions.shift_at(position), position & ~3)


def _request_items(kwargs: Mapping[str, Any], key: str) -> list[Any] | None:
    """The one request's per-item list of ``key`` (None: the request has no items, or the field is absent)."""

    values = kwargs.get(key)
    if values is None:
        return None
    values = list(values)
    if len(values) != 1:
        raise Qwen38VLLMVisionError(f"one resident sequence: {key} must hold one request, got {len(values)}")
    items = values[0]
    return None if items is None else list(items)


def _grid(value: Any, index: int) -> mrope.Qwen38ImageGrid:
    grid = torch.as_tensor(value).reshape(-1).tolist() if value is not None else None
    if grid is None or len(grid) != 3:
        raise Qwen38VLLMVisionError(f"image {index}: image_grid_thw {value!r} is not one (t, h, w) row")
    try:
        return mrope.Qwen38ImageGrid(*(int(v) for v in grid))
    except ValueError as error:
        raise Qwen38VLLMVisionError(f"image {index}: {error}") from error


def vision_inputs(
    token_ids: Sequence[int], kwargs: Mapping[str, Any], encoder: Any = None
) -> Qwen38VLLMVisionInputs | None:
    """The request's image inputs from ``prefill_forward``'s multimodal kwargs (None: a text prompt), checked
    against the prompt's pad runs. Refuses videos, pads without images and images without their pads."""

    ids = [int(token) for token in token_ids]
    if mrope.VIDEO_TOKEN_ID in ids or _request_items(kwargs, "pixel_values_videos"):
        raise Qwen38VLLMVisionError("video input is not served")
    runs = vision_splice.image_spans(ids)
    grids = _request_items(kwargs, "image_grid_thw")
    if not grids:
        if runs:
            raise Qwen38VLLMVisionError("the prompt holds image pads but the request carries no image")
        return None
    if encoder is None:
        raise Qwen38VLLMVisionError(f"image input is off ({VISION_DEVICE_VARIABLE}=off): text prompts only")
    count = len(grids)
    pixels = _request_items(kwargs, "pixel_values") or [None] * count
    offsets = _request_items(kwargs, "mm_placeholder_offsets") or [None] * count
    lengths = _request_items(kwargs, "mm_placeholder_lengths") or [None] * count
    identifiers = _request_items(kwargs, "mm_identifiers") or [None] * count
    if not len(pixels) == len(offsets) == len(lengths) == len(identifiers) == count:
        raise Qwen38VLLMVisionError(
            f"multimodal fields disagree: {count} grids, {len(pixels)} pixel tensors, {len(offsets)} offsets, "
            f"{len(lengths)} lengths, {len(identifiers)} identifiers"
        )
    if len(runs) != count:
        raise Qwen38VLLMVisionError(f"{len(runs)} image pad runs in the prompt vs {count} images")
    images = []
    for index, ((start, stop), raw_grid, patches, offset, length, identifier) in enumerate(
        zip(runs, grids, pixels, offsets, lengths, identifiers)
    ):
        grid = _grid(raw_grid, index)
        if (offset, length) != (None, None) and (offset, length) != (start, stop - start):
            raise Qwen38VLLMVisionError(
                f"image {index}: placeholder [{offset}, +{length}) vs the pad run [{start}, {stop}) of the prompt"
            )
        if stop - start != grid.merged_tokens:
            raise Qwen38VLLMVisionError(
                f"image {index}: {stop - start} pads vs {grid.merged_tokens} merged tokens of grid {grid.as_tuple()}"
            )
        if patches is not None:
            patches = torch.as_tensor(patches)
            expected = (grid.t * grid.h * grid.w, PATCH_DIM)
            if tuple(patches.shape) != expected:
                raise Qwen38VLLMVisionError(f"image {index}: pixel_values {tuple(patches.shape)}, expected {expected}")
            patches = patches.to(torch.float32)
        if identifier is None:
            if patches is None:
                raise Qwen38VLLMVisionError(f"image {index}: neither pixels nor an identifier")
            identifier = "sha256:" + hashlib.sha256(patches.contiguous().numpy().tobytes()).hexdigest()[:32]
        images.append(Qwen38VLLMImage(start, stop, grid, str(identifier), patches))
    positions = mrope.mrope_positions(ids, [image.grid for image in images])
    if not positions.tail_is_plain(len(ids)):
        raise Qwen38VLLMVisionError(
            "an image ends within the last index block of the prompt: the prompt must end with text after its last "
            "image (the chat template's assistant header does)"
        )
    return Qwen38VLLMVisionInputs(tuple(images), positions, encoder)


# -- prefill hooks (called by qwen38_vllm.Qwen38VLLMSequence.prefill) ---------------------------------------------------


def single_step_pads(token_ids: Sequence[int], common: int, *, chunk_min_rows: int, alignment_steps: Any) -> bool:
    """Whether a prefill from ``common`` would run an image pad as a 1-row step (alignment steps, or a forced tail
    too short for the chunk driver): the pads' features enter only through the chunk prefill's splice. The chat
    session's rule (``Qwen38ChatSession.complete``)."""

    head = [int(token) for token in token_ids[common:-1]]
    aligned = alignment_steps(common, len(head))
    chunkable = len(head) - aligned >= chunk_min_rows
    return bool(vision_splice.image_lanes(head[:aligned] if chunkable else head))


def check_rope_deltas(rope_deltas_all_users: Any, expected: int) -> None:
    """The plugin's decode rope deltas (None between steps of one request) must be the request's prefill delta."""

    if rope_deltas_all_users is None:
        return
    deltas = [int(delta) for delta in torch.as_tensor(rope_deltas_all_users).reshape(-1)]
    if any(delta != int(expected) for delta in deltas):
        raise Qwen38VLLMVisionError(
            f"decode rope deltas {deltas} vs the resident request's {expected} (the device position carries the "
            "prefill's rotary shift)"
        )


def dump_request(
    directory: Path, token_ids: Sequence[int], inputs: Qwen38VLLMVisionInputs, record: Mapping[str, Any]
) -> Path | None:
    """Save one image prefill for the chat-session comparison: ids, grids, identifiers, the features of every image
    (the LRU's for images the prefill reused; None when evicted) and the prefill record."""

    directory.mkdir(parents=True, exist_ok=True)
    features = []
    for image in inputs.images:
        cached = getattr(inputs.encoder, "cached", lambda identifier: None)(image.identifier)
        features.append(cached)
    index = len(list(directory.glob("request-*.pt")))
    path = directory / f"request-{index:04d}.pt"
    torch.save(
        {
            "token_ids": [int(token) for token in token_ids],
            "grids": [image.grid.as_tuple() for image in inputs.images],
            "identifiers": [image.identifier for image in inputs.images],
            "features": features,
            "delta": inputs.delta,
            "record": dict(record),
        },
        path,
    )
    return path


# -- vLLM registration ------------------------------------------------------------------------------------------------


def _explicit_pixel_cap(kwargs: Mapping[str, Any]) -> bool:
    nested = kwargs.get("images_kwargs") if isinstance(kwargs.get("images_kwargs"), Mapping) else {}
    return any(key in source for source in (kwargs, nested) for key in ("max_pixels", "size"))


PROCESSOR_CONFIG_FILES = ("processor_config.json", "preprocessor_config.json", "tokenizer_config.json")
_STOCK_PROCESSORS: dict[tuple, Any] = {}


def processor_names_checkpoint_code(checkpoint: str | os.PathLike) -> bool:
    """True when the checkpoint's processor, image processor or tokenizer config names code shipped in the checkpoint
    (``auto_map``). Transformers then refuses ``Qwen3VLProcessor.from_pretrained`` without ``trust_remote_code``, even
    with the served tokenizer passed in, because it loads the checkpoint's own tokenizer first."""

    for name in PROCESSOR_CONFIG_FILES:
        try:
            document = json.loads((Path(checkpoint) / name).read_text())
        except (OSError, ValueError):
            continue
        if isinstance(document, Mapping) and "auto_map" in document:
            return True
    return False


def stock_hf_processor(checkpoint: str | os.PathLike, tokenizer: Any, **kwargs: object):
    """vLLM's Qwen3-VL processor built from stock Transformers parts: the checkpoint's image and video processors
    (their ``*_processor_type``, loaded with ``trust_remote_code=False``) and the served tokenizer (``--tokenizer``,
    with its chat template). Runs no checkpoint code. ``kwargs`` (vLLM's merged mm kwargs: ``max_pixels``, ``size``,
    ``images_kwargs``) go to the image processor. Cached per checkpoint, tokenizer and kwargs."""

    from transformers import AutoImageProcessor, AutoVideoProcessor
    from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

    image_kwargs = {key: value for key, value in kwargs.items() if key not in ("tokenizer", "images_kwargs")}
    nested = kwargs.get("images_kwargs")
    if isinstance(nested, Mapping):
        image_kwargs.update(nested)
    key = (str(checkpoint), id(tokenizer), repr(sorted(image_kwargs.items())))
    processor = _STOCK_PROCESSORS.get(key)
    if processor is None:
        image_processor = AutoImageProcessor.from_pretrained(str(checkpoint), trust_remote_code=False, **image_kwargs)
        video_processor = AutoVideoProcessor.from_pretrained(str(checkpoint), trust_remote_code=False)
        processor = Qwen3VLProcessor(
            image_processor=image_processor,
            tokenizer=tokenizer,
            video_processor=video_processor,
            chat_template=getattr(tokenizer, "chat_template", None),
        )
        _STOCK_PROCESSORS[key] = processor
    return processor


def processing_info_class() -> type:
    """:class:`Qwen38ProcessingInfo` (built on first use: it subclasses vLLM's Qwen3-VL processing info)."""

    from vllm.model_executor.models.qwen3_vl import Qwen3VLProcessingInfo

    class Qwen38ProcessingInfo(Qwen3VLProcessingInfo):
        """vLLM's Qwen3-VL processing info on the checkpoint's ``Qwen4ExpConfig``: images only, with this port's
        default caps (module docstring)."""

        def get_hf_config(self):
            # the checkpoint's Qwen4ExpConfig (vLLM's own class in 0.31.0, Transformers' elsewhere): no type pin
            return self.ctx.get_hf_config()

        def get_supported_mm_limits(self) -> Mapping[str, int | None]:
            return {"image": None if images_enabled() else 0, "video": 0}

        @cached_property
        def allowed_mm_limits(self) -> Mapping[str, int]:
            mm_config = self.ctx.get_mm_config()
            allowed = {}
            for modality, supported in self.supported_mm_limits.items():
                explicit = mm_config.language_model_only or mm_config.limit_per_prompt.get(modality) is not None
                limit = mm_config.get_limit_per_prompt(modality)
                if modality == "image" and not explicit:
                    limit = DEFAULT_IMAGE_LIMIT
                allowed[modality] = limit if supported is None else min(limit, supported)
            return allowed

        def get_hf_processor(self, **kwargs: object):
            from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

            if not _explicit_pixel_cap(self.ctx.get_merged_mm_kwargs(kwargs)):
                kwargs = {**kwargs, "max_pixels": DEFAULT_MAX_PIXELS}
            model_config = self.ctx.model_config
            if not model_config.trust_remote_code and processor_names_checkpoint_code(model_config.model):
                # a checkpoint whose processor is its own code (the second model): the same processor from stock
                # parts and the served tokenizer, without running that code
                return stock_hf_processor(
                    model_config.model, self.ctx.tokenizer, **self.ctx.get_merged_mm_kwargs(kwargs)
                )
            return self.ctx.get_hf_processor(Qwen3VLProcessor, **kwargs)

    return Qwen38ProcessingInfo


def get_placeholder_str(modality: str, i: int) -> str | None:
    """The chat template's marker for one image (vLLM's Qwen3-VL); other modalities are not served."""

    if modality.startswith("image"):
        return IMAGE_PLACEHOLDER
    raise ValueError(f"only images are served, not {modality!r}")


def register_multimodal(cls: type) -> type:
    """Declare ``cls`` a vLLM multimodal model with this port's processor (no-op without vLLM). Returns ``cls``."""

    try:
        from vllm.model_executor.models.qwen3_vl import Qwen3VLDummyInputsBuilder, Qwen3VLMultiModalProcessor
        from vllm.multimodal import MULTIMODAL_REGISTRY
    except ImportError:  # python_env (no vLLM): the adapter's no-device tests
        return cls
    cls.supports_multimodal = True
    cls.get_placeholder_str = classmethod(lambda _cls, modality, i: get_placeholder_str(modality, i))
    return MULTIMODAL_REGISTRY.register_processor(
        Qwen3VLMultiModalProcessor, info=processing_info_class(), dummy_inputs=Qwen3VLDummyInputsBuilder
    )(cls)
