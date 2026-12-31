# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""nc95 under vLLM (N35, route V): the adapter's host-side logic. No ttnn here: the device work goes through a backend
(`tools/nc95_vllm.py` NC95DeviceBackend on the cards; the no-device tests drive the same class with a fake one).

The plugin's model interface (vllm-tt-plugin docs MODEL_INTERFACE / SPEC_DECODE_CONTRACT):
  prefill_forward   whole prompt per row (vLLM's prefix caching is off); returns the first token (device sampling) or
                    the last row's logits (vLLM's host sampler). N54 S3a, with the paged pool (NC95_KV_PAGED=1):
                    chunked prefill, one prompt under way (PartialPrompt): every row carries its whole sequence
                    (sequence_lens); an intermediate chunk [s, e) runs the passes of the whole prompt's plan that end
                    at or below e (backend.prefill_chunk; its output row is discarded), the chunk that ends the prompt
                    runs the rest and answers as an unchunked prefill;
  decode_forward    an ordinary [B, 1] decode or an argmax_ids verify [B, 1 + K] (K = NC95_SPEC_DEPTH);
  propose_draft_tokens  after every commit (ordinary decodes included): the drafts of the next verify.

The commit queue. The device drives each speculative lane exactly as tools/n23_bench does (prefill with the drafter,
SpecDecoder.start, then step(t0, its own next drafts, p) ...), so a request's tokens are the bench's tokens. Per lane:
  toks       every token the device emitted after the prompt (toks[0] = the prefill's first token);
  committed  how many of them vLLM has committed (synced from every decode input and every propose block);
  queue      toks[committed:], emitted by the device but not yet committed by vLLM;
  nxt        the device's next k drafts (continuing toks[-1]).
propose offers queue + nxt (first K). A verify of [u, d_1 .. d_n] is answered from the queue when the queue covers it
(n < |queue|, or a draft that differs from the queue), else by one device step on (toks[-1], nxt) whose emitted tokens
E are appended: the answer is the walk over queue + E against the drafts (the drafts equal queue + nxt, so the walk
stops at the device's own rejection or bonus). vLLM commits at most n + 1 tokens; the device's surplus (accepted drafts
past the offered ones) stays queued and is delivered by the next call. In steady state the queue is empty and a verify
is one device step (as the bench); a queue appears after the first (ordinary) decode of a request and after a capped
verify, and costs those tokens one step of delivery lag, never a device step.

Stops. vLLM decides every stop (EOS, stop strings / ids, max_tokens) on the tokens it commits; nothing past a commit is
ever returned to it except as the next answer. release_request frees the lane and hands the turn back to the prefix
cache (below).

Prefix reuse (N35 stage 5 over N34's tt/prefix_cache.PrefixCache; vLLM's own prefix caching stays off, so every
prefill_forward carries the whole prompt). The backend prefills through the cache, which starts from the longest usable
cached prefix: the lane's own history (a continuing conversation: no transfer), a restore point of the lane (GDP H2D)
or one spilled to the host (KV + GDP H2D), else cold. A new request takes the free lane with the longest such start
(:func:`choose_lane`). At release the lane's turn goes back to the cache (:func:`hand_back` -> PrefixCache.end_turn):
  emitted  toks[:input_committed], what vLLM delivered as of the last decode input (nothing past a stop);
  raw      toks, what the device's state holds (KV rows up to the position of toks[-1], which is pending);
  verify   (p, a) of the lane's last speculative step: its GDP snapshots roll the state back to prompt + emitted when
           raw runs past it (spec overshoot or tokens vLLM never took); they reach back to the step's base row only,
           so a stop inside the commit queue before that row (the device ran a step ahead of vLLM) loses the lane's
           continuation (its points up to the prompt stay), as does a plain request on an MTP server (its steps write
           no drafter rows) or a host-sampled step past vLLM's last draw.

Lanes (B = --max-num-seqs, 1 to 4; 3-4 only on the shared paged pool). A row's lane is chosen at its prefill
(empty_slots); slot_remap moves slots (vLLM's), lane swaps move lanes (the device's; packed, below).
  spec   greedy or device-sampled requests (temperature >= 0.05, top_p 1, top_k off): the MTP decoders. Two live spec
         lanes that need a step run one LaneSpecDecoder step (a lane whose queue already covers its verify rides along
         unless its queue is >= R); one lane runs its own SpecDecoder (tt/lanes.LaneDriver's rule).
         Packed (N54 S3b, B = 3-4; note "2026-12-25 - nc95 n54 paged pool and four streams" §10.13): the device steps
         one decoder per live count, on lanes 0..n-1. When any spec lane needs a step, every live spec lane steps
         (forced ride-along) except one whose queue holds EOS (a step past it would leave the rows its snapshots roll
         back to) or is 2R long or more (the cap that bounds a queue when vLLM offers fewer drafts than K); such a lane
         answers from its queue and steps again when it needs to. Before the step, lanes swap so that the stepping set
         is 0..n-1 (the backend swaps the device states, the prefix cache's records and the pool's table rows; a lane
         holding nothing is a one-way copy).
  plain  everything else, one Decoder step per call: the model's own host fallback (top_p < 1, top_k), and requests vLLM
         samples on the host (penalties, logprobs): the step returns the head's fp32 logits. v1 limitation: such a
         request is slow, and at B = 2 it also turns every step of the other lane into an ordinary decode (the plugin's
         rule 2), so that lane advances one committed token per step from its queue (one device step per queue
         refill).
Sampling defaults. The view's generation_config.json (write_view) carries the model card's recommendation, temperature
1.0 / top_p 1.0 / min_p 0.005 (:func:`generation_defaults`; NC95_VLLM_TEMPERATURE / _TOP_P / _MIN_P write other
defaults), and vLLM fills a request's unset fields from it (--generation-config auto); a request's own values win. min_p
is per row: the class declares device_min_p, so the plugin admits it with MTP on and hands it over in the rows'
TTMinPSamplingParams; the device sampler applies it per lane.
"""

from __future__ import annotations

import functools
import logging
import math
import os
import secrets
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from models.demos.blackhole.nc95.tools.nc95_vllm_guard import media_present
from models.demos.blackhole.nc95.tt import grammar as GR
from models.demos.blackhole.nc95.tt import prefill_join as PJ
from models.demos.blackhole.nc95.tt.image_ids import ImageRowsError
from models.demos.blackhole.nc95.tt.sampling import GREEDY, SamplingParams

logger = logging.getLogger("vllm.nc95")  # under "vllm": the server's logging config shows its info lines

EOS = 2
PLACEHOLDER_TOKEN_ID = -1  # vllm_tt_plugin.spec_decode.PLACEHOLDER_TOKEN_ID
VOCAB = 262144
SPEC_METHOD = "mtp"
ACCEPT_MODE = "argmax_ids"
MAX_LANES = 4  # 3-4 on the shared paged pool only (NC95_KV_PAGED=1, packed lanes: N54 S3b)
FLAT_MAX_LANES = 2  # without the shared pool
LANE_MAX_CTX = 131072  # tt/model.LANE_MAX_CTX
MAX_CTX = 262144
HEADROOM = 64  # device rows past vLLM's max_model_len: the queue (< 2R) + one step's R rows + slack
# N54 S2 (NC95_KV_PAGED=1): one KV pool shared by the lanes (tt/paged_pool.py; note "2026-12-25 - nc95 n54 paged pool
# and four streams" §10.6). Every live stream may hold up to POOL_BLOCK_ROWS - 1 + max(PAD_ROWS, 3k - 1) rows more than
# vLLM's tokens for it (its last block's unused rows; a prefill pass's pad rows past the prompt), so vLLM's account is
# the pool less that reserve per stream (user 2026-12-25: "Yes reserve changes are fine.").
POOL_BLOCK_ROWS = 2048  # tt/paged.BLOCK_ROWS
PAD_ROWS = 511  # paged_pool.max_pad(tt/model.prefill_forms(8192)): the 1024 -> 1536 form gap
# the model card's recommended sampling (README): the view's generation_config.json defaults; env overrides per field
GENERATION_DEFAULTS = {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005}
GENERATION_ENV = {"temperature": "NC95_VLLM_TEMPERATURE", "top_p": "NC95_VLLM_TOP_P", "min_p": "NC95_VLLM_MIN_P"}
SEED_NONE = -1  # the plugin's SEED_NONE_SENTINEL
MULTIMODAL_KWARGS = ("pixel_values", "image_grid_thw", "mm_inputs", "mm_kwargs", "multi_modal_kwargs", "images")

# What the plugin reads off the class (the TT class in tools/nc95_vllm.py adds fabric_config).
BASE_CAPABILITIES = {
    "supports_chunked_prefill": False,  # the whole prompt per call (fixed 8192-row passes inside)
    "supports_prefix_caching": False,  # N34: model-side reuse; vLLM's prefix cache stays off
    "supports_async_decode": False,  # host tokens are authoritative on every step
    "supports_sample_on_device": True,  # greedy and device-sampled rows return ids
    # the device sampler applies each row's min_p (TTMinPSamplingParams; plugin q38fn/nc95-plugin)
    "device_min_p": True,
    # no "max_device_top_k": declaring it would send every sampled row with top_k unset to the host sampler; a top_k
    # row instead reaches the model, which samples it with its own host fallback (exact law)
    "supports_device_penalties": False,  # every penalty samples on vLLM's host sampler (plain lane, logits)
    "supports_spec_decode": True,
    "spec_requirements": ["device_propose", "hidden_feed", "checkpoint_mtp"],
    "spec_hidden_handoff": ["on_device"],
    # a device-sampled verify answers with the device's rejection-sampling decision (accepted drafts, then the
    # residual / bonus draw), which the plugin's id walk commits exactly
    "spec_ids_are_sampled": True,
    # N53: vLLM's grammar masks are applied to the logits on the device (tt/grammar.MaskTable), on ordinary decodes and
    # (plugin q38fn/nc95-n53-plugin) on the MTP verifies, which wait for them (sample_deferred_decode)
    "supports_device_grammar": True,
}


TRACE_RESIDENT_ENV = "NC95_TRACE_RESIDENT"  # N52: decode traces survive a prefill (tt/residency.py)


def chunked_prefill(environ: Mapping[str, str] | None = None) -> bool:
    """N54 S3a (user 2026-12-25, nc95 server only): with the paged pool (NC95_KV_PAGED=1) vLLM chunks prompts, one
    prompt under way at a time (the plugin's prefill_reads_whole_sequence rule; docs/SCHEDULING.md)"""
    return kv_paged(environ)


# SP1: several short prompts in one step, prefilled in lockstep, and prompts whose cached part is not chunked. All off
# by default. The plugin (its docs/SCHEDULING.md) reads JOIN_CAPABILITY from the class and calls the adapter's
# prefill_tokens_left.
JOIN_ENV = "NC95_PREFILL_JOIN"  # 1: short prompts of one step run together
JOIN_TOKENS_ENV = "NC95_PREFILL_JOIN_TOKENS"  # the tokens such a group may still have to compute, in total
SKIP_ENV = "NC95_PREFILL_SKIP_CACHED"  # 1: a long prompt's chunks start at its cached prefix
JOIN_CAPABILITY = "joined_prefill_limits"
# Measured (note 2026-12-26 - nc95 sp1 prompts in lockstep, k2): together, the mean first-token time was shorter at
# every measured group of up to 2048 tokens; interpolated, it breaks even at about 2600 (two prompts) to 4000 (four).
JOIN_TOKENS = 2048


def capabilities(environ: Mapping[str, str] | None = None) -> dict:
    """the class's declarations, read once at import: BASE_CAPABILITIES, plus chunked prefill with the paged pool"""
    caps = dict(BASE_CAPABILITIES)
    if chunked_prefill(environ):
        caps["supports_chunked_prefill"] = True
        # every prefill row carries its whole sequence (sequence_lens): a chunk runs passes of the whole prompt's plan
        caps["prefill_reads_whole_sequence"] = True
        if PJ.switch(JOIN_ENV, environ):
            caps[JOIN_CAPABILITY] = {"prompts": MAX_LANES, "tokens": PJ.positive(JOIN_TOKENS_ENV, JOIN_TOKENS, environ)}
    return caps


def residency_built() -> bool:
    """N52's trace residency (tt/residency.py) is in this tree"""
    return os.path.isfile(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tt", "residency.py"))


def require_trace_residency(caps: Mapping[str, Any], environ: Mapping[str, str] | None = None,
                            built: bool | None = None) -> None:
    """N54 S3a: chunked prefill needs N52's resident decode traces; without them every chunk would release the
    decode traces and the next two decode steps re-capture them (165 + 349 ms at B=1), each chunk again"""
    environ = os.environ if environ is None else environ
    if not caps.get("supports_chunked_prefill"):
        return
    if not (residency_built() if built is None else built):
        raise NC95VLLMError("chunked prefill (NC95_KV_PAGED=1) needs resident decode traces (N52, tt/residency.py), "
                            "which this tree does not have")
    if environ.get(TRACE_RESIDENT_ENV, "0") != "1":
        raise NC95VLLMError(f"chunked prefill (NC95_KV_PAGED=1) needs resident decode traces: set {TRACE_RESIDENT_ENV}=1 "
                            "(tools/nc95_vllm_serve.sh does with the paged pool); without them every chunk would "
                            "re-capture the decode traces")


@dataclass
class PartialPrompt:
    """N54 S3a: the prompt under way (chunked prefill). Its lane is taken (no other prompt is admitted on it) but holds
    no running request until the chunk that ends the prompt; `done` is the position vLLM has scheduled up to."""

    slot: int
    lane: int
    prompt: list[int]
    done: int
    chunks: int = 1
    started: float = 0.0
    images: Any = None  # tt/image_ids.PromptImages, with the rows made so far


class NC95VLLMError(ValueError):
    """A call the adapter refuses (a contract the plugin broke or a launch this port does not serve)."""


# ------------------------------------------------------------------------------------------------ launch settings
def generation_defaults(environ: Mapping[str, str] | None = None) -> dict[str, float]:
    """The sampling defaults written to the view's generation_config.json: GENERATION_DEFAULTS, each overridable by
    its GENERATION_ENV variable (temperature >= 0, top_p in (0, 1], min_p in [0, 1))."""
    environ = os.environ if environ is None else environ
    out = dict(GENERATION_DEFAULTS)
    for name, env in GENERATION_ENV.items():
        raw = environ.get(env, "").strip()
        if not raw:
            continue
        try:
            value = float(raw)
        except ValueError as error:
            raise NC95VLLMError(f"{env} must be a number, got {raw!r}") from error
        ok = {"temperature": value >= 0.0, "top_p": 0.0 < value <= 1.0, "min_p": 0.0 <= value < 1.0}[name]
        if not ok or math.isnan(value):
            raise NC95VLLMError(f"{env} {value} is out of range for {name}")
        out[name] = value
    return out


def spec_depth(environ: Mapping[str, str] | None = None) -> int:
    """K: the drafter depth the decoders are built for (tt/decode.SPEC_DEPTH reads the same variable)."""
    environ = os.environ if environ is None else environ
    return int(environ.get("NC95_SPEC_DEPTH", "2"))


def kv_paged(environ: Mapping[str, str] | None = None) -> bool:
    """NC95_KV_PAGED=1: the paged KV pool (tt/paged.PAGED reads the same variable)"""
    environ = os.environ if environ is None else environ
    return environ.get("NC95_KV_PAGED", "0") == "1"


def stream_reserve(k: int) -> int:
    """rows one live stream may hold past vLLM's tokens for it (paged_pool.stream_slack at bs 2048, the 8192 forms)"""
    # decode lookahead past vLLM's rows: paged_pool.decode_rows_past_vllm at the packed lanes' longest queue (2k + 1)
    return POOL_BLOCK_ROWS - 1 + max(PAD_ROWS, max(0, 3 * int(k) - 1))


POOL_TOKENS_ENV = "NC95_KV_POOL_TOKENS"
TARGET_POOL_TOKENS = 524_288  # the user's target (12-25): one pool shared by up to 4 streams, once N38 frees the memory


DRAFT_HEAD_MB = 226.5  # per card: the draft passes' own LM head (tt/draft_head.py), in the same memory as the pool


def pool_tokens(environ: Mapping[str, str] | None = None) -> int | None:
    """N54 S2: the shared pool's usable rows as its own launch value (q38fn's QWEN38_QSA_POOL_TOKENS); None = unset:
    the pool is sized from --max-model-len (one context plus the reserves, as 6083f9f6). Rounded up to 2048-row
    blocks by shared_pool_plan."""
    environ = os.environ if environ is None else environ
    v = environ.get(POOL_TOKENS_ENV, "").strip()
    if not v:
        return None
    n = int(v)
    if n < POOL_BLOCK_ROWS:
        raise NC95VLLMError(f"{POOL_TOKENS_ENV}={v}: the pool needs at least one {POOL_BLOCK_ROWS}-row block")
    return n


def _pool_budget(pool: int, seqs: int, k: int, vllm_block: int | None) -> tuple[int, int, int, int]:
    """(blocks, budget, reserve, plugin_extra) of a pool of `pool` usable rows"""
    vb = int(vllm_block or POOL_BLOCK_ROWS)
    blocks = -(-int(pool) // POOL_BLOCK_ROWS)
    reserve = stream_reserve(k)
    return blocks, blocks * POOL_BLOCK_ROWS - seqs * reserve, reserve, seqs * vb + vb


def default_max_model_len(pool: int, seqs: int, k: int, vllm_block: int | None = None) -> int:
    """the longest --max-model-len a fixed pool serves: the pool less every stream's reserve and the plugin's own
    additions (one request at full length plus its verify lookahead fits vLLM's account), capped by what one stream
    can have (MAX_CTX less the headroom rows)"""
    seqs = max(int(seqs), 1)
    _, budget, _, extra = _pool_budget(pool, seqs, k, vllm_block)
    return max(0, min(budget - extra - int(k) - 1, MAX_CTX - HEADROOM))


def vllm_block_size() -> int | None:
    try:
        from vllm.config import get_current_vllm_config_or_none
    except ImportError:
        return None
    config = get_current_vllm_config_or_none()
    bs = getattr(getattr(config, "cache_config", None), "block_size", None)
    return None if bs is None else int(bs)


def shared_pool_plan(max_model_len: int, seqs: int, k: int, vllm_block: int | None = None,
                     pool: int | None = None) -> dict:
    """N54 S2: the shared pool for `seqs` lanes at vLLM's max_model_len, and vLLM's account on it.

    The pool holds one request at max_model_len plus its verify lookahead (k + 1) and every stream's reserve; its
    budget (what vLLM's account may hold, §10.6) = usable rows - seqs x reserve. The plugin adds max(block_size,
    output width 1) per sequence to get_max_tokens_all_users and rounds up to its blocks, so the value returned to it
    (`max_tokens_all_users`) is the budget less that (vllm_block None: the vLLM block size is unknown here, so the
    pool block size is assumed, the most it can be).

    pool (NC95_KV_POOL_TOKENS, coordinator S2 item 3): a fixed pool of that many usable rows instead; max_model_len
    must fit it (default_max_model_len)."""
    seqs, vb = max(int(seqs), 1), int(vllm_block or POOL_BLOCK_ROWS)
    reserve = stream_reserve(k)
    plugin_extra = seqs * vb + vb
    need = int(max_model_len) + int(k) + 1
    if pool is None:
        blocks = -(-(need + plugin_extra + seqs * reserve) // POOL_BLOCK_ROWS)
    else:
        blocks = -(-int(pool) // POOL_BLOCK_ROWS)
        if need + plugin_extra > blocks * POOL_BLOCK_ROWS - seqs * reserve:
            raise NC95VLLMError(f"--max-model-len {max_model_len} does not fit the {blocks * POOL_BLOCK_ROWS}-row KV pool "
                                f"({POOL_TOKENS_ENV}) shared by {seqs} streams: at most "
                                f"{default_max_model_len(pool, seqs, k, vllm_block)}. A larger pool needs more of each "
                                f"card's memory, where the draft passes' LM head takes {DRAFT_HEAD_MB} MB, too")
    budget = blocks * POOL_BLOCK_ROWS - seqs * reserve
    lane_rows = (int(max_model_len) + HEADROOM + 31) // 32 * 32
    if lane_rows > MAX_CTX:
        raise NC95VLLMError(f"--max-model-len {max_model_len} needs {lane_rows} cache rows per lane; the shared pool "
                            f"allows {MAX_CTX} per stream (max --max-model-len {MAX_CTX - HEADROOM})")
    return {"blocks": blocks, "rows": blocks * POOL_BLOCK_ROWS, "budget": budget, "reserve": reserve,
            "max_tokens_all_users": budget - plugin_extra, "lane_rows": lane_rows, "vllm_block": vb}


def max_ctx_for(max_model_len: int, lanes: int) -> int:
    """The model's per-lane cache rows for vLLM's max_model_len (HEADROOM rows past it, 32-aligned)."""
    if lanes > FLAT_MAX_LANES and not kv_paged():
        raise NC95VLLMError(f"{lanes} lanes need the shared paged KV pool (NC95_KV_PAGED=1): flat caches serve "
                            f"{FLAT_MAX_LANES}")
    cap = LANE_MAX_CTX if lanes > 1 else MAX_CTX
    ctx = (int(max_model_len) + HEADROOM + 31) // 32 * 32
    if ctx > cap:
        raise NC95VLLMError(
            f"--max-model-len {max_model_len} needs {ctx} cache rows per lane; {lanes} lane(s) allow {cap} "
            f"(max --max-model-len {cap - HEADROOM})"
        )
    return ctx


def spec_plan_decision(method: str | None, max_num_seqs: int, requested_k: int, depth: int) -> dict:
    """The plugin's config-time admission as a plain dict: {"reject": reason, "supported_k": ...} or {"k": depth}."""
    if method != SPEC_METHOD:
        return {"reject": f"nc95's drafter is the checkpoint's MTP layer: --speculative-config "
                          f"'{{\"method\": \"mtp\", \"num_speculative_tokens\": {depth}}}', not method {method!r}"}
    if not 1 <= int(max_num_seqs) <= MAX_LANES:
        return {"reject": f"nc95 serves --max-num-seqs 1 to {MAX_LANES}, got {max_num_seqs}"}
    if int(max_num_seqs) > FLAT_MAX_LANES and not kv_paged():
        return {"reject": f"--max-num-seqs {max_num_seqs} needs the shared paged KV pool (NC95_KV_PAGED=1); without it "
                          f"nc95 serves 1 or {FLAT_MAX_LANES}"}
    if int(requested_k) != depth:
        return {"reject": f"the decoders are built for depth NC95_SPEC_DEPTH={depth}", "supported_k": (depth,)}
    return {"k": depth}


def cache_launch(environ: Mapping[str, str] | None = None) -> dict:
    """N38 (T2, 12-25): what a launch needs for the expert cache, the rule tt/runtime.open_mesh and the eager tools use:
    with the cache on, 2 command queues (the cuts' reads and the streamed uploads run on cq 1); with streaming, a
    pinned-memory cache limit that holds the cached layers' host images (stream.pinned_cache_bytes: q38fn's
    qwen38_pinned_cache.sh rule). An explicit TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES wins. Cache off: {"cqs": 1,
    "pinned": None} (the launch as before)."""
    from models.demos.blackhole.nc95.tt import expert_cache as EC
    from models.demos.blackhole.nc95.tt import stream as ST

    env = os.environ if environ is None else environ
    cfg = EC.config_from_env(env)
    if cfg is None:
        return {"cqs": 1, "pinned": None}
    pinned = None
    if cfg.stream and not (env.get(ST.PINNED_ENV) or "").strip():
        pinned = ST.pinned_cache_bytes(len(cfg.cached), bits=cfg.bits)
    return {"cqs": 2, "pinned": pinned}


# N38 (coordinator 12-25): the launcher's host memory preflight. The EngineCore's host memory at the target set-up:
# run 4 of the soak (validation/nc95-n38/soak/serve_n38soak.log, counters' rss_mb) 54,477 MiB at the first request
# (prefix store 114 MiB) and 83,355 MiB at the end (store at its 32 GiB budget). The parts: the streamed layers' pinned
# host images (tt/stream.host_bytes_for: 25,367,150,592 B at 14 layers of bf4, TP2), the same images' files in the page cache
# (the CPU MoE maps them, cpu/moe.Nc95CpuMoE banked: a miss reads them; dropped pages would be re-read from disk), the
# prefix store at its budget (NC95_VLLM_PREFIX_BUDGET_GB, default 32 GiB; none with NC95_VLLM_PREFIX_CACHE=0), and the
# rest of the process: 54,477 MiB - 2 x 24,192 MiB images - 114 MiB store = 5,979 MiB, rounded up to 8 GiB with the
# vLLM API server.
PROCESS_HOST_BYTES = 8 << 30
# With images on: the encoder's rows (1 GiB), its weights if it runs on the CPU, or CUDA's own host memory in two processes,
# and the images of the requests under way (28.5 MB each at 1540 x 1540, up to 32 per request, in the API server more than
# once: it peaked at 5.4 GB with one such request at a time)
IMAGE_HOST_BYTES = 16 << 30


def host_memory(environ: Mapping[str, str] | None = None, meminfo: str = "/proc/meminfo") -> dict:
    """The launch's host memory need by part (bytes) against MemAvailable: {"parts": {...}, "need", "available", "ok"}.
    Parts: "expert_images" (pinned host images of the streamed layers), "expert_page_cache" (their files, read by the
    CPU MoE), "prefix_store" (its budget), "process" (PROCESS_HOST_BYTES). Cache off: no expert parts."""
    from models.demos.blackhole.nc95.tt import expert_cache as EC
    from models.demos.blackhole.nc95.tt import prefix_store as PS
    from models.demos.blackhole.nc95.tt import stream as ST

    env = os.environ if environ is None else environ
    tp = int(env.get("QWEN38_TP") or 2)
    parts = {}
    cfg = EC.config_from_env(env)
    if cfg is not None and cfg.stream:
        img = ST.host_bytes_for(len(cfg.cached), tp, cfg.bits)
        parts["expert_images"] = img
        parts["expert_page_cache"] = img
    if (env.get("NC95_VLLM_PREFIX_CACHE") or "1").strip() != "0":
        b = env.get("NC95_VLLM_PREFIX_BUDGET_GB")
        parts["prefix_store"] = int(float(b) * (1 << 30)) if b else int(PS.DEFAULT_BUDGET)
    parts["process"] = PROCESS_HOST_BYTES
    if (env.get("NC95_VLLM_VISION_DEVICE") or "off").strip().lower() != "off":
        parts["images"] = IMAGE_HOST_BYTES
    avail = None
    with open(meminfo) as f:
        for ln in f:
            if ln.startswith("MemAvailable:"):
                avail = int(ln.split()[1]) * 1024
                break
    if avail is None:
        raise ValueError(f"{meminfo} has no MemAvailable line")
    need = sum(parts.values())
    return {"parts": parts, "need": need, "available": avail, "ok": need <= avail}


def host_memory_line(h: dict) -> str:
    gb = lambda b: f"{b / 1e9:.1f} GB"  # noqa: E731
    parts = ", ".join(f"{k.replace('_', ' ')} {gb(v)}" for k, v in h["parts"].items())
    return f"host memory: need {gb(h['need'])} ({parts}), available {gb(h['available'])} (MemAvailable)"


def hf_config_dict(params: Mapping[str, Any]) -> dict:
    """The HF config.json the launcher writes next to the checkpoint (params.json is refused by vLLM's mistral-format
    adapter: quantization qscheme_act BLOCK). model_type nemochonk (registered by the plugin), num_nextn_predict_layers
    for vLLM's mtp SpeculativeConfig (mapped to deepseek_mtp; the drafter runs in the TT model)."""
    mtp = params.get("mtp") or {}
    return {
        "model_type": "nemochonk",
        "architectures": ["NemoChonkForCausalLM"],
        "hidden_size": int(params["dim"]),
        "num_hidden_layers": int(params["n_layers"]),
        "num_attention_heads": int(params["n_heads"]),
        "num_key_value_heads": int(params["n_kv_heads"]),
        "head_dim": int(params["head_dim"]),
        "intermediate_size": int(params.get("hidden_dim", 0)),
        "vocab_size": int(params["vocab_size"]),
        "max_position_embeddings": int(params["max_position_embeddings"]),
        "num_nextn_predict_layers": int(mtp.get("n_layers", 1)) if isinstance(mtp, Mapping) else 1,
        "rms_norm_eps": float(params.get("norm_eps", 1e-5)),
        "rope_theta": float(params.get("rope_theta", 10000.0)),
        "tie_word_embeddings": bool(params.get("tied_embeddings", False)),
        "bos_token_id": 1,
        "eos_token_id": EOS,
        "torch_dtype": "bfloat16",
    }


# ------------------------------------------------------------------------------------------------ sampling rows
def _cell(values: Any, row: int, default: Any) -> Any:
    if values is None:
        return default
    if isinstance(values, torch.Tensor):
        if values.dim() == 0:
            return values.item()
        return values.reshape(-1)[row].item()
    if isinstance(values, (list, tuple)):
        return values[row]
    return values


@dataclass(frozen=True)
class RowSampling:
    """How the model serves one row of one step: kind "greedy" | "device" (the device sampler) | "model_host" (the
    model's own host fallback: top_p < 1, top_k, temperature < 0.05) | "vllm_host" (logits for vLLM's sampler)."""

    kind: str
    params: SamplingParams | None = None

    @property
    def speculates(self) -> bool:
        return self.kind in ("greedy", "device")


def row_seed(sampling_params: Any, row: int) -> int | None:
    """The request's API seed (None: unseeded)."""
    if sampling_params is None:
        return None
    seed = _cell(getattr(sampling_params, "seed", None), row, None)
    if seed is None or int(seed) == SEED_NONE:
        return None
    return int(seed) & ((1 << 64) - 1)


def fp32_decimal(value: Any) -> float:
    """The shortest decimal that rounds to ``value`` in fp32 (q38fn tools/qwen38_vllm.fp32_decimal). The plugin keeps
    the sampling parameters in fp32 tensors, so a request's temperature 0.7 reaches the adapter as 0.699999988...;
    the bench (tools/n23_bench) and every other caller build SamplingParams from the decimal the client sent, and the
    device constants (c, Yth) are integers of those decimals. Every decimal with at most 7 significant digits comes
    back unchanged."""
    import numpy

    return float(str(numpy.float32(float(value))))


def row_sampling(sampling_params: Any, row: int, seed: int, vocab: int = VOCAB) -> RowSampling:
    """The plugin's TTMinPSamplingParams row -> how the model serves it (min_p per row: device_min_p).
    sampling_params None: a host-sampled step."""
    if sampling_params is None:
        return RowSampling("vllm_host")
    penalties = (
        float(_cell(getattr(sampling_params, "presence_penalty", 0.0), row, 0.0)),
        float(_cell(getattr(sampling_params, "frequency_penalty", 0.0), row, 0.0)),
        float(_cell(getattr(sampling_params, "repetition_penalty", 1.0), row, 1.0)),
    )
    if penalties != (0.0, 0.0, 1.0):
        raise NC95VLLMError(f"row {row}: a device-routed row with penalties {penalties} (supports_device_penalties is "
                            "False: the plugin's routing changed)")
    logprobs = _cell(getattr(sampling_params, "enable_log_probs", None), row, False)
    if logprobs:
        raise NC95VLLMError(f"row {row}: a device-routed row asks for logprobs (the plugin's routing changed)")
    if not hasattr(sampling_params, "min_p"):
        raise NC95VLLMError("device-routed rows without min_p: the class declares device_min_p, so the plugin must "
                            "hand over TTMinPSamplingParams (plugin older than q38fn/nc95-plugin's min_p change?)")
    return _law(_cell(sampling_params.temperature, row, 0.0), int(_cell(sampling_params.top_k, row, 0)),
                _cell(sampling_params.top_p, row, 1.0), _cell(sampling_params.min_p, row, 0.0), int(seed), vocab)


@functools.lru_cache(maxsize=64)  # a pure function of values that stay the same for a request's whole life
def _law(temperature: float, top_k: int, top_p: float, min_p: float, seed: int, vocab: int) -> RowSampling:
    temperature, top_p, min_p = fp32_decimal(temperature), fp32_decimal(top_p), fp32_decimal(min_p)
    if top_k <= 0 or top_k >= vocab:
        top_k = 0
    if temperature <= 0.0 or top_k == 1:
        return RowSampling("greedy", GREEDY)
    params = SamplingParams(temperature=temperature, top_p=top_p, min_p=min_p, top_k=top_k, seed=seed)
    return RowSampling("device" if params.device_ok else "model_host", params)


# ------------------------------------------------------------------------------------------------ prefix reuse (N34)
def choose_lane(cache: Any, prompt: Sequence[int], free: Sequence[int], mtp: bool, prefer_empty: bool = False) -> int:
    """the free lane whose cached start for `prompt` is the longest (PrefixCache.decide; ties: one that needs no copy
    out of another lane's rows (N38), then the first free).
    prefer_empty (N54 S2, the shared pool): on a tie a lane holding no history (no continuation, no lane points)
    first, so another lane's history stays until the pool needs its blocks (an idle-lane release) instead of being
    spilled by the cold prefill at once"""
    if cache is None:
        return free[0]
    prompt = [int(t) for t in prompt]

    def empty(lane):
        return prefer_empty and cache.lanes[lane] is None and not cache.store.lane_points(lane)

    def key(lane):
        d = cache.decide(lane, prompt, mtp)
        # N38: on a tie a lane that needs no copy-out of another lane's rows first (e.g. the free lane holding them)
        return d.start, d.mode != "copy", empty(lane), -lane

    return max(free, key=key)


def hand_back(cache: Any, lane: int, emitted: Sequence[int], raw: Sequence[int], verify: tuple | None,
              ahead: bool, keep: bool = True, delivered: Sequence[int] | None = None) -> str:
    """A finished request's turn to the cache (PrefixCache.end_turn; terms in the module docstring). keep False: the
    lane's state past the prompt is not reusable (plain steps on an MTP server write no drafter rows), so only the
    points up to the prompt stay. Returns what was done: "none" (no lane record) / "prefill" (no token came back: the
    prefill's own record stands) / "end_turn" (the lane continues prompt + emitted) / "dropped" (not kept, or ahead) /
    "lost" (raw ran past emitted further than the last step's snapshots reach: the lane's points up to the prompt
    stay)."""
    L = cache.lanes[lane]
    if L is None:
        return "none"
    emitted, raw = [int(t) for t in emitted], [int(t) for t in raw]
    if not raw:
        return "prefill"  # the state covers the prompt, its first token pending: what prefill recorded
    if raw[0] != L.tokens[-1]:
        L.tokens[-1] = raw[0]  # vLLM drew the first token from the prefill's logits (host-sampled), not the argmax
    if ahead or not keep:
        # ahead: a host-sampled step wrote raw[-1]'s row and moved on (an extra token no snapshot undoes); not keep:
        # drafter rows missing. Either way end_turn sees an overshoot without a snapshot and drops the continuation.
        cache.end_turn(lane, emitted, raw + [raw[-1]], None)
        return "dropped"
    if len(raw) == len(emitted) + 1:
        emitted = raw  # raw[-1] is pending (no KV row): the state is prompt + emitted already, nothing to roll back
    elif verify is not None and len(raw) > len(emitted):
        P, p = L.pos, verify[0]
        if P + len(emitted) < p + 1 and delivered:
            # the snapshots reach back to the step's base row p only: keep rows up to p (the least they reach) when
            # vLLM's last commit took them (the runner's commit, cut after the first EOS). A stop the model does not
            # see (stop string or id, max_tokens) may have cut it shorter: the next prompt then misses the lane's
            # history (its prompt point stays), as without this.
            hi = [int(t) for t in delivered]
            if EOS in hi:
                hi = hi[: hi.index(EOS) + 1]
            n = p + 1 - P
            if n <= len(hi) and raw[:n] == hi[:n]:
                emitted = raw[:n]
    cache.end_turn(lane, emitted, raw, verify)
    return "end_turn" if cache.lanes[lane] is not None else "lost"


# ------------------------------------------------------------------------------------------------ the lane record
@dataclass
class LaneRequest:
    """One request in one lane (module docstring: the commit queue)."""

    lane: int
    slot: int
    prompt: list[int]
    mode: str  # "spec" | "plain" | "pending" (N53: a host-sampled prefill; the first decode decides)
    kind: str  # the admission row kind
    params: SamplingParams | None
    seed: int | None
    toks: list[int] = field(default_factory=list)
    committed: int = 0
    input_committed: int = 0  # committed as of the last decode input (vLLM's scheduler: past its stop truncation)
    nxt: list[int] | None = None
    device_steps: int = 0
    calls: int = 0
    queued_answers: int = 0  # calls answered from the queue alone (no device step)
    lagged_tokens: int = 0  # tokens committed one call after the device emitted them
    emitted_at: dict = field(default_factory=dict)  # tok index -> call index the device emitted it in
    pending_logits: Any = None  # (a plain lane on a host-sampled step) the logits of that step
    verify: tuple | None = None  # (p, a) of the last speculative step (its GDP snapshots: N34 end_turn rollback)
    host_step_open: bool = False  # a host-sampled step ran past toks[-1]; vLLM's draw has not come back (sync)
    # N53: speculates after a host-sampled prefill, i.e. may carry a grammar: rows without a mask from vLLM are unknown.
    # Such a lane never holds a commit queue (every emitted token is a row vLLM asked for)
    structured: bool = False
    started: float = field(default_factory=time.perf_counter)

    @property
    def P(self) -> int:
        return len(self.prompt)

    @property
    def queue(self) -> list[int]:
        return self.toks[self.committed :]

    @property
    def device_pos(self) -> int:
        """the position of toks[-1] (the device's next step consumes it there; not yet in the KV)"""
        return self.P + len(self.toks) - 1

    def sync(self, token: int, position: int, scheduled: bool = False) -> None:
        """vLLM committed `token` at `position`: a decode input (scheduled: the scheduler's view, after its stop
        truncation) or a propose block entry (the runner's commit, before it)."""
        idx = int(position) - self.P
        if (self.mode == "plain" or (self.mode == "pending" and not self.toks)) and idx == len(self.toks):
            self.toks.append(int(token))  # vLLM's host sampler drew it from the logits this lane returned
            self.host_step_open = False
        if not 0 <= idx < len(self.toks) or self.toks[idx] != int(token):
            have = self.toks[idx] if 0 <= idx < len(self.toks) else None
            raise NC95VLLMError(f"lane {self.lane}: vLLM committed token {token} at position {position}, the device "
                                f"emitted {have} there (prompt {self.P}, {len(self.toks)} emitted)")
        if idx + 1 < self.committed:
            raise NC95VLLMError(f"lane {self.lane}: vLLM's commit moved back to position {position} "
                                f"({self.committed} committed)")
        self.committed = idx + 1
        if scheduled:
            self.input_committed = idx + 1

    def proposal(self, k: int) -> list[int]:
        """the drafts offered to vLLM: the queue, then the device's own; none past an EOS (vLLM stops there, and a
        verify past it would step the device beyond the rows its snapshots can roll back to: N34 end_turn)"""
        if self.mode != "spec" or self.nxt is None:
            return []
        prop = (self.queue + list(self.nxt))[:k]
        return prop[: prop.index(EOS) + 1] if EOS in prop else prop

    def needs_step(self, drafts: Sequence[int]) -> bool:
        """whether answering a verify of `drafts` (n of them) needs the device: the queue does not cover it"""
        q = self.queue
        n = len(drafts)
        for j in range(min(n, len(q))):
            if int(drafts[j]) != q[j]:
                return False  # the walk stops inside the queue
        return n >= len(q)

    def device_drafts(self, drafts: Sequence[int], k: int) -> list[int]:
        """the drafts the device step verifies: its own (nxt) when vLLM's drafts past the queue are a prefix of them,
        else vLLM's (point-mass accept on the device: still exact) completed from nxt"""
        q = self.queue
        tail = [int(d) for d in drafts[len(q) :]]
        nxt = list(self.nxt or [])
        return (tail + nxt[len(tail) :])[:k]  # == nxt when vLLM's drafts are the offered ones

    def absorb(self, emitted: Sequence[int], nxt: Sequence[int] | None, call: int) -> None:
        for t in emitted:
            self.emitted_at[len(self.toks)] = call
            self.toks.append(int(t))
        self.nxt = None if nxt is None else [int(t) for t in nxt]
        self.device_steps += 1

    def answer(self, drafts: Sequence[int], call: int) -> list[int]:
        """the verify answer over the queue: [accepted drafts .., the first differing token / bonus]"""
        q = self.queue
        out = []
        for j in range(len(drafts) + 1):
            if j >= len(q):
                raise NC95VLLMError(f"lane {self.lane}: the queue {q} does not cover a verify of {list(drafts)}")
            out.append(q[j])
            if j == len(drafts) or int(drafts[j]) != q[j]:
                break
        for j in range(len(out)):
            if self.emitted_at.get(self.committed + j, call) < call:
                self.lagged_tokens += 1
        return out

    def reuse_record(self) -> list[int]:
        """the token history whose KV the lane's state holds and vLLM delivered: prompt + the tokens committed as of
        the last decode input (the last step's commit may still be cut by a stop the model does not see: a stop id,
        a stop string, max_tokens; dropping it costs at most K + 1 reused rows), cut to the rows the KV holds
        (toks[-1] is not in it yet)"""
        out = list(self.toks[: self.input_committed])
        hist = list(self.prompt) + out
        return hist[: self.P + max(0, len(self.toks) - 1)]

    def summary(self) -> dict:
        return {"lane": self.lane, "mode": self.mode, "kind": self.kind, "prompt": self.P, "emitted": len(self.toks),
                "committed": self.committed, "device_steps": self.device_steps, "calls": self.calls,
                "queued_answers": self.queued_answers, "lagged_tokens": self.lagged_tokens,
                "wall_s": round(time.perf_counter() - self.started, 3)}


# ------------------------------------------------------------------------------------------------ helpers
def _rows(values: Any, name: str, rows: int, width: int | None = None) -> list[list[int]]:
    """[rows, width] (or [rows] / [rows * width]) -> list of rows"""
    if values is None:
        raise NC95VLLMError(f"{name} is missing")
    t = torch.as_tensor(values)
    if t.dim() <= 1:
        t = t.reshape(rows, -1)
    if t.shape[0] < rows:
        raise NC95VLLMError(f"{name}: {tuple(t.shape)} has fewer than {rows} rows")
    if width is not None and t.shape[1] < width:
        raise NC95VLLMError(f"{name}: {tuple(t.shape)} is narrower than {width}")
    return [[int(x) for x in row] for row in t.tolist()[:rows]]


def _vector(values: Any, name: str, rows: int) -> list[int]:
    v = torch.as_tensor(values).reshape(-1).tolist()
    if len(v) < rows:
        raise NC95VLLMError(f"{name}: {len(v)} values for {rows} rows")
    return [int(x) for x in v[:rows]]


def _padded(rows: Mapping[int, list[int]], n: int, width: int) -> torch.Tensor:
    """int32 [n, width]: the given rows' ids, PLACEHOLDER_TOKEN_ID after them and in the other rows"""
    out = [[*ids, *[PLACEHOLDER_TOKEN_ID] * (width - len(ids))] for ids in (rows.get(r, ()) for r in range(n))]
    return torch.tensor(out, dtype=torch.int32)


def one_hot_logits(token: int, vocab: int = VOCAB) -> torch.Tensor:
    """a point mass for vLLM's host sampler: every temperature / top-k / top-p / penalty keeps `token` the only
    finite logit"""
    out = torch.full((vocab,), float("-inf"), dtype=torch.float32)
    out[int(token)] = 0.0
    return out


def spec_types() -> Any:
    from vllm_tt_plugin import spec_decode

    return spec_decode


@dataclass(eq=False)
class DecodeCall:
    """one validated decode_forward call; the payload of a deferred one (N53: vLLM's masks arrive after the submit)"""

    rows: int
    width: int
    spec_mode: str | None
    block: list
    positions: list[int]
    valid: list[int]
    live: list[int]


def eos_words(vocab: int) -> np.ndarray:
    """the set {EOS} in vLLM's packing"""
    w = np.zeros(vocab // 32, dtype=np.uint32)
    w[EOS >> 5] = 1 << (EOS & 31)
    return w.view(np.int32)


def mask_rows(grammar_bitmask: Any, call: DecodeCall, vocab: int) -> dict[int, list] | None:
    """vLLM's bitmask [rows, W] or [rows, 1 + drafts, W] (int32, LSB first, 1 = allowed) as {live row: [the set of verify
    row 0 .. num_valid_drafts]} in tt/grammar row values; None without a bitmask. A set that allows nothing (a grammar
    with a dead end; no legal continuation exists) becomes {EOS}: vLLM's grammar rejects that token, which ends this one
    request with an error (finish reason "error"); raising here would stop the engine for every request."""
    if grammar_bitmask is None:
        return None
    t = torch.as_tensor(grammar_bitmask)
    if t.dtype != torch.int32 or t.dim() not in (2, 3) or t.shape[-1] * 32 != vocab or t.shape[0] < call.rows:
        raise NC95VLLMError(f"grammar_bitmask {t.dtype} {tuple(t.shape)}: want int32 [{call.rows}, (rows,) {vocab // 32}]")
    a = (t.unsqueeze(1) if t.dim() == 2 else t).cpu().numpy()
    a.flags.writeable = False  # the rows are views of the plugin's block, which nobody writes (MaskTable.set_rows)
    out = {}
    for r in call.live:
        if call.valid[r] + 1 > a.shape[1]:
            raise NC95VLLMError(f"row {r}: {a.shape[1]} mask rows for {call.valid[r]} drafts")
        out[r] = [GR.as_words(a[r, j], vocab) for j in range(call.valid[r] + 1)]
        for j, m in enumerate(out[r]):
            if m is not None and m[0] == 0 and not m.any():
                logger.error("nc95: row %d: the grammar allows no token at column %d: the request ends there", r, j)
                out[r][j] = eos_words(vocab)
    return out


# ------------------------------------------------------------------------------------------------ the adapter
class NC95VLLMAdapter:
    """The plugin-facing model (module docstring). `backend` runs the device work:

        prefill(lane, prompt, params, spec, logits) -> (first token | None, logits | None, drafts | None)
        with images: prefill(.., images=PromptImages), prefill_chunk(.., images=), prefill_group(.., images=[one per job])
        spec_step({lane: (t0, drafts, position, params)}) -> {lane: (emitted, next drafts)}
        plain_step(lane, t0, position, params) -> token (params) | fp32 logits [V] (params None)
        with a grammar (N53): spec_step(steps, masks={lane: R row values}) and plain_step(.., mask=row value), tt/grammar's
        release(lane); close()
    """

    model_capabilities = capabilities()
    decode_input_update_contract = 1

    def __init__(self, backend: Any, *, lanes: int, depth: int, speculative: bool, max_model_len: int,
                 vocab: int = VOCAB, vllm_config: Any = None, prefix: str = "", vision: Any = None) -> None:
        # vllm_config / prefix: vLLM's registry admits a class only when __init__ takes vllm_config
        if not 1 <= lanes <= MAX_LANES:
            raise NC95VLLMError(f"nc95 serves 1 to {MAX_LANES} lanes, got {lanes}")
        if lanes > 1 and not speculative:
            raise NC95VLLMError(f"--max-num-seqs {lanes} needs the MTP speculative config (the B>1 path is the MTP "
                                "lanes)")
        self.backend = backend
        self.vision = vision  # tools/nc95_vllm_vision.VisionInputs; None: text only
        self.n_lanes = lanes
        self.packed = lanes > FLAT_MAX_LANES  # N54 S3b: spec lanes step on lanes 0..n-1 (module docstring)
        self.k = depth
        self.R = depth + 1
        self.speculative = speculative
        self.max_model_len = max_model_len
        self.vocab = vocab
        self.model_capabilities = dict(type(self).model_capabilities)
        require_trace_residency(self.model_capabilities)
        self.partial: PartialPrompt | None = None  # N54 S3a: the prompt under way (one at a time)
        self.slot_lane: list[int | None] = [None] * lanes
        self.reqs: list[LaneRequest | None] = [None] * lanes
        self.last_moves: dict | None = None
        self.records: dict[int, list[int]] = {}  # lane -> the released request's reuse record (N34)
        self.counters = Counter()
        self.join_limits = self.model_capabilities.get(JOIN_CAPABILITY)  # SP1
        self.answers_left = ((self.join_limits is not None or PJ.switch(SKIP_ENV))
                             and callable(getattr(backend, "tokens_left", None)))
        self.calls = 0
        self.closed = False
        self.pending: DecodeCall | None = None  # N53: the one deferred decode
        self._last_masks = None  # (_masks) the last block of sets, the call's rows and what mask_rows made of them
        self.failed: str | None = None

    # -- vLLM's text-generation protocol: inspected by the registry, never called on the TT path
    def embed_input_ids(self, input_ids: Any) -> Any:
        raise NotImplementedError("nc95 runs through the TT plugin's prefill_forward / decode_forward")

    def forward(self, input_ids: Any, positions: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("nc95 runs through the TT plugin's prefill_forward / decode_forward")

    def compute_logits(self, hidden_states: Any, **kwargs: Any) -> Any:
        raise NotImplementedError("nc95 runs through the TT plugin's prefill_forward / decode_forward")

    # -- config time
    @classmethod
    def get_max_tokens_all_users(cls, *, max_model_len: int | None = None, max_num_seqs: int | None = None,
                                 **kwargs: Any) -> int:
        """vLLM's block pool (unused: the model's caches serve): one context per sequence + the verify lookahead.
        N54 S2 (NC95_KV_PAGED=1): the shared pool less every stream's reserve (shared_pool_plan)."""
        seqs = max(int(max_num_seqs or 1), 1)
        if kv_paged():
            return shared_pool_plan(int(max_model_len or 0), seqs, spec_depth(), vllm_block_size(),
                                    pool_tokens() if seqs > 1 else None)["max_tokens_all_users"]
        return int(max_model_len or 0) * seqs + (spec_depth() + 1) * seqs

    @classmethod
    def get_kv_cache_spec(cls, vllm_config: Any) -> None:
        return None

    @classmethod
    def spec_plan(cls, vllm_config: Any, max_num_seqs: int, requested_k: int) -> Any:
        types = spec_types()
        method = getattr(getattr(vllm_config, "speculative_config", None), "method", None)
        d = spec_plan_decision(None if method is None else str(method), max_num_seqs, requested_k, spec_depth())
        if "reject" in d:
            if "supported_k" in d:
                return types.SpecReject(d["reject"], supported_k=d["supported_k"])
            return types.SpecReject(d["reject"])
        return types.SpecPlan(effective_k=d["k"], lanes_per_request=1, extra_bytes_per_seq=0, extra_bytes_per_token=0,
                              accept_modes=(ACCEPT_MODE,), drafter_state="internal", supports_narrow_decode=True)

    def allocate_kv_cache(self, kv_cache_shape: Any, dtype: Any, num_layers: int) -> list:
        logger.info("nc95: vLLM KV cache %s %s x %s not allocated: the model's per-lane caches serve",
                    tuple(kv_cache_shape), dtype, num_layers)
        return []

    def startup_summary(self) -> str:
        return (f"nc95 vLLM: lanes {self.n_lanes}, MTP {'K=' + str(self.k) if self.speculative else 'off'}, "
                f"max_model_len {self.max_model_len}, sampling defaults {generation_defaults()} (the view's "
                "generation_config.json; a request's own values win; min_p per request), "
                f"prefill seg {getattr(self.backend, 'seg', None)}. "
                "v1 limitation: requests vLLM samples on the host (penalties, logprobs) and the model's host fallback "
                "(top_p < 1, top_k) decode one token per step without MTP; at B=2 a host-sampled request also turns "
                "the other lanes' steps into ordinary decodes")

    # -- lanes
    def _lane(self, slot: int) -> LaneRequest:
        if not 0 <= slot < self.n_lanes:
            raise NC95VLLMError(f"slot {slot} outside the {self.n_lanes} lanes")
        lane = self.slot_lane[slot]
        if lane is None or self.reqs[lane] is None:
            raise NC95VLLMError(f"slot {slot} has no request: no prefill admitted it")
        return self.reqs[lane]

    def _free(self, lane: int) -> bool:
        return self.reqs[lane] is None and (self.partial is None or self.partial.lane != lane)

    def _free_lane(self) -> int:
        for lane in range(self.n_lanes):
            if self._free(lane):
                return lane
        raise NC95VLLMError(f"no free lane ({self.n_lanes} busy)")

    def _choose_lane(self, prompt: Sequence[int], spec: bool) -> int:
        """the free lane to admit `prompt` on: the backend's choice (the longest cached start), else the first free"""
        free = [lane for lane in range(self.n_lanes) if self._free(lane)]
        if not free:
            raise NC95VLLMError(f"no free lane ({self.n_lanes} busy)")
        pick = getattr(self.backend, "choose_lane", None)
        lane = free[0] if pick is None else int(pick(prompt, free, spec))
        if lane not in free:
            raise NC95VLLMError(f"the backend chose lane {lane}, not a free one ({free})")
        return lane

    def _swap_lanes(self, a: int, b: int) -> None:
        """N54 S3b packed lanes: lanes `a` and `b` trade what they hold (the backend swaps the device states, the prefix
        cache's records and the pool's table rows); the requests, the slot map, a prompt under way and the reuse
        records follow."""
        t = time.perf_counter()
        self.backend.swap_lanes(a, b)
        ra, rb = self.reqs[a], self.reqs[b]
        self.reqs[a], self.reqs[b] = rb, ra
        if rb is not None:
            rb.lane = a
        if ra is not None:
            ra.lane = b
        self.slot_lane = [b if x == a else a if x == b else x for x in self.slot_lane]
        if self.partial is not None and self.partial.lane in (a, b):
            self.partial.lane = b if self.partial.lane == a else a
        rec_a, rec_b = self.records.pop(a, None), self.records.pop(b, None)
        if rec_a is not None:
            self.records[b] = rec_a
        if rec_b is not None:
            self.records[a] = rec_b
        self.counters["lane_swaps"] += 1
        logger.info("nc95 packed lanes: lanes %d and %d swapped in %.3f s", a, b, time.perf_counter() - t)

    def _pack(self, lanes: Sequence[int]) -> None:
        """the lanes that step now onto 0..n-1: each one at n or above trades places with a lane below n that does not
        step (lowest with lowest)"""
        n = len(lanes)
        holes = [lane for lane in range(n) if lane not in lanes]
        outs = sorted(lane for lane in lanes if lane >= n)
        for h, o in zip(holes, outs):
            self._swap_lanes(h, o)

    def apply_remap(self, remap: Sequence[int] | None) -> None:
        if remap is None:
            self.last_moves = {}
            return
        remap = [int(v) for v in remap][: self.n_lanes]
        if sorted(remap) != list(range(self.n_lanes)):
            raise NC95VLLMError(f"slot_remap must permute the {self.n_lanes} slots, got {remap}")
        self.last_moves = {old: new for new, old in enumerate(remap) if old != new}
        self.slot_lane = [self.slot_lane[old] for old in remap]
        if self.partial is not None:  # the prompt under way's slot moves with the permutation too
            self.partial.slot = remap.index(self.partial.slot)
        for slot, lane in enumerate(self.slot_lane):
            if lane is not None and self.reqs[lane] is not None:
                self.reqs[lane].slot = slot

    def note_state_slots_moved(self, moves: dict) -> None:
        moves = {int(o): int(n) for o, n in dict(moves).items()}
        if self.last_moves is None or moves != self.last_moves:
            raise NC95VLLMError(f"note_state_slots_moved {moves} is not the permutation the last decode applied "
                                f"({self.last_moves})")
        self.last_moves = None

    # -- prefill
    def prefill_forward(self, *, tokens: torch.Tensor, prompt_lens: Any, start_pos: Any = None, page_table: Any = None,
                        kv_cache: Any = None, enable_trace: bool = False, empty_slots: Any = None,
                        sampling_params: Any = None, **kwargs: Any) -> Any:
        self._require_open()
        for key in ("stage_inputs", "mamba_state"):
            if kwargs.get(key) is not None:
                raise NC95VLLMError(f"prefill input {key!r} is not served (no vLLM prefix caching)")
        for key in MULTIMODAL_KWARGS:  # empty fields ride along with text prompts (the guard serves those too)
            if media_present(kwargs.get(key)) and not (self.vision is not None and key == "images"):
                raise NC95VLLMError(f"prefill input {key!r} is not served "
                                    f"({'text only' if self.vision is None else 'text and images only'})")
        tokens = torch.as_tensor(tokens)
        if tokens.dim() != 2 or not 1 <= tokens.shape[0] <= self.n_lanes:
            raise NC95VLLMError(f"prefill tokens must be [rows <= {self.n_lanes}, T], got {tuple(tokens.shape)}")
        rows = int(tokens.shape[0])
        ends = _vector(prompt_lens, "prompt_lens", rows)
        starts = [0] * rows if start_pos is None else _vector(start_pos, "start_pos", rows)
        slots = list(range(rows)) if empty_slots is None else _vector(empty_slots, "empty_slots", rows)
        seq_lens = kwargs.get("sequence_lens")
        chunked = bool(self.model_capabilities.get("supports_chunked_prefill"))
        if seq_lens is not None and not self.model_capabilities.get("prefill_reads_whole_sequence"):
            raise NC95VLLMError("sequence_lens without prefill_reads_whole_sequence declared")
        totals = list(ends) if seq_lens is None else _vector(seq_lens, "sequence_lens", rows)
        if len(set(slots)) != rows:
            raise NC95VLLMError(f"empty_slots {slots} must name {rows} distinct slots")
        host = sampling_params is None
        out = torch.zeros((rows, 1, self.vocab), dtype=torch.float32) if host else torch.zeros((rows, 1), dtype=torch.int32)
        if chunked and rows > 1 and (self.partial is not None or any(e < t for e, t in zip(ends, totals))):
            raise NC95VLLMError(f"{rows} prefill rows with a prompt under way (prefill_reads_whole_sequence: one "
                                "prefilling request at a time; docs/SCHEDULING.md)")
        if rows > 1 and chunked and self._joins():
            self._prefill_rows_joined(tokens, totals, starts, slots, sampling_params, out, kwargs)
            return out
        for r in range(rows):
            slot = slots[r]
            if not 0 <= slot < self.n_lanes:
                raise NC95VLLMError(f"row {r}: slot {slot} outside the {self.n_lanes} lanes")
            P, end, start = totals[r], ends[r], starts[r]
            if not 0 < end <= P <= tokens.shape[1] or not 0 <= start < end:
                raise NC95VLLMError(f"row {r}: prefill span [{start}, {end}) of a {P}-token sequence "
                                    f"(tokens {tuple(tokens.shape)})")
            if P + 1 > self.max_model_len:
                raise NC95VLLMError(f"row {r}: a {P}-token prompt leaves no room in max_model_len "
                                    f"{self.max_model_len}")
            pa = self.partial
            if pa is not None and pa.slot == slot and start == 0:
                # the request under way restarts from 0 (vLLM preempted it and recomputes): the rows already written
                # stay on the lane as its own continuation (PrefixCache.abort), so the restart continues them
                logger.info("nc95 chunked prefill: slot %d restarts from 0 (preempted at %d of %d tokens)", slot,
                            pa.done, len(pa.prompt))
                self._abort_partial()
                pa = None
            if pa is not None and pa.slot != slot:
                raise NC95VLLMError(f"row {r}: a prefill on slot {slot} while slot {pa.slot}'s prompt is under way "
                                    f"({pa.done} of {len(pa.prompt)} tokens; one prompt at a time)")
            if pa is None and start != 0:
                raise NC95VLLMError(f"row {r}: prefill span [{start}, {end}) continues no prompt under way (a chunk "
                                    "from 0 starts one)" if chunked else
                                    f"row {r}: prefill span [{start}, {end}) (the whole prompt from 0 only)")
            if pa is None and end < P and not chunked:
                raise NC95VLLMError(f"row {r}: a chunk [{start}, {end}) of {P} tokens: chunked prefill is not declared")
            prompt, images = self._prompt(tokens, r, P, kwargs, None if pa is None else pa.images)
            with_images = {} if images is None else {"images": images}
            if pa is not None:
                if start != pa.done or prompt != pa.prompt:
                    raise NC95VLLMError(f"row {r}: chunk [{start}, {end}) does not continue the prompt under way on "
                                        f"slot {slot} (scheduled to {pa.done}"
                                        f"{'' if prompt == pa.prompt else ', other tokens'})")
            elif self.slot_lane[slot] is not None:
                raise NC95VLLMError(f"row {r}: slot {slot} still holds a request (no release_request)")
            if end < P:  # an intermediate chunk: the passes ending at or below `end`; its output row is discarded
                if pa is None:
                    lane = self._choose_lane(prompt, self.speculative)
                    pa = self.partial = PartialPrompt(slot, lane, prompt, 0, 0, time.perf_counter())
                pa.images = images
                t = time.perf_counter()
                try:
                    self.backend.prefill_chunk(pa.lane, prompt, end, **with_images)
                except ImageRowsError:  # the backend has put the lane to rest (as for an aborted prompt)
                    self.partial = None
                    raise
                pa.done, pa.chunks = end, pa.chunks + 1
                self.counters["prefill_chunks"] += 1
                logger.info("nc95 chunked prefill: lane %d slot %d, chunk %d to %d of %d tokens, %.3f s", pa.lane, slot,
                            pa.chunks, end, P, time.perf_counter() - t)
                continue
            api_seed, seed, rs, mode = self._row_mode(sampling_params, r)
            lane = self._choose_lane(prompt, mode != "plain") if pa is None else pa.lane
            req = LaneRequest(lane=lane, slot=slot, prompt=prompt, mode=mode, kind=rs.kind, params=rs.params,
                              seed=None if host else seed)
            started = time.perf_counter() if pa is None else pa.started
            if pa is not None:
                self.partial = None  # the backend's prefill below ends the prompt under way on its lane
                self.counters["prefill_chunked"] += 1
            result = self.backend.prefill(lane, prompt, rs.params, mode != "plain", host, **with_images)
            self._admit(req, result, host, out[r, 0:1], api_seed, started, getattr(self.backend, "last_prefix", None),
                        "" if pa is None else f", {pa.chunks + 1} chunks")
        self._drop_holds()
        return out

    def _prompt(self, tokens, r: int, P: int, kwargs, before=None) -> tuple:
        """row r's (token list, PromptImages or None): with images their places carry ids of their own (tt/image_ids)"""
        ids = [int(t) for t in tokens[r, :P].tolist()]
        if self.vision is None:
            return ids, None
        return self.vision.prompt(ids, kwargs, r, int(tokens.shape[0]), before)

    def _row_mode(self, sampling_params, r: int) -> tuple:
        """row r's (API seed or None, seed, RowSampling, mode)"""
        api_seed = row_seed(sampling_params, r)
        seed = api_seed if api_seed is not None else secrets.randbits(63)
        rs = row_sampling(sampling_params, r, seed, self.vocab)
        mode = "spec" if self.speculative and rs.speculates else "plain"
        if sampling_params is None and self.speculative and self.device_grammar_enabled:
            mode = "pending"  # N53: vLLM samples a structured request's first token; its decode may speculate
        return api_seed, seed, rs, mode

    def _admit(self, req, result, host: bool, out, api_seed, started: float, prefix, note: str) -> None:
        """the prompt of `req` is prefilled on its lane: its output row (`out`), its records, its log line"""
        t0, logits, nxt = result
        self.counters[f"prefill_{req.mode}_{req.kind}"] += 1
        if host:
            if logits is None:
                raise NC95VLLMError("the backend returned no logits for a host-sampled prefill")
            out[0] = logits.reshape(-1)[: self.vocab]
        else:
            req.toks.append(int(t0))
            req.emitted_at[0] = self.calls
            out[0] = int(t0)
        req.nxt = None if nxt is None else [int(t) for t in nxt]
        self.reqs[req.lane] = req
        self.slot_lane[req.slot] = req.lane
        # the API seed: a seeded request's device draws are keyed by its tile row, i.e. by this lane too
        logger.info("nc95 prefill: lane %d slot %d, %d tokens, %s (%s), seed %s, %.3f s, prefix %s%s", req.lane,
                    req.slot, len(req.prompt), req.mode, req.kind, api_seed, time.perf_counter() - started, prefix, note)

    # -- SP1: several prompts of one step
    def _joins(self) -> bool:
        can = getattr(self.backend, "can_join", None)
        return self.join_limits is not None and can is not None and bool(can())

    def _drop_holds(self) -> None:
        """the step a prefill_tokens_left answer was given for has run: its cached points may be evicted again"""
        if self.answers_left:
            self.backend.drop_holds()

    def prefill_tokens_left(self, tokens) -> int | None:
        """SP1, the plugin's optional hook, asked by the scheduler between steps: how many of a waiting request's
        `tokens` (its whole sequence) a prefill would still compute, after the model's own prefix cache. None: no
        statement (the switches are off, or no prefix cache). A hint: prefill_forward decides again. Host only; it
        changes nothing but a mark that keeps the point it counted on from being evicted before the next step has run."""
        if not self.answers_left or self.closed or len(tokens) < 1:
            return None
        return self.backend.tokens_left(tokens, [lane for lane in range(self.n_lanes) if self._free(lane)])

    def _prefill_rows_joined(self, tokens, totals, starts, slots, sampling_params, out, kwargs) -> None:
        """SP1: the whole prompts of one call, in row order: those the group rule lets join run in lockstep; the others
        as groups of one, exactly as without the switch. Every row is checked before any runs."""
        rows, host = [], sampling_params is None
        for r, slot in enumerate(slots):
            P = totals[r]
            if not 0 <= slot < self.n_lanes:
                raise NC95VLLMError(f"row {r}: slot {slot} outside the {self.n_lanes} lanes")
            if not 0 < P <= tokens.shape[1] or starts[r] != 0:
                raise NC95VLLMError(f"row {r}: prefill span [{starts[r]}, {P}) (tokens {tuple(tokens.shape)}): prompts "
                                    "that share a step are whole")
            if P + 1 > self.max_model_len:
                raise NC95VLLMError(f"row {r}: a {P}-token prompt leaves no room in max_model_len {self.max_model_len}")
            if self.slot_lane[slot] is not None:
                raise NC95VLLMError(f"row {r}: slot {slot} still holds a request (no release_request)")
            prompt, images = self._prompt(tokens, r, P, kwargs)
            rows.append((r, slot, prompt, *self._row_mode(sampling_params, r), images))
        rule = PJ.Rule(max_tokens=self.join_limits["tokens"], max_rows=self.backend.seg, grid=self.backend.seg,
                       max_prompts=self.join_limits["prompts"])
        group: list = []  # [(row, lane, Candidate)]

        def choose(row):
            taken = {lane for _, lane, _ in group}
            free = [lane for lane in range(self.n_lanes) if self._free(lane) and lane not in taken]
            if not free:
                raise NC95VLLMError(f"no free lane ({self.n_lanes} busy)")
            lane = int(self.backend.choose_lane(row[2], free, row[6] != "plain"))
            return row, lane, self.backend.join_candidate(lane, row[2])

        for row in rows:
            m = choose(row)
            if group and not (rule.admits([c for _, _, c in group], m[2])
                              and self.backend.join_fits([c.forms for _, _, c in group] + [m[2].forms])):
                self._run_group(group, host, out)
                group.clear()
                m = choose(row)  # the group's prompts are in the cache now
            group.append(m)
        self._run_group(group, host, out)
        self._drop_holds()

    def _run_group(self, group, host: bool, out) -> None:
        reqs, images = [], [row[-1] for row, _, _ in group]
        for (r, slot, prompt, api_seed, seed, rs, mode, _), lane, _ in group:
            reqs.append((r, api_seed, LaneRequest(lane=lane, slot=slot, prompt=prompt, mode=mode, kind=rs.kind,
                                                  params=rs.params, seed=None if host else seed)))
        started = time.perf_counter()
        done = None
        if len(reqs) > 1:
            with_images = {"images": images} if any(im is not None for im in images) else {}
            done = self.backend.prefill_group([(q.lane, q.prompt, q.params, q.mode != "plain") for _, _, q in reqs], host,
                                              **with_images)
        if done is None:  # one prompt, or a failed group (its lanes are empty): each prompt as without the switch
            for (r, api_seed, q), im in zip(reqs, images):
                started = time.perf_counter()
                with_images = {} if im is None else {"images": im}
                result = self.backend.prefill(q.lane, q.prompt, q.params, q.mode != "plain", host, **with_images)
                self._admit(q, result, host, out[r, 0:1], api_seed, started, getattr(self.backend, "last_prefix", None), "")
            return
        left = sum(c.left for _, _, c in group)
        self.counters["prefill_groups"] += 1
        self.counters["prefill_joined"] += len(reqs)
        for (r, api_seed, q), (*result, prefix) in zip(reqs, done):
            self._admit(q, result, host, out[r, 0:1], api_seed, started, prefix,
                        f", joined {len(reqs)} prompts {left} tokens")

    # -- decode
    def decode_forward(self, *, tokens: torch.Tensor, start_pos: Any, page_table: Any = None, kv_cache: Any = None,
                       enable_trace: bool = False, read_from_device: bool = False, rope_deltas_all_users: Any = None,
                       slot_remap: Any = None, reload_inputs: bool = True, reload_page_table: bool = False,
                       reload_sampling_params: bool = False, reset_sampling_state: bool = False,
                       sampling_params: Any = None, prompt_tokens: Any = None, output_tokens: Any = None,
                       **kwargs: Any) -> Any:
        self._require_open()
        self._drop_holds()
        kwargs.pop("early_next_pass", None)  # the plugin's prelaunch gate (nothing to prelaunch here)
        spec_mode = kwargs.pop("spec_mode", None)
        num_valid = kwargs.pop("num_valid_drafts", None)
        kwargs.pop("accepted_counts", None)  # the positions say the same (each row's input sits at its commit)
        if "reset_batch" in kwargs:
            raise TypeError("decode_input_update_contract 1: reset_batch is not accepted")
        if kwargs.pop("spec_logprobs", None) is not None:
            raise NC95VLLMError("spec_logprobs: logprobs are not answered by ids (spec_argmax_logprobs is undeclared)")
        defer = bool(kwargs.pop("defer_device_sampling", False))
        if defer and not self.device_grammar_enabled:
            raise NC95VLLMError("deferred (grammar) device sampling is not declared")
        if defer and sampling_params is not None:
            raise NC95VLLMError("a deferred decode takes its sampling params with its masks (sample_deferred_decode)")
        if self.pending is not None:
            raise NC95VLLMError("a deferred decode is pending: sample_deferred_decode must consume it first")
        if not reload_inputs:
            raise NC95VLLMError("host tokens are authoritative on this adapter: reload_inputs must be True")
        if (spec_mode is None) != (num_valid is None):
            raise NC95VLLMError("spec_mode and num_valid_drafts arrive together (the contract's verify call)")
        if spec_mode is not None and spec_mode != ACCEPT_MODE:
            raise NC95VLLMError(f"spec_mode {spec_mode!r}: this plan serves {ACCEPT_MODE!r} only")
        if spec_mode is not None and sampling_params is None and not defer:
            raise NC95VLLMError("an argmax_ids verify of a host-sampled step (the plugin certifies device-sampled rows)")
        width = 1 if spec_mode is None else self.k + 1
        tokens = torch.as_tensor(tokens)
        if tokens.dim() != 2 or tokens.shape[1] != width or not 1 <= tokens.shape[0] <= self.n_lanes:
            raise NC95VLLMError(f"decode tokens must be [rows <= {self.n_lanes}, {width}], got {tuple(tokens.shape)}")
        rows = int(tokens.shape[0])
        block = _rows(tokens, "tokens", rows, width)
        positions = [p[0] for p in _rows(start_pos, "start_pos", rows)]
        valid = [0] * rows if num_valid is None else _vector(num_valid, "num_valid_drafts", rows)
        self.apply_remap(None if slot_remap is None else _vector(slot_remap, "slot_remap", self.n_lanes))
        live = [r for r in range(rows) if positions[r] >= 0]
        if not live:
            raise NC95VLLMError("a decode with no live row")
        step = DecodeCall(rows, width, spec_mode, block, positions, valid, live)
        if defer:  # the whole step is one trace: it runs when the masks are known
            self.pending = step
            return step
        return self._decode(step, sampling_params, None)

    # -- grammar (N53; the plugin's docs/DEVICE_GRAMMAR_CONTRACT.md, extended to argmax_ids verifies)
    @property
    def device_grammar_enabled(self) -> bool:
        return bool(getattr(self.backend, "grammar", False))

    def enable_device_grammar(self) -> None:
        """Nothing to do: the mask table is allocated and its programs warmed at the serving open, before any trace."""
        self._require_open()

    def sample_deferred_decode(self, payload: Any, sampling_params: Any = None, *, grammar_bitmask: Any = None) -> Any:
        """Run the pending deferred decode under vLLM's masks. Returns what the immediate decode_forward would."""
        self._require_open()
        if payload is None or payload is not self.pending:
            raise NC95VLLMError("not the pending deferred decode (consumed already, or none was submitted)")
        if sampling_params is None:
            raise NC95VLLMError("a deferred decode samples on the device: sampling_params is missing")
        masks = self._masks(grammar_bitmask, payload)
        self.pending = None
        try:
            return self._decode(payload, sampling_params, masks)
        except BaseException as e:
            self.failed = f"{type(e).__name__}: {e}"
            raise

    def _masks(self, grammar_bitmask: Any, call: DecodeCall) -> dict[int, list] | None:
        """mask_rows, once per block: the plugin hands over the same tensor object while no set changes, and never writes
        into one it handed over (its DEVICE_GRAMMAR_CONTRACT, "Reuse"). The reference held here keeps the object alive"""
        if grammar_bitmask is None:
            return None
        key = (call.rows, tuple(call.live), tuple(call.valid))
        if self._last_masks is None or self._last_masks[0] is not grammar_bitmask or self._last_masks[1] != key:
            self._last_masks = (grammar_bitmask, key, mask_rows(grammar_bitmask, call, self.vocab))
        return self._last_masks[2]

    def _decode(self, step: DecodeCall, sampling_params: Any, masks: dict | None) -> Any:
        rows, width, spec_mode, live = step.rows, step.width, step.spec_mode, step.live
        block, positions, valid = step.block, step.positions, step.valid
        self.calls += 1
        call = self.calls
        reqs: dict[int, LaneRequest] = {}
        drafts: dict[int, list[int]] = {}
        row_kind: dict[int, RowSampling] = {}
        for r in live:
            if self.partial is not None and self.partial.slot == r:
                raise NC95VLLMError(f"row {r}: a decode of slot {r}, whose prompt is under way "
                                    f"({self.partial.done} of {len(self.partial.prompt)} tokens)")
            req = self._lane(r)
            if not 0 <= valid[r] <= self.k:
                raise NC95VLLMError(f"row {r}: num_valid_drafts {valid[r]} outside [0, {self.k}]")
            req.sync(block[r][0], positions[r], scheduled=True)
            req.calls += 1
            reqs[r] = req
            drafts[r] = block[r][1 : 1 + valid[r]]
            if sampling_params is None:
                row_kind[r] = RowSampling("vllm_host")
            else:
                if req.seed is None:  # admitted by a host-sampled prefill
                    req.seed = row_seed(sampling_params, r)
                    req.seed = secrets.randbits(63) if req.seed is None else req.seed
                row_kind[r] = row_sampling(sampling_params, r, req.seed, self.vocab)
            if req.mode == "pending":  # N53: only a request vLLM keeps on the device after a host prefill speculates
                req.structured = row_kind[r].speculates
                req.mode = "spec" if req.structured else "plain"
                req.kind, req.params = row_kind[r].kind, row_kind[r].params
            elif req.structured and req.mode == "spec" and row_kind[r].kind == "vllm_host":
                # a host-sampled neighbour: vLLM masks this row's logits itself, so it needs them, not a drawn token. The
                # lane has no queue; from here on it is a plain lane (no drafter rows any more)
                if req.queue:
                    raise NC95VLLMError(f"lane {req.lane}: a structured lane with uncommitted tokens {req.queue}")
                req.mode, req.nxt = "plain", None
                self.counters["structured_demoted"] += 1
            if req.mode == "spec" and row_kind[r].kind not in ("greedy", "device", "vllm_host"):
                raise NC95VLLMError(f"row {r}: a speculating request's row became {row_kind[r].kind}")
            if req.mode == "plain" and drafts[r]:
                raise NC95VLLMError(f"row {r}: {len(drafts[r])} drafts for a plain lane (none was offered)")
        named = {reqs[r].lane for r in live}
        idle = [lane for lane, req in enumerate(self.reqs) if req is not None and lane not in named]
        if idle:
            raise NC95VLLMError(f"lanes {idle} hold running requests this decode does not name")
        self._step_device(live, reqs, drafts, row_kind, call, masks)
        if spec_mode is not None:
            argmax = _padded({r: self._answer(reqs[r], drafts[r], call) for r in live}, rows, width)
            self.counters["verify_calls"] += 1
            return spec_types().VerifyOutput(spec_mode=ACCEPT_MODE, argmax_ids=argmax)
        if sampling_params is not None:
            out = torch.zeros((rows, 1), dtype=torch.int32)
            for r in live:
                out[r, 0] = self._answer(reqs[r], [], call)[0]
            self.counters["ordinary_device_calls"] += 1
            return out
        out = torch.zeros((rows, 1, self.vocab), dtype=torch.float32)
        for r in live:
            req = reqs[r]
            if req.mode == "plain":
                out[r, 0] = req.pending_logits.reshape(-1)[: self.vocab]
                req.pending_logits = None
            else:
                out[r, 0] = one_hot_logits(self._answer(req, [], call)[0], self.vocab)
        self.counters["ordinary_host_calls"] += 1
        return out

    def _answer(self, req: LaneRequest, drafts: Sequence[int], call: int) -> list[int]:
        if req.mode == "plain":
            return [req.toks[-1]]  # the step's own token (one per call; ids only on a device-sampled step)
        return req.answer(drafts, call)

    def _step_device(self, live, reqs, drafts, row_kind, call, masks=None) -> None:
        """Run the device for every row whose answer the queue does not cover (module docstring: lanes)."""
        spec_need = {}
        for r in live:
            req = reqs[r]
            if req.mode == "spec":
                if req.needs_step(drafts[r]):
                    spec_need[r] = True
                else:
                    req.queued_answers += 1
                    self.counters["queue_answers"] += 1
        spec_rows = [r for r in live if reqs[r].mode == "spec"]
        if spec_need and self.packed:
            for r in spec_rows:  # forced ride-along (module docstring: packed)
                if r in spec_need:
                    continue
                q = reqs[r].queue
                if EOS in q or len(q) >= 2 * self.R:
                    self.counters["packed_out_eos" if EOS in q else "packed_out_cap"] += 1
                    continue
                spec_need[r] = True
                self.counters["ride_along"] += 1
            self._pack(sorted(reqs[r].lane for r in spec_need))
        elif spec_need and self.n_lanes > 1 and len(spec_rows) == self.n_lanes:
            for r in spec_rows:  # ride along in the B-lane step while the queue stays short and holds no EOS
                # (vLLM stops there; a step past it would leave the rows the lane's snapshots can roll back to)
                if r not in spec_need and len(reqs[r].queue) < self.R and EOS not in reqs[r].queue:
                    spec_need[r] = True
                    self.counters["ride_along"] += 1
        if spec_need:
            steps, sets = {}, {}
            for r in spec_need:
                req = reqs[r]
                if req.device_pos + self.R > self.max_model_len + HEADROOM:
                    raise NC95VLLMError(f"lane {req.lane}: a step at {req.device_pos} passes the cache "
                                        f"({self.max_model_len + HEADROOM} rows)")
                params = row_kind[r].params if row_kind[r].kind != "vllm_host" else req.params
                steps[req.lane] = (req.toks[-1], req.device_drafts(drafts[r], self.k), req.device_pos,
                                   None if params is None or params.greedy else params)
                if req.structured:  # rows past vLLM's drafts: no set is known, they must not be reached. Without masks
                    # (still thinking: vLLM leaves every token of this step free) that holds for the rows past them too
                    steps[req.lane] = (steps[req.lane][0], (steps[req.lane][1] + [req.toks[-1]] * self.k)[: self.k],
                                       *steps[req.lane][2:])
                    known = [None] * (len(drafts[r]) + 1) if masks is None else masks[r]
                    if masks is not None or len(known) < self.R:
                        sets[req.lane] = known + [GR.UNKNOWN] * (self.R - len(known))
                elif masks is not None and any(m is not None for m in masks[r]):
                    raise NC95VLLMError(f"row {r}: a grammar mask for a request whose prefill sampled on the device (the "
                                        "plugin samples every structured request's prefill on the host, thinking or not)")
            res = self.backend.spec_step(steps, masks=sets) if sets else self.backend.spec_step(steps)
            if any(m is not None and m is not GR.UNKNOWN for rows in sets.values() for m in rows):
                self.counters["masked_steps"] += 1
            self.counters[f"spec_steps_{len(steps)}"] += 1
            for r in spec_need:
                req = reqs[r]
                emitted, nxt = res[req.lane]
                req.verify = (req.device_pos, len(emitted) - 1)  # the step at p verified rows p .. p + a
                req.absorb(emitted, nxt, call)
        for r in live:
            req = reqs[r]
            if req.mode != "plain":
                continue
            if req.queue:
                raise NC95VLLMError(f"lane {req.lane}: a plain lane with uncommitted tokens {req.queue}")
            rk = row_kind[r]
            if rk.kind == "vllm_host":
                req.pending_logits = self.backend.plain_step(req.lane, req.toks[-1], req.device_pos, None)
                req.host_step_open = True
                req.verify = None
                req.device_steps += 1
                self.counters["plain_logits_steps"] += 1
            else:
                mk = None if masks is None else masks[r][0]
                tok = (self.backend.plain_step(req.lane, req.toks[-1], req.device_pos, rk.params) if mk is None else
                       self.backend.plain_step(req.lane, req.toks[-1], req.device_pos, rk.params, mask=mk))
                req.verify = None
                req.absorb([int(tok)], None, call)
                self.counters["plain_id_steps"] += 1

    # -- propose
    def propose_draft_tokens(self, num_drafts: int, committed_tokens: Any, committed_positions: Any,
                             accepted_counts: Any, hidden: Any = None) -> Any:
        types = spec_types()
        if int(num_drafts) != self.k:
            raise NC95VLLMError(f"num_drafts {num_drafts}: the decoders draft {self.k}")
        t = torch.as_tensor(committed_tokens)
        rows = int(t.shape[0])
        block = _rows(t, "committed_tokens", rows)
        positions = _rows(committed_positions, "committed_positions", rows)
        counts = _vector(accepted_counts, "accepted_counts", rows)
        props = {}
        for r in range(rows):
            if positions[r][0] < 0 or r >= self.n_lanes or self.slot_lane[r] is None:
                continue  # a padding row, or a request released since
            req = self.reqs[self.slot_lane[r]]
            if req is None:
                continue
            for j in range(max(0, counts[r])):
                if positions[r][j] >= 0:
                    req.sync(block[r][j], positions[r][j])
            props[r] = req.proposal(self.k)
        ids = _padded(props, rows, self.k)
        offered = torch.tensor([len(props.get(r, ())) for r in range(rows)], dtype=torch.int32)
        return types.DraftOutput(draft_token_ids=ids, num_valid=offered)

    # -- warmup and lifecycle
    def warmup_model_prefill(self, **kwargs: Any) -> None:
        """Nothing to compile: initialize_vllm_model opened the serving set (every program warmed, misses forbidden)."""
        self._require_open()

    def warmup_model_decode(self, **kwargs: Any) -> None:
        self._require_open()

    def release_request(self, slot: int) -> None:
        slot = int(slot)
        if not 0 <= slot < self.n_lanes:
            raise NC95VLLMError(f"slot {slot} outside the {self.n_lanes} lanes")
        if self.partial is not None and self.partial.slot == slot:  # aborted / preempted with its prompt under way
            logger.info("nc95 chunked prefill: slot %d released with its prompt under way (%d of %d tokens)", slot,
                        self.partial.done, len(self.partial.prompt))
            self._abort_partial()
        lane = self.slot_lane[slot]
        if lane is None:
            return
        req = self.reqs[lane]
        self.slot_lane[slot] = None
        self.reqs[lane] = None
        if req is not None:
            self.records[lane] = req.reuse_record()
            self.backend.release(lane, emitted=list(req.toks[: req.input_committed]), raw=list(req.toks),
                                 verify=req.verify, ahead=req.host_step_open, plain=req.mode == "plain",
                                 delivered=list(req.toks[: req.committed]))
            logger.info("nc95 request done: %s", req.summary())

    def _abort_partial(self) -> None:
        pa, self.partial = self.partial, None
        self.counters["prefill_aborted"] += 1
        self.backend.abort_prefill(pa.lane)

    def release_persistent_capture(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.backend.close()

    def _require_open(self) -> None:
        if self.closed:
            raise NC95VLLMError("the model is closed")
        if self.failed is not None:
            raise NC95VLLMError(f"a deferred decode failed after its submit ({self.failed}): the model state is unknown")



# ------------------------------------------------------------------------------------------------ the launcher's view
def write_view(checkpoint: str, root: str) -> str:
    """A directory of symlinks to the checkpoint's files plus the HF config.json (hf_config_dict), keyed by the
    checkpoint path and the config's content; built atomically, reused when present. Returns its path. params.json is
    left out: vLLM's tokenizer loader parses the tokenizer directory's config with format auto, which prefers
    params.json and fails on it (quantization qscheme_act BLOCK); the view is both the model and the tokenizer."""
    import hashlib
    import json
    import tempfile

    checkpoint = os.path.realpath(checkpoint)
    with open(os.path.join(checkpoint, "params.json")) as f:
        config = hf_config_dict(json.load(f))
    text = json.dumps(config, indent=1, sort_keys=True) + "\n"
    gen = json.dumps({"bos_token_id": config["bos_token_id"], "eos_token_id": config["eos_token_id"],
                      **generation_defaults()}, indent=1, sort_keys=True) + "\n"
    own = ("config.json", "params.json", "generation_config.json")
    names = sorted(n for n in os.listdir(checkpoint) if n not in own)
    key = hashlib.sha256("\n".join([checkpoint, text, gen, *names]).encode()).hexdigest()[:16]
    view = os.path.join(root, f"{os.path.basename(checkpoint)}-{key}")
    if os.path.exists(os.path.join(view, "config.json")):
        return view
    os.makedirs(root, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=root, prefix=".view.")
    for n in names:
        os.symlink(os.path.join(checkpoint, n), os.path.join(tmp, n))
    with open(os.path.join(tmp, "config.json"), "w") as f:
        f.write(text)
    with open(os.path.join(tmp, "generation_config.json"), "w") as f:
        f.write(gen)
    os.chmod(tmp, 0o755)
    try:
        os.rename(tmp, view)
    except OSError:  # another launcher won the race
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    return view


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 4 and sys.argv[1] == "view":
        print(write_view(sys.argv[2], sys.argv[3]))
    elif len(sys.argv) == 2 and sys.argv[1] == "defaults":
        print(" ".join(f"{k} {v}" for k, v in generation_defaults().items()))
    elif len(sys.argv) == 2 and sys.argv[1] == "cache-launch":
        c = cache_launch()
        print(c["cqs"], "-" if c["pinned"] is None else c["pinned"])
    elif len(sys.argv) in (2, 3) and sys.argv[1] == "host-memory":
        h = host_memory(meminfo=sys.argv[2] if len(sys.argv) == 3 else "/proc/meminfo")
        print("ok" if h["ok"] else "short", host_memory_line(h))
    else:
        raise SystemExit("usage: nc95_vllm_core.py view CHECKPOINT ROOT | defaults | cache-launch | host-memory [MEMINFO]")
