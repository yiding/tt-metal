# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""M4 W15: batched decode under vLLM (``--max-num-seqs B``, B in 2..4, MTP off) on the plain lanes (W14a).

``Qwen38ForCausalLM.initialize_vllm_model`` builds :class:`Qwen38BatchForCausalLM` for a launch with
``--max-num-seqs`` above 1 and no speculative config, on the chain opened with ``Qwen38ChainLanes(B)``
(``tools/qwen38_chain_lanes.py``: B flat per-lane caches, the lane pager and the import pager, one segmented lane
trace per GDN ring residue). ``--max-num-seqs 1`` builds the one-sequence class exactly as before (no lanes).

The plugin never mixes prefill and decode in one step, and it hands the adapter its slot bookkeeping:

* **prefill**: each row (vLLM may prefill several requests in one step) runs on the chain's single stream exactly as
  the one-sequence adapter runs it (``Qwen38VLLMSequence.prefill``: the reuse rule, the chunk / streamed prefill,
  the device sampler's policy and first draw), its first token comes from the chain, and the chain's state is then
  imported into a free lane (the import pager evicts the generic state into a host slot, the lane pager re-admits
  it). ``empty_slots[r]`` names the vLLM state slot of row r; the slot -> lane map records the lane.
* **decode**: ``slot_remap`` (row i reads slot ``remap[i]``) is applied to the slot -> lane map, once, on the decode
  that carries it; ``note_state_slots_moved`` (the same permutation, told after the plugin committed it) is checked
  against it and changes nothing. Row i then decodes in lane ``slot_lane[i]``. One lane replay serves every row;
  inactive rows (``start_pos`` -1) and idle lanes ride along (their outputs are not read).
* **sampling**: the plugin samples a step on the device only when every row can be (``check_perform_device_sampling``
  is batch-wide). Device steps: a greedy row is the lane's device argmax (the token row), a sampled row is the
  single-stream device sampler's arithmetic (``device_sampler_reference``) on the lane's candidate row with the
  request's own uniform stream (one draw per step, continuing the draw the prefill's TAIL took). Host steps: the B rows'
  full-vocabulary logits (an eager gather, padding rows at ``-inf``) go to vLLM's sampler.
* **release**: ``release_request(slot)`` frees the slot's lane (nothing runs).

**The GDN ring residue.** The plain lane traces bind one conv ring phase for every lane (W14a's residue rule: all
lanes share ``P mod 4``). A request admitted next to running lanes generally has another residue, and vLLM cannot wait
for it (every scheduled row decodes every step). The import therefore converts the phase instead: the host image's
conv ring slots are rotated so that the lane's next token lands in the ring slot the current trace writes
(:func:`conv_ring_order`). The FIR taps read slots relative to the phase, so the lane computes exactly what it would at
its own phase. Nothing else in the lane body depends on the residue: positions, the QSA index blocks and the KV slab
writes are per lane and position-driven. The position row is then written with mixed residues
(:meth:`Qwen38LaneDevice.write_positions`; the residue check of ``reset`` does not apply).

**The paged pool (M4 W14b).** Under QWEN38_QSA_PAGED (default on; TP1 / TP2) the lanes have no KV of their own: their
QSA caches are the chain's pools (vLLM's KV pool, sized ``max_model_len x max_num_seqs``, capped at TP2 by D2's 384k
or by the second model's own cap), read
through the lanes' page table whose row u is lane u's request's vLLM block ids.  A prefill runs on the chain with the
row's block ids (the chain's table), so the admission is the lane's table row plus the device copy of the fixed-size
state (no host round trip, no KV copy).  Each decode syncs every live lane's row from vLLM's block table (a request's
table grows as it decodes; only a changed table is uploaded); a released lane's row returns to the null block.  The
chain's prefix reuse reads the blocks its last prefill wrote, which vLLM may hand to another request once that
request is released: a prefill reuses the chain's prefix only while those blocks still hold it (:attr:`chain_blocks`).

**A lone request on the chain (M4 D3).** On the paged lanes a request that decodes alone runs the chain's own 1-row
decode trace instead of the B-row lane step (~27.9 vs ~34.3 ms per step at TP2): the lanes compute a lane's row exactly
as its 1-row step would (W14a / W15), so the move is bitwise.  A request prefilled while no other request decodes stays
on the chain (its lane is only reserved); a request left alone in its lane (the other finished) moves onto the chain
(``Qwen38ChainLanes.export_paged``: the inverse of the admission's device copy, its ring moved to the chain's phase, the
chain's table and position set; the session's committed ids and PLE context follow it).  Before the chain prefills
(a new prompt, or the next chunk of an interleaved one) or a step serves several rows, the request goes back to its
lane (the admission's import).  The request's sampler state moves with it: the device policy is written to the chain's
sampler, and the same uniform stream draws one value per device-sampled step on either side.  Not while a prompt is
under way on the chain (W18's chunks): the lone request then stays in its lane.  The flat lanes keep every request in
its lane (their KV would have to move).

Refused for B > 1 (at the frontend through :func:`install_request_guard`, and again at prefill): presence and
frequency penalties, images, and a device-routed sampled row the device sampler cannot serve (temperature above its
table). ``--max-num-seqs`` above 1 together with vLLM's ``mtp`` method builds the MTP lanes' class instead (W20,
``qwen38_vllm_mtp_batch``), which serves images (D22).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

import torch

from models.demos.blackhole.qwen38_flash_next import vision_splice
from models.demos.blackhole.qwen38_flash_next.chat import TOKENIZER_SIZE, VOCAB_SIZE
from models.demos.blackhole.qwen38_flash_next.mrope import IMAGE_TOKEN_ID, VIDEO_TOKEN_ID
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_sampling as sampling_step
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatChainError
from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm import (
    ARCHITECTURE,
    Qwen38ForCausalLM,
    Qwen38VLLMError,
    Qwen38VLLMSamplingRow,
    Qwen38StepTiming,
    intermediate_output,
    interleaved_sequence,
    request_block_ids,
    sampling_request,
    sync_output_start,
)
from models.demos.blackhole.qwen38_flash_next.ttnn.embedding import SAMPLING_CANDIDATE_ROW_SHAPE
from models.demos.blackhole.qwen38_flash_next.ttnn.sampling import (
    Qwen38CandidateFallback,
    Qwen38CandidateRow,
    sample_candidates,
    sample_full_vocabulary,
)
from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vllm_prefix as vllm_prefix
from models.demos.blackhole.qwen38_flash_next.ttnn.device_sampler import (
    Qwen38DeviceSamplerPolicy,
    candidate_row_lanes,
    device_sampler_reference,
)

logger = logging.getLogger("vllm.qwen38_flash_next")

MAX_BATCH = 4  # D7: B=2 first, the code flexible to B=4 (the plain lanes and gdn_rows_scan's lanes form cap at 4)
RING = 4  # the GDN conv ring (gdn.CONV_KERNEL_SIZE): one lane trace per residue
# An idle lane's position keeps advancing with every replay; it is parked back at 0 before it can run off its slab.
IDLE_POSITION_MARGIN = 64
BATCH_PENALTIES = ("presence_penalty", "frequency_penalty")
# -- launch and admission rules ----------------------------------------------------------------------------------------


def require_batch(max_batch_size: int, tt_data_parallel: int, speculative: bool) -> None:
    """The launch shapes this port serves: one sequence (any launch), or B in 2..MAX_BATCH lanes: the plain lanes
    with MTP off (W15), the MTP lanes with vLLM's ``mtp`` method (W20, ``qwen38_vllm_mtp_batch``)."""

    if tt_data_parallel != 1:
        raise Qwen38VLLMError(f"Qwen3.8 runs without data parallelism (tt_data_parallel 1), got {tt_data_parallel}")
    if speculative and type(max_batch_size) is int and max_batch_size > 1:
        from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vllm_mtp import MTP_LANES_TP, mtp_lanes_served

        if not mtp_lanes_served():
            raise Qwen38VLLMError(
                f"speculative decoding at --max-num-seqs {max_batch_size} (the MTP lanes) is served at TP {MTP_LANES_TP} "
                "only: use --max-num-seqs 1 with MTP"
            )
    if isinstance(max_batch_size, bool) or type(max_batch_size) is not int or not 1 <= max_batch_size <= MAX_BATCH:
        lanes = "the MTP lanes" if speculative else "the plain lanes"
        raise Qwen38VLLMError(f"--max-num-seqs must be in [1, {MAX_BATCH}] ({lanes}), got {max_batch_size!r}")


def interleaved_rows(tokens: torch.Tensor, kwargs: dict[str, Any], ends: Sequence[int]) -> list[list[int]] | None:
    """Each row's whole sequence when the step's prefill runs interleaved (M4 W18, ``qwen38_vllm.interleaved_sequence``:
    the plugin passed ``sequence_lens`` and the step carries no state blocks), else None."""

    sequence_lens = kwargs.get("sequence_lens")
    if sequence_lens is None or kwargs.get("mamba_state") is not None:
        return None
    return [interleaved_sequence(tokens, sequence_lens, row, end) for row, end in enumerate(ends)]


def batch_request_refusal(params: Any, *, has_images: bool = False) -> str | None:
    """Why a request cannot join a batched (``--max-num-seqs`` > 1) launch, or None."""

    active = [name for name in BATCH_PENALTIES if float(getattr(params, name, 0.0) or 0.0) != 0.0]
    if active and not sampling_step.device_penalties_from_env():  # D28: served under QWEN38_DEVICE_PENALTIES
        return (
            f"{', '.join(f'{name}={float(getattr(params, name))!r}' for name in active)} is not served with "
            "--max-num-seqs > 1 on Qwen3.8 (batched decode lanes): send it without the presence / frequency penalty, "
            "or use a --max-num-seqs 1 server"
        )
    if has_images:
        return (
            "image input is not served with --max-num-seqs > 1 on Qwen3.8 without MTP (the plain batched decode lanes "
            "carry no rotary shift): use a --max-num-seqs 1 server, or the MTP lanes launch (--speculative-config "
            "mtp), for image prompts"
        )
    return None


def prompt_pads_refusal(processed_inputs: Any) -> str | None:
    """SO1: why a prompt's image pads are not its images' (None: they are, or it has none). The chat template's text is
    tokenized with its special tokens, so a user text that quotes ``<|image_pad|>`` (source code about this model
    family) puts a pad without an image in the prompt. The prefill refuses that (``qwen38_vllm_vision.vision_inputs``),
    and an exception there stops the engine for every client."""

    prompt = processed_inputs or {}
    ids = prompt.get("prompt_token_ids") or ()
    if IMAGE_TOKEN_ID not in ids and VIDEO_TOKEN_ID not in ids:
        return None
    images = (prompt.get("mm_placeholders") or {}).get("image") or ()
    if VIDEO_TOKEN_ID not in ids and len(vision_splice.image_spans(ids)) == len(images):
        return None
    return (
        "the prompt's text contains the special token <|image_pad|> or <|video_pad|> outside an attached image, which "
        "this server cannot tell from an image's place: remove it or split it (for example '<|image_ pad|>')"
    )


def frontend_request_refusal(config: Any, processed_inputs: Any, params: Any) -> str | None:
    """The frontend guard's decision for one request on the launch ``config`` (None: served). Every launch of this
    architecture refuses a prompt with stray image pads (:func:`prompt_pads_refusal`). Beyond that only one with
    ``max_num_seqs`` > 1 refuses anything: penalties; images on the plain lanes (MTP off), which carry no rotary shift
    (D22: the MTP lanes serve images, each lane carrying its prompt's shift); with MTP, the controls
    :func:`speculative_batch_request_refusal` names."""

    why = prompt_pads_refusal(processed_inputs) if launch_is_served_here(config) else None
    if why is not None:
        return why
    if not launch_is_batched(config):
        return None
    if not hasattr(params, "presence_penalty"):  # pooling params: not served by this model anyway
        return None
    speculative = launch_speculates(config)
    has_images = bool((processed_inputs or {}).get("mm_placeholders")) and not speculative
    why = batch_request_refusal(params, has_images=has_images)
    if why is None and speculative:
        why = speculative_batch_request_refusal(params)
    return why


def install_request_guard() -> bool:
    """Refuse :func:`batch_request_refusal`'s requests in the frontend (a 400 to that client), before they reach the
    engine, where a refusal would stop the engine. The plugin has no model-level request check, so this wraps its
    platform's ``validate_request`` (the plugin is not changed; the clean fix is a model hook there). Only a launch of
    this architecture is affected (:func:`frontend_request_refusal`). True when the guard is (already) installed."""

    try:
        import vllm_tt_plugin.platform as platform_module
    except Exception:  # no vLLM / plugin (the no-device suites), or an import order this process does not allow
        return False
    platform = getattr(platform_module, "TTPlatform", None)
    if platform is None:
        return False
    original = platform.__dict__.get("validate_request")
    if original is None:
        return False
    if getattr(original, "_qwen38_batch_guard", False):
        return True
    inner = original.__func__ if isinstance(original, classmethod) else original

    def validate_request(cls, processed_inputs, params):
        inner(cls, processed_inputs, params)
        config = None
        context = getattr(platform_module, "_tt_request_vllm_config", None)
        if context is not None:
            config = context.get()
        if config is None:
            resolve = getattr(cls, "_resolve_tt_admission_handle", None)
            config = resolve() if callable(resolve) else None
        why = frontend_request_refusal(config, processed_inputs, params)
        if why is not None:
            from vllm.exceptions import VLLMValidationError

            raise VLLMValidationError(why)

    wrapped = classmethod(validate_request)
    validate_request._qwen38_batch_guard = True  # type: ignore[attr-defined]
    wrapped._qwen38_batch_guard = True  # type: ignore[attr-defined]
    platform.validate_request = wrapped
    return True


def launch_speculates(config: Any) -> bool:
    """A launch with a speculative config (the MTP lanes at ``max_num_seqs`` > 1)."""

    return getattr(config, "speculative_config", None) is not None


def speculative_batch_request_refusal(params: Any) -> str | None:
    """The controls the MTP lanes do not serve, or None. Their plan offers vLLM's ``logits`` accept mode (M4 W35), so
    the plugin admits token filters as well as grammars. Grammars are served (SO1): vLLM offers a lane the
    grammar-valid prefix of its drafts and masks each verify column with the grammar's state there. The token filters
    are not validated on the lanes and stay refused."""

    controls = []
    if getattr(params, "bad_words", None):
        controls.append("bad_words")
    if getattr(params, "allowed_token_ids", None):
        controls.append("allowed_token_ids")
    if getattr(params, "min_tokens", 0):
        controls.append(f"min_tokens={params.min_tokens!r}")
    if not controls:
        return None
    return (
        f"{controls} are not served with MTP speculative decoding and --max-num-seqs > 1 on Qwen3.8 (the MTP lanes): "
        "send the request without them, or use a server without the speculative config"
    )


def launch_is_batched(config: Any) -> bool:
    """A vLLM config of this architecture with ``max_num_seqs`` > 1."""

    if config is None:
        return False
    seqs = int(getattr(getattr(config, "scheduler_config", None), "max_num_seqs", 1) or 1)
    return seqs > 1 and launch_is_served_here(config)


def launch_is_served_here(config: Any) -> bool:
    """A vLLM config of this architecture (an undeclared one counts, as before)."""

    if config is None:
        return False
    architectures = getattr(getattr(config, "model_config", None), "architectures", None) or ()
    hf_config = getattr(getattr(config, "model_config", None), "hf_config", None)
    architectures = list(architectures) + list(getattr(hf_config, "architectures", None) or ())
    return not architectures or any(ARCHITECTURE in str(name) for name in architectures)


# -- the GDN ring phase conversion ---------------------------------------------------------------------------------------


def conv_ring_order(layers: int, from_phase: int, to_phase: int) -> list[int]:
    """The conv pack's row order (``Qwen38LaneLayout.conv``: layer-major, ring slot minor) that moves a state whose
    next token writes slot ``from_phase`` to one whose next token writes ``to_phase``: new row ``l*4 + (to + k) % 4``
    takes old row ``l*4 + (from + k) % 4``. FIR tap ``i`` reads slot ``(phase + 1 + i) % 4`` (gdn.py), so every tap
    reads the same history after the move."""

    for name, value in (("from_phase", from_phase), ("to_phase", to_phase)):
        if isinstance(value, bool) or type(value) is not int or not 0 <= value < RING:
            raise ValueError(f"{name} must be an int in [0, {RING}), got {value!r}")
    if isinstance(layers, bool) or type(layers) is not int or layers < 1:
        raise ValueError(f"layers must be a positive int, got {layers!r}")
    order = [0] * (layers * RING)
    for layer in range(layers):
        for k in range(RING):
            order[layer * RING + (to_phase + k) % RING] = layer * RING + (from_phase + k) % RING
    return order


def rotate_conv_ring(slot: Any, family: Any, mesh: Any, from_phase: int, to_phase: int) -> None:
    """The host slot's conv pack (``family``: ``[1, layers*4, 1, W]`` ROW_MAJOR bf16, sharded on dim 3) re-ordered by
    :func:`conv_ring_order`; the slot's tensor is replaced (a bitwise bf16 round trip through torch)."""

    import ttnn

    if from_phase == to_phase:
        return
    (host,) = slot.tensors["conv"]
    shards = [ttnn.to_torch(tensor) for tensor in ttnn.get_device_tensors(host)]
    rows = int(shards[0].shape[1])
    if rows % RING:
        raise RuntimeError(f"conv pack of {rows} rows is not whole rings")
    order = torch.tensor(conv_ring_order(rows // RING, from_phase, to_phase), dtype=torch.long)
    rotated = [shard.index_select(1, order) for shard in shards]
    if family.shard_dim is None:
        full = rotated[0]
    else:
        full = torch.cat(rotated, dim=family.shard_dim)
    slot.tensors["conv"] = (
        ttnn.from_torch(full, dtype=family.dtype, layout=family.layout, mesh_mapper=family.mapper(mesh)),
    )


# -- the lanes' device side ----------------------------------------------------------------------------------------------


def image_input_present(value: Any) -> bool:
    """Whether a prefill's multimodal kwarg carries an image: the plugin passes the keys on text prompts too, as None
    or per-row lists of None."""

    if value is None:
        return False
    if isinstance(value, (list, tuple)):
        return any(image_input_present(item) for item in value)
    if isinstance(value, torch.Tensor):
        return value.numel() > 0
    return True


def vllm_chain_lanes(lanes: int) -> Any:
    """``Qwen38ChainLanes(lanes, host_slots=0)`` whose eager warm also runs the B-row full-logits gather once (the
    host-sampling steps' read): the chain forbids program-cache misses after its captures, so the gather's program
    must compile in the warm, before them.  No parked images: the flat lanes keep the one host slot of their import,
    the paged lanes (M4 W14b) import on the device and allocate no pager."""

    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_lanes import Qwen38ChainLanes

    class Qwen38VLLMChainLanes(Qwen38ChainLanes):
        _warm_gather = None

        def warm(self, chain) -> None:
            sampling = getattr(chain, "sampling", None)
            self._warm_gather = None if sampling is None else sampling.read_full_logits_rows
            try:
                super().warm(chain)
            finally:
                self._warm_gather = None

        def _epilogue(self, output):
            result = super()._epilogue(output)
            gather, self._warm_gather = self._warm_gather, None
            if gather is not None:
                gather(output.logits)
            return result

    return Qwen38VLLMChainLanes(lanes, host_slots=0)


class Qwen38LaneDevice:
    """The device operations of the vLLM lanes, on the chain open's ``Qwen38ChainLanes`` extension (its state, pagers,
    host pool, candidate rows and the four captured lane traces). The no-device tests replace this class."""

    def __init__(self, ext: Any) -> None:
        self.ext = ext

    @property
    def lanes(self) -> int:
        return int(self.ext.lanes)

    @property
    def allocated_context(self) -> int:
        return int(self.ext.lane_layout.allocated_context)

    @property
    def paged(self) -> bool:
        return bool(getattr(self.ext, "paged", False))

    @property
    def paging(self) -> Any:
        return self.ext.state.page_table.paging if self.paged else None

    def set_lane_blocks(self, lane: int, block_ids: Sequence[int]) -> bool:
        """Paged: lane ``lane``'s table row in the host mirror (uploaded by :meth:`flush_blocks`)."""

        return self.ext.state.page_table.set_row(lane, block_ids)

    def flush_blocks(self) -> bool:
        """Paged: the lanes' table to the device when a row changed (between replays)."""

        return self.ext.state.page_table.flush() if self.paged else False

    def import_from_chain(
        self, lane: int, chain_phase: int, ring: int, block_ids: Sequence[int] | None = None
    ) -> dict[str, float]:
        """The chain's generic state into lane ``lane`` with its conv ring moved from ``chain_phase`` to ``ring``.
        Paged: ``block_ids`` (the request's, the chain's table) become the lane's row and the fixed-size state moves on
        the device; flat: through the host slot."""

        import ttnn

        ext = self.ext
        if self.paged:
            if block_ids is None:
                block_ids = ext.model.paged_chain.page_table.block_ids
            moved = ext.import_paged(lane, block_ids, from_phase=chain_phase, to_phase=ring)
            return {key: round(value, 3) for key, value in moved.items()}
        slot = ext.pool.slots[0]
        started = time.perf_counter()
        evicted = ext.import_pager.evict(0, slot)
        rotated_ms = 0.0
        if chain_phase != ring:
            begun = time.perf_counter()
            family = next(family for family in ext.pool.families if family.name == "conv")
            rotate_conv_ring(slot, family, ext.mesh, chain_phase, ring)
            rotated_ms = (time.perf_counter() - begun) * 1e3
        admitted = ext.lane_pager.readmit(slot, lane)
        ttnn.synchronize_device(ext.mesh)
        return {
            "evict_ms": round(evicted.total_ms, 3),
            "rotate_ms": round(rotated_ms, 3),
            "readmit_ms": round(admitted.total_ms, 3),
            "wall_ms": round((time.perf_counter() - started) * 1e3, 3),
        }

    def export_to_chain(self, lane: int, lane_phase: int, position: int, block_ids: Sequence[int]) -> dict[str, float]:
        """M4 D3, paged only: lane ``lane``'s fixed-size state into the chain's generic state at ``position`` (its ring
        moved from ``lane_phase`` to ``position mod 4``), the chain's table = ``block_ids``: the chain's 1-row decode
        continues the request (``Qwen38ChainLanes.export_paged``)."""

        moved = self.ext.export_paged(lane, block_ids, lane_phase=lane_phase, position=position)
        return {key: round(value, 3) for key, value in moved.items()}

    def write_positions(self, positions: Sequence[int]) -> None:
        """The whole position row from the host (lanes may hold different residues: the phase was converted at
        import; ``Qwen38TTNNDevicePositionRow.reset`` would refuse them). Idle tail lanes 0, no rotary shift."""

        row = self.ext.state.position
        width = len(row.positions)
        values = [int(value) for value in positions]
        row.positions = values + [0] * (width - len(values))
        row.shifts = [0] * width
        row._write_mirror()

    def write_inputs(self, tokens: Sequence[int], contexts: Sequence[Any]) -> list[Any]:
        """The token row and the PLE rows (lane u's token under its n-gram context); returns the next contexts."""

        model, state = self.ext.model, self.ext.state
        model.write_lane_tokens(state, list(tokens))
        return list(model.write_lane_ple_rows(state, list(tokens), list(contexts)))

    def replay(self, ring: int, *, candidates: bool = True) -> None:
        """One lane step; ``candidates`` False (no sampled lane) skips the candidate row's segment (D5)."""

        from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_lanes import Qwen38ChainLanesError

        try:
            self.ext.replay(ring, candidates=candidates)
        except Qwen38ChainLanesError as error:
            raise Qwen38ChatChainError(str(error)) from error

    def read_tokens(self) -> list[int]:
        import ttnn

        row = ttnn.to_torch(ttnn.get_device_tensors(self.ext.state.token_row)[0]).reshape(-1)
        return [int(value) for value in row[: self.lanes].tolist()]

    def read_candidate_rows(self) -> torch.Tensor:
        import ttnn

        return ttnn.to_torch(ttnn.get_device_tensors(self.ext.candidate_rows)[0]).reshape(self.lanes, -1)

    def read_logits(self, ring: int) -> torch.Tensor:
        """The replayed trace's B rows of logits, gathered eagerly: fp32 ``[B, VOCAB]``."""

        logits = self.ext.captures[ring].output.logits
        rows = self.ext.chain.sampling.read_full_logits_rows(logits)
        return rows[: self.lanes].reshape(self.lanes, -1)


# -- the host side -------------------------------------------------------------------------------------------------------


@dataclass
class Qwen38LaneOwner:
    """The request decoding in a lane: its vLLM slot, the position of the token it consumes next, its PLE n-gram
    context, its device-sampling request (uniform stream and policy, or None) and the tokens it consumed."""

    slot: int
    position: int
    ple_context: Any
    request: Any = None
    policy: Any = None
    emitted: set = field(default_factory=set)
    prompt_tokens: int = 0
    admission: dict = field(default_factory=dict)
    timing: Qwen38StepTiming = field(default_factory=Qwen38StepTiming)
    steps: int = 0
    block_ids: tuple = ()  # paged lanes: the request's vLLM block ids (its lane's table row)
    # M4 D3: the request decodes on the chain's 1-row trace (its state is the chain's, its lane only reserved), and
    # every token it consumed (the prompt, then each decode's input): the chain's host mirror when it moves there
    on_chain: bool = False
    tokens: list = field(default_factory=list)
    moves: int = 0  # lane <-> chain moves


@dataclass
class Qwen38LaneStep:
    """What one replay produced: the lanes it served and the ring it bound (the logits are read only on demand)."""

    ring: int
    tokens: list[int] | None = None
    candidates: torch.Tensor | None = None


class Qwen38VLLMLanes:
    """The vLLM slot -> lane bookkeeping and the step loop over :class:`Qwen38LaneDevice`.

    ``ring`` is the GDN ring residue the next replay binds (it advances by one per replay); ``positions`` is the host
    mirror of the device position row (every lane, idle ones too: the trace advances them all)."""

    def __init__(self, device: Any, *, clock: Any = time.perf_counter) -> None:
        self.device = device
        self.lanes = int(device.lanes)
        self.clock = clock
        self.owners: list[Qwen38LaneOwner | None] = [None] * self.lanes
        self.slot_lane: list[int | None] = [None] * self.lanes
        self.ring = 0
        self.positions = [0] * self.lanes
        self.positions_dirty = True
        self.last_moves: dict[int, int] | None = None
        self.failed = False
        self.replays = 0

    # -- slots

    def lane_of(self, slot: int) -> int | None:
        if not 0 <= slot < self.lanes:
            raise Qwen38VLLMError(f"vLLM slot {slot} outside the {self.lanes} lanes")
        return self.slot_lane[slot]

    def active_lanes(self) -> list[int]:
        return [lane for lane, owner in enumerate(self.owners) if owner is not None]

    def free_lane(self) -> int:
        for lane, owner in enumerate(self.owners):
            if owner is None:
                return lane
        raise Qwen38VLLMError(f"no free lane: owners {[o.slot if o else None for o in self.owners]}")

    def apply_remap(self, remap: Sequence[int] | None) -> dict[int, int]:
        """``remap[i] = j``: slot i takes slot j's state (an absolute permutation of every slot, applied once).
        Returns the moves ``{old: new}`` the plugin will name in ``note_state_slots_moved``."""

        if remap is None:
            self.last_moves = {}
            return {}
        remap = [int(value) for value in remap]
        if sorted(remap) != list(range(self.lanes)):
            raise Qwen38VLLMError(f"slot_remap must be a permutation of the {self.lanes} slots, got {remap}")
        moves = {old: new for new, old in enumerate(remap) if old != new}
        self.slot_lane = [self.slot_lane[old] for old in remap]
        for slot, lane in enumerate(self.slot_lane):
            if lane is not None:
                self.owners[lane].slot = slot
        self.last_moves = moves
        return moves

    def check_moves(self, moves: dict[int, int]) -> None:
        """``note_state_slots_moved``: the plugin's committed permutation must be the one the last decode applied
        (applied there, so nothing moves here: applying it twice would be wrong)."""

        moves = {int(old): int(new) for old, new in dict(moves).items()}
        if self.last_moves is None or moves != self.last_moves:
            raise Qwen38VLLMError(
                f"note_state_slots_moved {moves} is not the permutation the last decode applied ({self.last_moves})"
            )
        self.last_moves = None

    # -- admission and release

    def lane_resident(self) -> list[int]:
        """The active lanes whose state is in the lanes (not on the chain): the ones a replay serves."""

        return [lane for lane, owner in enumerate(self.owners) if owner is not None and not owner.on_chain]

    def on_chain(self) -> Qwen38LaneOwner | None:
        """The owner decoding on the chain's 1-row trace (M4 D3), or None."""

        return next((owner for owner in self.owners if owner is not None and owner.on_chain), None)

    def admit(
        self,
        slot: int,
        sequence: Any,
        *,
        request: Any = None,
        policy: Any = None,
        block_ids: Sequence[int] | None = None,
        on_chain: bool = False,
    ) -> Qwen38LaneOwner:
        """The chain's state after ``sequence``'s prefill into a free lane for vLLM slot ``slot`` (paged: the request's
        ``block_ids``, default the chain's, become the lane's table row).  ``on_chain`` (M4 D3): the lane is only
        reserved, nothing moves: the request goes on decoding on the chain (:meth:`to_lane` imports it later)."""

        if self.lane_of(slot) is not None:
            raise Qwen38VLLMError(f"slot {slot} already decodes in lane {self.slot_lane[slot]}")
        if on_chain and self.on_chain() is not None:
            raise Qwen38VLLMError("the chain already decodes a request")
        lane = self.free_lane()
        session = sequence.session
        position = len(session.committed)
        chain_phase = position % RING
        paged = bool(getattr(self.device, "paged", False))
        if paged and block_ids is None:
            block_ids = sequence.chain.built_target.model.paged_chain.page_table.block_ids
        started = self.clock()
        if on_chain:
            moved = {}
        else:
            if not self.lane_resident():
                self.ring = chain_phase  # no running lane: the ring follows the newcomer, no conversion
            moved = self._import(lane, chain_phase, block_ids if paged else None)
        owner = Qwen38LaneOwner(
            slot=slot,
            position=position,
            ple_context=session.ple_context,
            request=request,
            policy=policy,
            emitted=set(),
            prompt_tokens=position,
            admission=dict(moved, lane=lane, position=position, chain_phase=chain_phase, ring=self.ring),
            block_ids=tuple(int(b) for b in block_ids) if paged else (),
            on_chain=on_chain,
            tokens=list(session.committed),
        )
        if on_chain:
            owner.admission["ring"] = None
        owner.admission["admit_s"] = round(self.clock() - started, 4)
        self.owners[lane] = owner
        self.slot_lane[slot] = lane
        if not on_chain:
            self.positions[lane] = position
            self.positions_dirty = True
        return owner

    def _import(self, lane: int, chain_phase: int, block_ids: Sequence[int] | None) -> dict:
        try:
            if block_ids is not None:
                return self.device.import_from_chain(lane, chain_phase, self.ring, block_ids=block_ids)
            return self.device.import_from_chain(lane, chain_phase, self.ring)
        except BaseException:
            self.failed = True
            raise

    def to_lane(self, owner: Qwen38LaneOwner, session: Any) -> dict:
        """M4 D3: the on-chain request into its reserved lane (the chain's state after ``session.committed``, its ring
        converted to the lanes' as at an admission); its host record follows the chain's."""

        if not owner.on_chain:
            raise Qwen38VLLMError("to_lane: the request is not on the chain")
        lane = self.owners.index(owner)
        position = len(session.committed)
        if position != owner.position:
            self.failed = True
            raise Qwen38ChatChainError(f"the chain is at {position}, its request at {owner.position}")
        chain_phase = position % RING
        if not self.lane_resident():
            self.ring = chain_phase
        moved = self._import(lane, chain_phase, owner.block_ids if getattr(self.device, "paged", False) else None)
        owner.on_chain = False
        owner.ple_context = session.ple_context
        owner.tokens = list(session.committed)
        owner.moves += 1
        self.positions[lane] = position
        self.positions_dirty = True
        return moved

    def to_chain(self, owner: Qwen38LaneOwner) -> dict:
        """M4 D3 (paged): the lane-resident request onto the chain (its lane stays reserved): the device copy of its
        fixed-size state into the chain's, the chain's table and position."""

        if owner.on_chain:
            raise Qwen38VLLMError("to_chain: the request is on the chain already")
        if self.on_chain() is not None:
            raise Qwen38VLLMError("to_chain: the chain already decodes a request")
        lane = self.owners.index(owner)
        try:
            moved = self.device.export_to_chain(lane, self.ring, owner.position, owner.block_ids)
        except BaseException:
            self.failed = True
            raise
        owner.on_chain = True
        owner.moves += 1
        return moved

    def release(self, slot: int) -> Qwen38LaneOwner | None:
        lane = self.lane_of(slot)
        if lane is None:
            return None
        owner = self.owners[lane]
        self.owners[lane] = None
        self.slot_lane[slot] = None
        self.positions[lane] = 0  # parked: its slab rows are never read again
        self.positions_dirty = True
        if getattr(self.device, "paged", False):
            # its blocks go back to vLLM: the idle lane reads and writes the null block from the next replay on
            self.device.set_lane_blocks(lane, ())
        return owner

    def sync_blocks(self, lane: int, block_ids: Sequence[int]) -> bool:
        """Paged: a decoding lane's row from vLLM's block table (it grows as the request decodes); the blocks below
        the lane's position must not move.  Returns whether the row changed (uploaded before the next replay)."""

        owner = self.owners[lane]
        ids = tuple(int(b) for b in block_ids)
        paging = self.device.paging
        held = owner.block_ids
        common = min(len(held), len(ids), -(-owner.position // paging.page_size))
        if ids[:common] != held[:common]:
            self.failed = True
            raise Qwen38ChatChainError(f"vLLM moved lane {lane}'s blocks: {list(held[:common])} -> {list(ids[:common])}")
        if -(-(owner.position + 1) // paging.page_size) > len(ids):
            self.failed = True
            raise Qwen38ChatChainError(f"lane {lane} at position {owner.position} has {len(ids)} blocks of {paging.page_size}")
        owner.block_ids = ids
        return self.device.set_lane_blocks(lane, ids)

    # -- the step

    def step(self, consumed: dict[int, int], *, sampled_lanes: Sequence[int] = (), greedy_lanes: Sequence[int] = ()):
        """One replay: lane u consumes ``consumed[u]`` (every active lane must be named) at its position. Reads the
        token row when ``greedy_lanes`` asks and the candidate rows when ``sampled_lanes`` does."""

        if self.failed:
            raise Qwen38ChatChainError("a lane step failed earlier: the batched lanes are not usable")
        if self.on_chain() is not None:
            raise Qwen38VLLMError("a lane step while a request decodes on the chain (move it to its lane first)")
        active = self.active_lanes()
        if sorted(consumed) != active:
            raise Qwen38VLLMError(f"the step names lanes {sorted(consumed)}, the active lanes are {active}")
        limit = self.device.allocated_context
        for lane in range(self.lanes):
            if self.owners[lane] is None and self.positions[lane] >= limit - IDLE_POSITION_MARGIN:
                self.positions[lane] = 0
                self.positions_dirty = True
        tokens, contexts = [], []
        for lane in range(self.lanes):
            owner = self.owners[lane]
            if owner is None:
                tokens.append(0)
                contexts.append(None)
            else:
                token = int(consumed[lane])
                if not 0 <= token < TOKENIZER_SIZE:
                    raise Qwen38VLLMError(f"decode token must be in [0, {TOKENIZER_SIZE}), got {token}")
                if owner.position >= limit:
                    raise Qwen38VLLMError(f"lane {lane} at position {owner.position} is past its {limit}-row cache")
                tokens.append(token)
                contexts.append(owner.ple_context)
        ring = self.ring
        try:
            if getattr(self.device, "paged", False):
                self.device.flush_blocks()  # admissions, releases and grown tables: one upload before the replay
            if self.positions_dirty:
                self.device.write_positions(self.positions)
                self.positions_dirty = False
            next_contexts = self.device.write_inputs(tokens, contexts)
            self.device.replay(ring, candidates=bool(sampled_lanes))
            result = Qwen38LaneStep(ring=ring)
            if sampled_lanes:
                result.candidates = self.device.read_candidate_rows()
            if greedy_lanes or not sampled_lanes:
                result.tokens = self.device.read_tokens()  # blocking: completes the replay
        except BaseException:
            self.failed = True
            raise
        self.replays += 1
        self.ring = (ring + 1) % RING
        self.positions = [value + 1 for value in self.positions]
        for lane, owner in enumerate(self.owners):
            if owner is not None:
                owner.ple_context = next_contexts[lane]
                owner.emitted.add(int(consumed[lane]))
                owner.tokens.append(int(consumed[lane]))
                owner.position += 1
                owner.steps += 1
        return result

    def sample(self, lane: int, step: Qwen38LaneStep) -> int:
        """Lane ``lane``'s device-sampled token: the device sampler's arithmetic on its candidate row with the
        request's next draw (``Qwen38ChainLanes.step``'s rule)."""

        owner = self.owners[lane]
        values, ids = candidate_row_lanes(step.candidates[lane].to(torch.float32))
        seen = torch.tensor([int(i) in owner.emitted for i in ids.tolist()], dtype=torch.bool)
        uniform = owner.request.next_uniform()
        token = device_sampler_reference(values, ids, owner.policy, uniform, seen=seen).token_id
        if not 0 <= token < TOKENIZER_SIZE:
            self.failed = True
            raise Qwen38ChatChainError(f"lane {lane} sampled the LM-head padding row {token}")
        return int(token)

    def sample_host(self, lane: int, step: Qwen38LaneStep) -> int:
        """D28: lane ``lane``'s penalized token: the server's host loop on its candidate row (vLLM's penalty
        arithmetic, the exact unread-token guard, the request's generator); a row the guard cannot prove takes the
        lane's full-vocabulary row."""

        owner = self.owners[lane]
        request = owner.request
        row = Qwen38CandidateRow.from_host_row(step.candidates[lane].to(torch.float32).reshape(SAMPLING_CANDIDATE_ROW_SHAPE))
        history, start = owner.tokens, request.prompt_tokens
        try:
            sample = sample_candidates(
                row,
                request.parameters,
                token_history=history,
                prompt_tokens=start,
                generator=request.generator,
                output_counts=request.output_counts(history, start),
            )
        except Qwen38CandidateFallback:
            request.clocks.fallbacks += 1
            try:
                full = self.device.read_logits(step.ring)[lane].to(torch.float32)
            except BaseException:
                self.failed = True
                raise
            sample = sample_full_vocabulary(
                full, request.parameters, token_history=history, prompt_tokens=start, generator=request.generator
            )
        request.samples.append(sample)
        if not 0 <= sample.token_id < TOKENIZER_SIZE:
            self.failed = True
            raise Qwen38ChatChainError(f"lane {lane} sampled the LM-head padding row {sample.token_id}")
        return int(sample.token_id)

    def logits(self, step: Qwen38LaneStep) -> torch.Tensor:
        try:
            rows = self.device.read_logits(step.ring).to(torch.float32)
        except BaseException:
            self.failed = True
            raise
        if tuple(rows.shape) != (self.lanes, VOCAB_SIZE):
            raise Qwen38ChatChainError(f"lane logits {tuple(rows.shape)}, expected ({self.lanes}, {VOCAB_SIZE})")
        rows = rows.clone()
        rows[:, TOKENIZER_SIZE:] = float("-inf")
        return rows


# -- per-row plugin arguments ----------------------------------------------------------------------------------------------


def row_values(values: Any, name: str, rows: int | None = None) -> list[int]:
    if values is None:
        raise Qwen38VLLMError(f"{name} is missing")
    if isinstance(values, torch.Tensor):
        values = values.reshape(-1).tolist()
    values = [int(value) for value in values]
    if rows is not None and len(values) < rows:
        raise Qwen38VLLMError(f"{name} holds {len(values)} rows, expected {rows}")
    return values


def sampling_row(sampling_params: Any, row: int) -> Qwen38VLLMSamplingRow:
    """Row ``row`` of the plugin's per-row ``TTSamplingParams`` as the one-sequence adapter's row."""

    names = (
        "temperature",
        "top_k",
        "top_p",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
        "seed",
        "enable_log_probs",
    )
    picked = {}
    for name in names:
        value = getattr(sampling_params, name, None)
        if value is None:
            continue
        if isinstance(value, torch.Tensor):
            value = value.reshape(-1).tolist()
        if isinstance(value, (list, tuple)):
            if row >= len(value):
                raise Qwen38VLLMError(f"sampling_params.{name} holds {len(value)} rows, row {row} asked")
            value = value[row]
        picked[name] = [value]

    class _Row:
        pass

    one = _Row()
    for name, value in picked.items():
        setattr(one, name, value)
    return Qwen38VLLMSamplingRow.from_params(one)


# -- the batched adapter ---------------------------------------------------------------------------------------------------


class Qwen38BatchForCausalLM(Qwen38ForCausalLM):
    """The vLLM adapter at ``--max-num-seqs`` B > 1 (MTP off): prefill on the chain's single stream, decode in the
    B plain lanes (module docstring)."""

    def __init__(
        self, sequence: Any, *, lanes: Any = None, lane_device: Any = None, lone_chain: bool = True, **kwargs: Any
    ) -> None:
        super().__init__(sequence, **kwargs)
        # M4 D3: a lone decoding request runs the chain's 1-row trace instead of the B-row lane step (paged lanes only)
        self.lone_chain = bool(lone_chain)
        self._chain_policy_key: tuple | None = None  # (owner, request) the chain's device sampler policy was written for
        # M4 W18: no presence penalty here, so a chunk may run its plan's alignment steps before the request begins
        sequence.defer_alignment = False
        device = lane_device if lane_device is not None else Qwen38LaneDevice(lanes)
        self.lanes = Qwen38VLLMLanes(device)
        # The plugin pads decode to the nearest declared size >= the live rows: the lane traces serve B rows only.
        self.tt_supported_decode_batch_sizes = [self.lanes.lanes]
        # Paged: the request the chain last prefilled (its lane owner) and its blocks; the chain's prefix may be
        # reused while that request lives, or after it while no lane has been handed one of its blocks.
        self.chain_owner: Qwen38LaneOwner | None = None
        self.chain_blocks: tuple = ()
        self.chain_blocks_clobbered = False

    @property
    def paged(self) -> bool:
        return bool(getattr(self.lanes.device, "paged", False))

    # -- M4 D3: the lone request on the chain's 1-row trace

    @property
    def lone_chain_active(self) -> bool:
        """Lone requests move to the chain (the paged lanes only: a flat lane's KV would have to move too)."""

        return self.lone_chain and self.paged

    def _chain_ready(self) -> bool:
        """The chain may take a lone request: no prompt under way on it (an interleaved prefill's chunks), not failed."""

        return self.lone_chain_active and self.sequence.partial is None and not self.sequence.failed

    def _leave_chain(self) -> None:
        """The on-chain request (if any) into its lane, before the chain prefills or a step serves several rows.  The
        chain keeps its state (the request's so far): a later prompt may extend it while the request lives, as after
        an admission."""

        owner = self.lanes.on_chain()
        if owner is None:
            return
        started = time.perf_counter()
        moved = self.lanes.to_lane(owner, self.sequence.session)
        self.sequence.release()
        self._chain_policy_key = None
        logger.info(
            "qwen38 lone request: slot %d chain -> lane %d at %d (%s, %.2f ms)",
            owner.slot,
            self.lanes.owners.index(owner),
            owner.position,
            moved,
            (time.perf_counter() - started) * 1e3,
        )

    def _enter_chain(self, owner: Qwen38LaneOwner) -> None:
        """The lone lane-resident request onto the chain: the device copy of its fixed-size state, the chain's table
        and position, and the chain's host mirror (the session's committed ids and PLE context, no prompt snapshot:
        the snapshot of another prompt's blocks is not this request's)."""

        started = time.perf_counter()
        moved = self.lanes.to_chain(owner)
        sequence, session = self.sequence, self.sequence.session
        session.committed = list(owner.tokens)
        session.ple_context = owner.ple_context
        session.snapshot = None
        session.committed_vision = ()
        session.last_finish = None
        session.row_unconsumed = False
        session.row_token = None
        sequence.row_token = None  # the chain's token row holds another step's token
        sequence.active = True
        sequence.stale = False
        sequence.resident_cold = False
        sequence.resident_window = None
        sequence.rope_delta = 0
        sequence.check_first_draw = False
        sequence.sampling_request = None
        sequence.device_draws = False
        self._chain_policy_key = None
        if self.paged:
            # the chain's prefix is this request's from here (its blocks grow as it decodes)
            self.chain_owner, self.chain_blocks, self.chain_blocks_clobbered = owner, tuple(owner.block_ids), False
        logger.info(
            "qwen38 lone request: slot %d lane %d -> chain at %d (%s, %.2f ms)",
            owner.slot,
            self.lanes.owners.index(owner),
            owner.position,
            moved,
            (time.perf_counter() - started) * 1e3,
        )

    def _chain_sampling(self, owner: Qwen38LaneOwner, route: str) -> None:
        """The chain's sampler for this step: the request's device policy (greedy when it has none), written when the
        chain's request or its policy changed; a draw behind HEAD only on a device-sampled step (a lane step draws
        only then too)."""

        sequence = self.sequence
        sequence.sampling_request = owner.request
        sequence.device_draws = route == "device"
        key = (owner, owner.request)
        if self._chain_policy_key is not None and self._chain_policy_key[0] is owner and self._chain_policy_key[1] is owner.request:
            return
        sampler = getattr(getattr(sequence.chain, "sampling", None), "sampler", None)
        if sampler is not None:
            policy = owner.policy if owner.request is not None else None
            sampler.write_policy(policy if policy is not None else Qwen38DeviceSamplerPolicy.greedy_policy())
        self._chain_policy_key = key

    def _chain_step(self, owner: Qwen38LaneOwner, token: int, route: str) -> Any:
        """One 1-row step of the on-chain request (``Qwen38VLLMSequence.step``, the chain's table grown first): its
        token (greedy, device) or its fp32 ``[1, 1, VOCAB]`` logits (vllm-host)."""

        sequence = self.sequence
        pools = self.paged_chain
        try:
            if pools is not None:
                pools.write(owner.block_ids)  # a host upload only when vLLM gave the request a new block
            self._chain_sampling(owner, route)
            residue = sequence.step(int(token), owner.position)
            if route == "greedy":
                result: Any = sequence.read_token()
            elif route in ("device", "host-loop"):
                result = sequence.sample(residue)
            else:
                result = sequence.read_logits(residue)
        except BaseException:
            self.lanes.failed = True
            raise
        owner.position += 1
        owner.steps += 1
        owner.tokens.append(int(token))
        owner.emitted.add(int(token))
        if self.paged and self.chain_owner is owner:
            self.chain_blocks = tuple(owner.block_ids)
        return result

    def chain_prefix_reusable(self) -> bool:
        """Whether the chain's prefix (in :attr:`chain_blocks`) may serve the next prefill (always on flat lanes)."""

        if not self.paged or (self.chain_owner is None and not self.chain_blocks):
            return True
        if self.chain_owner is not None and any(owner is self.chain_owner for owner in self.lanes.owners):
            return True
        return not self.chain_blocks_clobbered

    @classmethod
    def lanes_extension(cls, max_batch_size: int) -> Any:
        """The chain open's lanes (``Qwen38TracedChain.open(lanes=...)``): B lanes, one host slot (the import's)."""

        return vllm_chain_lanes(max_batch_size)

    # -- admission

    def _row_request(self, sampling_params: Any, row: int) -> tuple[Any, str]:
        """Row ``row``'s sampling request on a device-sampled step (None for greedy) and its route; refuses what a
        batched lane cannot sample."""

        if sampling_params is None:
            return None, "vllm-host"
        params = sampling_row(sampling_params, row)
        request = sampling_request(params)
        if request is None:
            return None, "greedy"
        if params.penalized:
            # D28: vLLM's penalties on the lane's candidate row, the request's generator (the server's host loop)
            return request, "host-loop"
        sampling = getattr(self.sequence.chain, "sampling", None)
        why = Qwen38DeviceSamplerPolicy.refusal(
            request.parameters, presence_on_device=bool(getattr(sampling, "presence_on_device", False))
        )
        if why is not None or getattr(sampling, "sampler", None) is None:
            raise Qwen38VLLMError(
                f"a device-routed sampled row the batched lanes cannot sample ({why or 'no device sampler'}): "
                "use a --max-num-seqs 1 server"
            )
        return request, "device"

    def prefill_forward(
        self,
        *,
        tokens: torch.Tensor,
        prompt_lens: Any,
        start_pos: Any = None,
        page_table: Any = None,
        kv_cache: Any = None,
        enable_trace: bool = False,
        empty_slots: Any = None,
        sampling_params: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Each row's history ``tokens[r, :prompt_lens[r]]`` through the chain's single stream, its first token (or
        logits) from the chain, then its state imported into a free lane for slot ``empty_slots[r]``."""

        if tokens.dim() != 2 or not 1 <= tokens.shape[0] <= self.lanes.lanes:
            raise Qwen38VLLMError(f"prefill tokens must be [rows <= {self.lanes.lanes}, T], got {tuple(tokens.shape)}")
        if kwargs.get("stage_inputs") is not None:
            raise Qwen38VLLMError("stage inputs are not declared")
        rows = int(tokens.shape[0])
        ends = row_values(prompt_lens, "prompt_lens", rows)[:rows]
        starts = [0] * rows if start_pos is None else row_values(start_pos, "start_pos", rows)[:rows]
        slots = list(range(rows)) if empty_slots is None else row_values(empty_slots, "empty_slots", rows)[:rows]
        if len(set(slots)) != rows or any(not 0 <= slot < self.lanes.lanes for slot in slots):
            raise Qwen38VLLMError(f"empty_slots {slots} must name {rows} distinct slots of {self.lanes.lanes}")
        for start, end in zip(starts, ends):
            if not 0 <= start < end <= tokens.shape[1]:
                raise Qwen38VLLMError(f"prefill span [{start}, {end}) outside tokens {tuple(tokens.shape)}")
        if any(image_input_present(kwargs.get(key)) for key in ("pixel_values", "image_grid_thw")):
            raise Qwen38VLLMError(batch_request_refusal(None, has_images=True))
        histories = [tokens[row, : ends[row]].tolist() for row in range(rows)]
        plans = []
        for row, history in enumerate(histories):  # every refusal before any device work
            if vision_splice.image_lanes(history):
                raise Qwen38VLLMError(batch_request_refusal(None, has_images=True))
            if sampling_params is not None:
                why = batch_request_refusal(sampling_row(sampling_params, row))
                if why is not None:
                    raise Qwen38VLLMError(why)
            plans.append(self._row_request(sampling_params, row))
        self._note_trace_mode(enable_trace)
        for slot in slots:  # M4 D3: a re-prefilled request on the chain is superseded where it is
            lane = self.lanes.lane_of(slot)
            if lane is not None and self.lanes.owners[lane].on_chain:
                self.lanes.release(slot)
                self.sequence.release()
                self._chain_policy_key = None
        self._leave_chain()  # the chain prefills: a request decoding on it goes to its lane first
        wholes = interleaved_rows(tokens, kwargs, ends)
        if wholes is not None:
            self.sequence.note_prefill_rows(list(zip(wholes, starts)))
        outputs = []
        for row, (history, slot, (request, route)) in enumerate(zip(histories, slots, plans)):
            self._leave_chain()  # an earlier row of this step stayed on the chain
            if self.lanes.lane_of(slot) is not None:
                # a continuation chunk (or a re-prefill) of a request that decodes in a lane: its lane is superseded
                self.lanes.release(slot)
            started = time.perf_counter()
            block_ids = None
            if self.paged:
                block_ids = request_block_ids(page_table, self.lanes.device.paging, row)
                if block_ids is None:
                    raise Qwen38VLLMError("a paged batched prefill without vLLM's block table")
            reuse = self.sequence.prefix_reuse
            if not self.chain_prefix_reusable():
                self.sequence.prefix_reuse = False  # the chain's blocks were handed to another request
            mamba = None  # prefix caching (M4 W17b): the row's state blocks
            if kwargs.get("mamba_state") is not None:
                mamba = vllm_prefix.mamba_row(kwargs["mamba_state"], row, start=starts[row], end=ends[row])
            swap = self.sequence.swap  # M4 W19: the row's staged swap load and armed points
            self.sequence.swap_request = None if swap is None else swap.request_for_slot(slot)
            try:
                if wholes is not None:
                    residue = self.sequence.prefill_chunk(
                        wholes[row], starts[row], ends[row], request, block_ids=block_ids
                    )
                elif block_ids is None:
                    residue = self.sequence.prefill(history, request, None)
                elif mamba is None:
                    residue = self.sequence.prefill(history, request, None, block_ids=block_ids)
                else:
                    # M4 W18 with prefix caching: the row's whole sequence, when the plugin passed it
                    whole = None
                    if kwargs.get("sequence_lens") is not None:
                        whole = interleaved_sequence(tokens, kwargs["sequence_lens"], row, ends[row])
                    residue = self.sequence.prefill(
                        history, request, None, block_ids=block_ids, mamba=mamba, sequence_tokens=whole
                    )
            finally:
                self.sequence.prefix_reuse = reuse
                self.sequence.swap_request = None
            if (mamba is not None and mamba.intermediate) or (wholes is not None and residue is None):
                # a chunk that ends before its prompt does: no token, no lane (the next chunk prefills on)
                self.sequence.release()
                if wholes is not None and self.sequence.partial is not None:
                    deferred = self.sequence.partial.deferred
                    if deferred is None:
                        # the chain's state is the prompt under way: no lane's prefix (its blocks are the request's own)
                        self.chain_owner, self.chain_blocks, self.chain_blocks_clobbered = None, (), False
                    else:
                        # M4 W30: the reused pages sit in the chain's old blocks until they move: watched (a lane
                        # handed one of them clears the reuse at the request's next chunk)
                        self.chain_blocks = tuple(deferred)
                outputs.append(intermediate_output(route))
                continue
            if route == "greedy":
                output = torch.tensor([[self.sequence.read_token()]], dtype=torch.int32)
            elif route in ("device", "host-loop"):
                output = torch.tensor([[self.sequence.sample(residue)]], dtype=torch.int32)
            else:
                output = self.sequence.read_logits(residue)
            prefill_s = time.perf_counter() - started
            policy = None
            if request is not None:
                policy = self.sequence.chain.sampling.device_policy_of(request)
            record = self.sequence.last_prefill
            # M4 D3: alone (no other request decodes, no prompt under way), the request stays on the chain and decodes
            # on its 1-row trace; else the lane decodes it from here and the chain holds no request
            on_chain = self._chain_ready() and not self.lanes.active_lanes()
            if not on_chain:
                self.sequence.release()
            owner = self.lanes.admit(
                slot, self.sequence, request=request, policy=policy, block_ids=block_ids, on_chain=on_chain
            )
            if on_chain:
                self._chain_policy_key = (owner, request)  # the prefill began the request's policy on the sampler
            if self.paged:
                self.chain_owner, self.chain_blocks, self.chain_blocks_clobbered = owner, tuple(block_ids), False
            owner.timing.prefill_s = prefill_s
            owner.timing.last_return = time.perf_counter()
            owner.admission.update(prefill_s=round(prefill_s, 4), reuse=record.reuse, reused=record.prefix_reused)
            logger.info(
                "qwen38 lane admission: slot %d, %d tokens (%s %d reused), route %s, prefill %.3f s, %s",
                slot,
                record.prompt_tokens,
                record.reuse,
                record.prefix_reused,
                route,
                prefill_s,
                owner.admission,
            )
            outputs.append(output)
        if sampling_params is None:
            out = torch.cat([output.reshape(1, 1, VOCAB_SIZE) for output in outputs], dim=0)
        else:
            out = torch.cat([output.reshape(1, 1) for output in outputs], dim=0)
        if self.mrope:
            return out, torch.zeros(rows, dtype=torch.long)
        return out

    # -- decode

    def decode_forward(
        self,
        *,
        tokens: torch.Tensor,
        start_pos: Any,
        page_table: Any = None,
        kv_cache: Any = None,
        enable_trace: bool = False,
        read_from_device: bool = False,
        rope_deltas_all_users: Any = None,
        slot_remap: Any = None,
        reload_inputs: bool = True,
        reload_page_table: bool = False,
        reload_sampling_params: bool = False,
        reset_sampling_state: bool = False,
        sampling_params: Any = None,
        prompt_tokens: Any = None,
        output_tokens: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """One lane replay for every live row: row i (slot i after the remap) consumes ``tokens[i, 0]`` at
        ``start_pos[i]`` in lane ``slot_lane[i]``; rows with ``start_pos`` -1 are padding. Returns int32 ``[R, 1]``
        tokens (device sampling) or fp32 ``[R, 1, VOCAB]`` logits (host sampling), R the submitted rows."""

        if "reset_batch" in kwargs:
            raise TypeError("decode_input_update_contract 1: reset_batch is not accepted")
        if kwargs.get("spec_mode") is not None or kwargs.get("num_valid_drafts") is not None:
            raise Qwen38VLLMError("a speculative verify on the batched MTP-off class")
        if kwargs.get("defer_device_sampling"):
            raise Qwen38VLLMError("deferred (grammar) device sampling is not declared")
        if not reload_inputs:
            raise Qwen38VLLMError("host tokens are authoritative on this adapter: reload_inputs must be True")
        if tokens.dim() != 2 or tokens.shape[1] != 1 or not 1 <= tokens.shape[0] <= self.lanes.lanes:
            raise Qwen38VLLMError(f"decode tokens must be [rows <= {self.lanes.lanes}, 1], got {tuple(tokens.shape)}")
        rows = int(tokens.shape[0])
        positions = row_values(start_pos, "start_pos", rows)[:rows]
        if rope_deltas_all_users is not None:
            deltas = row_values(rope_deltas_all_users, "rope_deltas_all_users")
            if any(deltas[row] for row in range(min(rows, len(deltas))) if positions[row] >= 0):
                raise Qwen38VLLMError(f"nonzero rope deltas {deltas} on the batched lanes (text only)")
        # the remap first (exactly once, on the decode that carries it): row i is slot i afterwards
        self.lanes.apply_remap(None if slot_remap is None else row_values(slot_remap, "slot_remap"))
        live = [row for row in range(rows) if positions[row] >= 0]
        if not live:
            raise Qwen38VLLMError("a decode with no live row")
        consumed: dict[int, int] = {}
        row_lane: dict[int, int] = {}
        for row in live:
            lane = self.lanes.lane_of(row)
            if lane is None:
                raise Qwen38VLLMError(f"decode row {row} (slot {row}) has no lane: no prefill admitted it")
            owner = self.lanes.owners[lane]
            if positions[row] != owner.position:
                self.lanes.failed = True
                raise Qwen38ChatChainError(
                    f"row {row}: runner position {positions[row]} vs lane {lane} position {owner.position}"
                )
            consumed[lane] = int(tokens[row, 0])
            row_lane[row] = lane
        idle_owned = [lane for lane in self.lanes.active_lanes() if lane not in consumed]
        if idle_owned:
            # a running request this step does not schedule (the plugin decodes every running request each step)
            raise Qwen38VLLMError(f"lanes {idle_owned} hold running requests this decode does not name")
        if self.paged:
            if page_table is None:
                raise Qwen38VLLMError("a paged batched decode without vLLM's block table")
            paging = self.lanes.device.paging
            chain_alive = self.chain_owner is not None and any(owner is self.chain_owner for owner in self.lanes.owners)
            for row in live:
                ids = request_block_ids(page_table, paging, row)
                self.lanes.sync_blocks(row_lane[row], ids)
                if not chain_alive and self.chain_blocks and set(ids) & set(self.chain_blocks):
                    self.chain_blocks_clobbered = True
        routes: dict[int, str] = {}
        if sampling_params is not None:
            for row in live:
                owner = self.lanes.owners[row_lane[row]]
                params = sampling_row(sampling_params, row)
                why = batch_request_refusal(params)
                if why is not None:
                    raise Qwen38VLLMError(why)
                if params.greedy and not params.penalized:
                    routes[row] = "greedy"
                    continue
                if owner.request is None:  # host-routed at its prefill, device-routed now: its draws begin here
                    request, _ = self._row_request(sampling_params, row)
                    request.prompt_tokens = owner.prompt_tokens  # the request's output starts after its prompt
                    owner.request = request
                    owner.policy = self.sequence.chain.sampling.device_policy_of(request)
                if params.penalized:
                    routes[row] = "host-loop"  # D28
                    sync_output_start(owner.request, positions[row], output_tokens, row, last_token=consumed[row_lane[row]])
                else:
                    routes[row] = "device"
        self._note_trace_mode(enable_trace)
        if len(live) == 1 and self._chain_ready():
            # M4 D3: the lone request on the chain's 1-row trace (moved there first when it decodes in its lane)
            row = live[0]
            owner = self.lanes.owners[row_lane[row]]
            if not owner.on_chain:
                self._enter_chain(owner)
            route = routes.get(row, "vllm-host")
            now = time.perf_counter()
            owner.timing.start()
            result = self._chain_step(owner, consumed[row_lane[row]], route)
            if route == "vllm-host":
                out = torch.zeros((rows, 1, VOCAB_SIZE), dtype=torch.float32)
                out[row, 0] = result.reshape(-1)
            else:
                out = torch.zeros((rows, 1), dtype=torch.int32)
                out[row, 0] = int(result)
            owner.timing.step_done(now)
            return out
        self._leave_chain()
        sampled = [row_lane[row] for row in live if routes.get(row) in ("device", "host-loop")]
        greedy = [row_lane[row] for row in live if routes.get(row) == "greedy"]
        now = time.perf_counter()
        for row in live:
            self.lanes.owners[row_lane[row]].timing.start()
        step = self.lanes.step(consumed, sampled_lanes=sampled, greedy_lanes=greedy)
        if sampling_params is None:
            logits = self.lanes.logits(step)
            out = torch.zeros((rows, 1, VOCAB_SIZE), dtype=torch.float32)
            for row in live:
                out[row, 0] = logits[row_lane[row]]
        else:
            out = torch.zeros((rows, 1), dtype=torch.int32)
            for row in live:
                lane = row_lane[row]
                if routes[row] == "greedy":
                    out[row, 0] = step.tokens[lane]
                elif routes[row] == "host-loop":
                    out[row, 0] = self.lanes.sample_host(lane, step)
                else:
                    out[row, 0] = self.lanes.sample(lane, step)
                if not 0 <= int(out[row, 0]) < TOKENIZER_SIZE:
                    self.lanes.failed = True
                    raise Qwen38ChatChainError(f"lane {lane}'s device token {int(out[row, 0])} is a padding row")
        for row in live:
            self.lanes.owners[row_lane[row]].timing.step_done(now)
        return out

    def note_state_slots_moved(self, moves: dict) -> None:
        """The plugin's committed gather (``{old: new}``), told after the decode that carried it as ``slot_remap``:
        already applied there; checked here, nothing moves."""

        self.lanes.check_moves(moves)

    # -- warmup and lifecycle

    def warmup_model_decode(
        self,
        *,
        enable_trace: bool = False,
        kv_cache: Any = None,
        max_batch_size: int = 1,
        num_blocks: int = 0,
        can_sample_on_device: bool = False,
        **kwargs: Any,
    ) -> None:
        """The one-sequence smoke, then the lanes': two imports (the second with a converted ring phase), two lane
        steps, the token row, candidate rows and the logits gather; every lane released and the chain reset."""

        self._require_open()
        if max_batch_size != self.lanes.lanes:
            raise Qwen38VLLMError(f"max_batch_size {max_batch_size} vs the chain's {self.lanes.lanes} lanes")
        if self.warmed:
            return
        super().warmup_model_decode(max_batch_size=1)
        started = time.perf_counter()
        lanes, sequence = self.lanes, self.sequence
        prompt = [1000 + (index * 7919) % 50000 for index in range(41)]
        try:
            sequence.prefill(prompt)
            first = sequence.read_token()
            sequence.release()
            lanes.admit(0, sequence)
            step = lanes.step({0: first}, greedy_lanes=[0])
            if lanes.lanes > 1:
                lanes.admit(1, sequence)  # the same state one ring residue behind: a converted phase
                step = lanes.step({0: step.tokens[0], 1: first}, greedy_lanes=[0, 1], sampled_lanes=[1])
            lanes.logits(step)
            if self.lone_chain_active and lanes.lanes > 1:
                # M4 D3: lane 0 alone -> the chain (one 1-row step) -> back to its lane (one lane step)
                lanes.release(1)
                owner = lanes.owners[0]
                self._enter_chain(owner)
                token = self._chain_step(owner, step.tokens[0], "greedy")
                self._leave_chain()
                lanes.step({0: token}, greedy_lanes=[0])
        finally:
            for slot in range(lanes.lanes):
                lanes.release(slot)
            sequence.reset()
        logger.info("qwen38 lanes warmup: %.2f s", time.perf_counter() - started)

    def release_request(self, slot: int) -> None:
        """The request's slot is free: its lane is released (nothing runs)."""

        owner = self.lanes.release(int(slot))
        if owner is not None and owner.on_chain:
            self.sequence.release()  # the chain keeps the request's state (a later prompt may extend it)
            self._chain_policy_key = None
        if owner is not None:
            summary = owner.timing.summary()
            summary.update(lane_admission=owner.admission, steps=owner.steps, chain_moves=owner.moves)
            logger.info("qwen38 request timing (slot %d): %s", int(slot), summary)

    def release_persistent_capture(self) -> None:
        if self.closed:
            return
        if self.lanes.failed:
            self.sequence.failed = True  # the base class leaves the traces and states to the mesh close
        super().release_persistent_capture()
