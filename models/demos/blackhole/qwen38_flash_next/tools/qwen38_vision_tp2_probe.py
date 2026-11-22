# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""VS1 probe: an image prompt on the hybrid TP1 / TP2 chain with the vision tower on a host device (CPU or CUDA).

Survey prototype, not a serving path. The TP4 gate of ``model.host_chunk_feature_rows`` is lifted in this process
only (``model.require_tp4`` replaced by a no-op); everything else is the server's code: the chat template render, the
pad expansion and MRoPE positions, ``Qwen38VisionPrompt``, ``Qwen38ChatSession.complete(vision=...)``. Image prompts
must stay under the streamed-prefill cutoff (the streamed prefill refuses features), so run with
``QWEN38_STREAM_MIN_ROWS`` above the prompt length to send them to the chunk driver.

usage (under tt-hw): python -m ...tools.qwen38_vision_tp2_probe OUT.json --tower-device cuda:0 --tokens 96
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import time
from pathlib import Path

import torch

CHECKPOINT = Path("/data/models/Qwen3.8-Flash-Next")


def log(event, **kw):
    print(json.dumps({"t": round(time.time(), 3), "event": event, **kw}, default=str), flush=True)


def probe_image(side: int) -> bytes:
    """A PNG with known content: a red disc, a blue square, the text HELLO 42."""

    from PIL import Image, ImageDraw, ImageFont

    image = Image.new("RGB", (side, side), "white")
    draw = ImageDraw.Draw(image)
    scale = side / 448
    draw.ellipse(tuple(int(v * scale) for v in (40, 40, 200, 200)), fill="red")
    draw.rectangle(tuple(int(v * scale) for v in (250, 60, 410, 200)), fill="blue")
    font = ImageFont.load_default(size=int(64 * scale))
    draw.text((int(60 * scale), int(280 * scale)), "HELLO 42", fill="black", font=font)
    buffer = io.BytesIO()
    image.save(buffer, "PNG")
    return buffer.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("out")
    parser.add_argument("--tower-device", default="cuda:0")
    parser.add_argument("--tower-threads", type=int, default=24)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--sides", type=int, nargs="*", default=[448, 1024])
    args = parser.parse_args()
    t0 = time.monotonic()

    from transformers import AutoTokenizer

    from models.demos.blackhole.qwen38_flash_next import mrope, vision_splice
    from models.demos.blackhole.qwen38_flash_next.tools import hardware_profiles, runtime_admission
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_chat_protocol as protocol
    from models.demos.blackhole.qwen38_flash_next.tools import qwen38_vision_inputs as vision_inputs
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chain_build import (
        Qwen38ChainConfig, build_chain, cache_layout, chain_plan, check_chain, open_chain_mesh, prepare_chain_cpu)
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_session import Qwen38ChatSession, resolve_route
    from models.demos.blackhole.qwen38_flash_next.tools.qwen38_vision_host import Qwen38HostVisionTower
    from models.demos.blackhole.qwen38_flash_next.ttnn import model as model_module
    from models.demos.blackhole.qwen38_flash_next.ttnn.contracts import TP_SIZE

    model_module.require_tp4 = lambda feature: None  # the probe's only change: the splice's host rows at TP1 / TP2

    tokenizer = AutoTokenizer.from_pretrained(str(CHECKPOINT))
    torch_threads = torch.get_num_threads()
    tower_started = time.perf_counter()
    tower = Qwen38HostVisionTower(args.tower_device, torch.bfloat16, CHECKPOINT)
    log("tower_loaded", device=args.tower_device, seconds=round(time.perf_counter() - tower_started, 2))

    def run_tower(patches, grid_thw):
        if tower.device.type == "cpu":
            torch.set_num_threads(args.tower_threads)
        try:
            return tower.features(patches, grid_thw)
        finally:
            torch.set_num_threads(torch_threads)

    profile_name = f"p150-x2-tp{TP_SIZE}"
    config = Qwen38ChainConfig(
        checkpoint=CHECKPOINT,
        **cache_layout(Path("/data/models/qwen38-cache"), f"c32768-{profile_name}"),
        tp=TP_SIZE, allocated_context=32768, prefill_mode="chunked", sampling=True, device_sampler=True,
        mtp=None, verify_locks=False)
    plan = chain_plan(config)
    profile, _ = resolve_route(hardware_profiles.resolve_hardware_profile(profile_name))
    prepared = prepare_chain_cpu(config, physical_ids=profile.route, identity=runtime_admission.checkout_identity(),
                                 marker=lambda phase: log("phase", phase=phase))
    mesh, _ = open_chain_mesh(plan, profile, marker=lambda phase: log("phase", phase=phase))
    report = {"tp": TP_SIZE, "tower_device": args.tower_device, "load_at_start": os.getloadavg(),
              "stream_min_rows_env": os.environ.get("QWEN38_STREAM_MIN_ROWS"), "requests": []}
    chain = None
    try:
        chain = build_chain(plan, prepared, mesh, marker=lambda phase: log("phase", phase=phase))
        session = Qwen38ChatSession(chain, None, prefill_mode="chunked")
        check_chain(plan, chain, session)
        report["startup_seconds"] = round(time.monotonic() - t0, 1)
        log("ready", startup_seconds=report["startup_seconds"])
        question = "What text is written in the image, and what shapes and colors do you see?"
        for side in args.sides:
            data = probe_image(side)
            url = "data:image/png;base64," + base64.b64encode(data).decode()
            messages = [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": question}]}]
            image = vision_inputs.decode_image(data, "auto")
            prompt_ids = protocol.render_prompt(tokenizer, messages, None, enable_thinking=False,
                                                reasoning_effort="none", images=[], image_grids=[image.grid])
            positions = mrope.mrope_positions(prompt_ids, [image.grid])
            started = time.perf_counter()
            patches = vision_inputs.pixel_patches(image)
            grid_thw = torch.tensor([list(image.grid.as_tuple())], dtype=torch.long)
            preprocess_s = time.perf_counter() - started
            started = time.perf_counter()
            features = run_tower(patches, grid_thw)
            tower_s = time.perf_counter() - started
            prompt = vision_splice.Qwen38VisionPrompt(
                positions, features, digest=vision_inputs.request_digest([image]),
                image_digests=vision_inputs.image_digests([image]))
            for label, request_ids, vision in (
                (f"image-{side}", prompt_ids, prompt),
                # the same prompt length, text only (pads replaced by a plain token): the splice's prefill cost
                (f"text-same-length-{side}", [11 if t == mrope.IMAGE_TOKEN_ID else t for t in prompt_ids], None),
            ):
                completion = session.complete(list(request_ids), args.tokens, vision=vision)
                entry = {
                    "label": label, "prompt_tokens": len(request_ids), "grid": list(image.grid.as_tuple()),
                    "rope_delta": positions.delta, "preprocess_s": round(preprocess_s, 4),
                    "tower_s": round(tower_s, 4) if vision is not None else None,
                    "ttft_s": round(completion.ttft_seconds, 4),
                    "ms_per_token": round(1000 / completion.tokens_per_second, 3) if completion.tokens_per_second else None,
                    "prefix_reused": completion.prefix_reused,
                    "text": tokenizer.decode(list(completion.token_ids)),
                    "load": os.getloadavg(),
                }
                report["requests"].append(entry)
                log("request", **entry)
        report["load_at_end"] = os.getloadavg()
    finally:
        Path(args.out).write_text(json.dumps(report, indent=1))
        if chain is not None:
            chain.close()
        import ttnn

        ttnn.close_mesh_device(mesh)
        if TP_SIZE > 1:
            ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


if __name__ == "__main__":
    main()
