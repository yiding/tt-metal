# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run by test_vllm_images_launch_no_device.py through the launcher's `offline` mode: vLLM's own engine config, chat
renderer, Pixtral processor and the installed request guard on the served view, with the launcher's arguments. No device, no
encoder weights. Prints one JSON line per case ("CASE {...}"). With an argument: the config only."""

import base64
import io
import json
import os
import sys


def main():
    import numpy as np
    import torch
    from mistral_common.protocol.instruct.chunk import ImageChunk
    from PIL import Image
    from vllm import EngineArgs, SamplingParams

    config = EngineArgs(model=os.environ["NC95_VLLM_MODEL"], **json.loads(os.environ["NC95_VLLM_LLM_KWARGS"])).create_engine_config()

    def say(name, **kw):
        print("CASE " + json.dumps({"name": name, **kw}), flush=True)

    say("config", multimodal=config.model_config.is_multimodal_model,
        whole_images=config.scheduler_config.disable_chunked_mm_input)
    if len(sys.argv) > 1:
        return
    from vllm.renderers.params import ChatParams
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine.input_processor import InputProcessor
    from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder

    from models.demos.blackhole.nc95.tools import nc95_vllm_vision as V
    from models.demos.blackhole.nc95.tt import image_ids as IM

    ip = InputProcessor(config)
    inputs = V.VisionInputs(None)
    sent = []  # the files of the images asked with

    def exact(images):
        """the engine's pixels are those of mistral_common, bit for bit"""
        enc = ip.renderer.get_tokenizer().instruct.mm_encoder
        want = [torch.from_numpy(enc(ImageChunk(image=Image.open(b))).image.copy()) for b in sent[-len(images):]]
        return all(w.dtype == torch.float32 and w.shape == x.shape and torch.equal(w.view(torch.int32), V.pixels(x).view(torch.int32))
                   and not torch.equal(w, w.bfloat16().float()) for w, x in zip(want, images))

    def image(seed, w, h, **kw):
        b = io.BytesIO()
        Image.fromarray(np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)).save(b, "PNG")
        sent.append(b)
        return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()}, **kw}

    def ask(name, parts, spoil=None):
        try:
            _, eng = ip.renderer.render_chat([[{"role": "user", "content": parts}]], ChatParams())
            if spoil is not None:
                spoil(eng[0])
            q = ip.process_inputs(name, eng[0], SamplingParams(max_tokens=5), ("generate",))
        except Exception as e:  # noqa: BLE001 (the refusal is the case)
            say(name, refused=type(e).__name__, text=str(e)[:300])
            return
        q = MsgpackDecoder(EngineCoreRequest).decode(MsgpackEncoder().encode(q))  # the way to the engine
        fs = q.mm_features or []
        ids, images = inputs.prompt(list(q.prompt_token_ids), {
            "images": [[f.data["images"].data for f in fs] or None],
            "mm_placeholder_offsets": [[f.mm_position.offset for f in fs] or None],
            "mm_placeholder_lengths": [[f.mm_position.length for f in fs] or None]}, 0, 1)
        say(name, exact=exact([f.data["images"].data for f in fs]) if fs else None, tokens=len(ids), places=[len(im.positions) for im in images.images] if images else [],
            numbers=[im.number for im in images.images] if images else [], left=sum(t == V.IMG for t in ids),
            own=sum(t >= IM.IMAGE_BIT for t in ids))

    text = {"type": "text", "text": "what is this?"}
    ask("text", [text])
    ask("one", [image(1, 640, 480), text])
    ask("same", [text, image(1, 640, 480)])
    ask("largest and two", [image(2, 1540, 1540), text, image(3, 64, 4000)])
    ask("uuid a", [image(5, 640, 480, uuid="x"), text])
    ask("uuid b", [image(6, 640, 480, uuid="x"), text])
    ask("four", [image(i, 64, 64) for i in range(4)] + [text])
    ask("five", [image(i, 64, 64) for i in range(5)] + [text])

    def nan(eng):
        eng["mm_kwargs"]["image"][0]["images"].data.view(torch.float32)[0, 5, 5] = float("nan")

    ask("nan", [image(9, 64, 64), text], nan)
    ask("ids", [text], lambda eng: eng["prompt_token_ids"].append(10))


if __name__ == "__main__":
    main()
