# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Run by test_vllm_images_launch_no_device.py through the launcher's `offline` mode: vLLM's own engine config, chat
renderer, Pixtral processor and the installed request guard on the served view, with the launcher's arguments. No device, no
encoder weights. Prints one JSON line per case ("CASE {...}"). With "config": the config only; with "urls": pictures by
address against a listener on this machine that counts who comes."""

import base64
import io
import json
import os
import sys


def urls(kwargs, say):
    """as launched (no hosts named), then with 127.0.0.1 allowed as --allowed-media-domains would"""
    import asyncio
    import http.server
    import threading

    from PIL import Image
    from vllm import EngineArgs
    from vllm.entrypoints.serve.exception_handling.error_response import create_error_response
    from vllm.renderers.params import ChatParams
    from vllm.v1.engine.input_processor import InputProcessor

    b = io.BytesIO()
    Image.new("RGB", (64, 64), "red").save(b, "PNG")
    seen = []

    class Listener(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            self.send_response(302 if self.path == "/away" else 200)
            if self.path == "/away":
                self.send_header("Location", "/inner.png")
            self.end_headers()
            if self.path != "/away":
                self.wfile.write(b.getvalue())

        def log_message(self, *a):
            pass

    class Server(http.server.ThreadingHTTPServer):
        def get_request(self):
            c = super().get_request()
            seen.append("connection")  # https would come here and never send a request
            return c

    server = Server(("127.0.0.1", 0), Listener)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    at = f"127.0.0.1:{server.server_port}"
    path = os.path.join(os.environ["NC95_VLLM_MODEL"], "config.json")
    data = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

    loop = asyncio.new_event_loop()

    def ask(ip, name, url, role="user", **kw):
        for way in ("sync", "async"):
            seen.clear()
            chat = [[{"role": "user", "content": "?"}] * (role != "user") + [{"role": role, "content": [
                {"type": "image_url", "image_url": {"url": url}, **kw}, {"type": "text", "text": "?"}]}]]
            code, text = 200, ""
            try:
                r = ip.renderer
                loop.run_until_complete(r.render_chat_async(chat, ChatParams())) if way == "async" else r.render_chat(chat, ChatParams())
            except Exception as e:  # noqa: BLE001 (the refusal is the case)
                err = create_error_response(e).error
                code, text = err.code, err.message
            loop.run_until_complete(asyncio.sleep(0.1))  # a fetch left behind would come now
            say(f"{name} {way}", code=code, text=text[:300], seen=list(seen))

    ip = InputProcessor(EngineArgs(model=os.environ["NC95_VLLM_MODEL"], **kwargs).create_engine_config())
    for name, url in (("data", data), ("http", f"http://{at}/a.png"), ("https", f"https://{at}/a.png"), ("capitals", f"HTTP://{at}/a.png"),
                      ("space", f" http://{at}/a.png"), ("file", f"file://{path}")):
        ask(ip, name, url)
    for role in ("tool", "assistant", "system", "developer"):
        ask(ip, role, f"http://{at}/a.png", role)
    ask(ip, "named by the client", f"http://{at}/a.png", uuid="x")
    kwargs["allowed_media_domains"] = ["127.0.0.1"]
    ip = InputProcessor(EngineArgs(model=os.environ["NC95_VLLM_MODEL"], **kwargs).create_engine_config())
    for name, url in (("named host", f"http://{at}/a.png"), ("redirect", f"http://{at}/away"),
                      ("other host", f"http://localhost:{server.server_port}/a.png"), ("named, file", f"file://{path}")):
        ask(ip, name, url)
    server.shutdown()


def main():
    import numpy as np
    import torch
    from mistral_common.protocol.instruct.chunk import ImageChunk
    from PIL import Image
    from vllm import EngineArgs, SamplingParams

    def say(name, **kw):
        print("CASE " + json.dumps({"name": name, **kw}), flush=True)

    if sys.argv[1:] == ["urls"]:
        urls(json.loads(os.environ["NC95_VLLM_LLM_KWARGS"]), say)
        return
    config = EngineArgs(model=os.environ["NC95_VLLM_MODEL"], **json.loads(os.environ["NC95_VLLM_LLM_KWARGS"])).create_engine_config()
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
    from vllm.multimodal import MULTIMODAL_REGISTRY

    if config.model_config.is_multimodal_model:
        say("limit", images=MULTIMODAL_REGISTRY.create_processor(config.model_config).info.allowed_mm_limits["image"])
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
    ask("32", [image(i, 64, 64) for i in range(32)] + [text])
    ask("33", [image(i, 64, 64) for i in range(33)] + [text])

    def nan(eng):
        eng["mm_kwargs"]["image"][0]["images"].data.view(torch.float32)[0, 5, 5] = float("nan")

    ask("nan", [image(9, 64, 64), text], nan)
    ask("ids", [text], lambda eng: eng["prompt_token_ids"].append(10))


if __name__ == "__main__":
    main()
