"""CPU-only image request checks. Uses the real tokenizer, mock image rows and a scripted text engine."""

from __future__ import annotations

import base64
import contextlib
import http.client
import io
from itertools import groupby
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_1214 import arguments, prepare

# Fixed 1x1 PNG fixture. No external requests or access to a user's pictures.
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
DATA = "data:image/png;base64," + PNG


def main() -> None:
    if not __debug__:
        sys.exit("Run without -O so all checks are active")
    args = arguments(sys.argv[1:])
    config, env = prepare(args)
    model = config["models"][0]
    if model["vision"] != "dynamic":
        sys.exit("This test requires --vision dynamic")
    os.environ.update(env)
    with tempfile.TemporaryDirectory(prefix="ds41-vision-check-") as work:
        os.environ["BASALT_CACHE_DIR"] = work
        exercise(model["model"], str(args.engine.expanduser().resolve()))


def exercise(pack: str, binary: str) -> None:
    from serve.server import tokenizer_of
    from serve.engine import modelfile
    from serve.engine.mock import MockEngine
    from serve.engine.vision import EngineVision
    from serve.handler import serve
    from serve.models.deepseek41 import DeepSeek41, DeepseekTemplate, enc
    from serve.service import Service

    cfg = modelfile.model_config(modelfile.ModelSpec(pack, vision="dynamic"), binary)
    assert cfg["vision"]["mode"] == "dynamic" and cfg["args"].count("--vision") == 1
    tok = tokenizer_of(cfg["tokenizer"])
    (pad,) = tok.encode(enc.IMAGE_PLACEHOLDER, parse_special=True)
    rows = 7

    class Scripted(MockEngine):
        encoded = 0

        def encode_images(self, jobs):
            for source, dest in jobs:
                assert source.read_bytes() == base64.b64decode(PNG)
                self.encoded += 1
                dest.write_bytes(b"mock rows")
            return [f"OK {rows} 0 0 1" for _ in jobs]

    engine = Scripted(tok, "", max_context=262144, batch=3)
    stop = tok.encode(enc.eos_token, parse_special=True)
    engine.scripts = [tok.encode("OK", parse_special=False) + stop]
    engine.script = engine.scripts[0]
    vision = EngineVision(cfg["vision"])
    vision.attach(engine)
    service = Service(engine, tok, DeepseekTemplate(), vision=vision, dialect=DeepSeek41())
    service.stop_ids = set(stop)
    service.reasoning_effort = "none"
    chat_image = {"type": "image_url", "image_url": {"url": DATA}}
    chat_text = {"type": "text", "text": "이미지를 설명해 주세요."}
    resp_image = {"type": "input_image", "image_url": DATA}
    resp_text = {"type": "input_text", "text": "이미지를 설명해 주세요."}
    msg_image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG}}
    seen = []

    def send(route, blocks, expected, stream=False):
        body = {"model": "basalt", "stream": stream}
        messages = [{"role": "user", "content": blocks}]
        if route == "responses":
            body.update(input=messages, max_output_tokens=64, reasoning={"effort": "none"})
        else:
            body.update(messages=messages, max_tokens=64)
            if route == "messages":
                body["thinking"] = {"type": "disabled"}
            else:
                body["reasoning_effort"] = "none"
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=20)
        try:
            conn.request("POST", "/v1/" + route, json.dumps(body), {"Content-Type": "application/json"})
            reply = conn.getresponse()
            contents = reply.read()
            assert reply.status == 200, (route, reply.status, contents[:250])
            assert b"OK" in contents and PNG.encode() not in contents, (route, contents[:200])
            assert bool(engine.last_embeddings) == bool(expected), route
            runs = [len(list(group)) for token, group in groupby(engine.last_prompt) if token == pad]
            assert runs == [rows] * expected, (route, expected, runs)
            seen.append(route)
        finally:
            conn.close()

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        server = serve(service, host="127.0.0.1", port=0)
        try:
            send("chat/completions", [chat_text], 0)
            assert engine.encoded == 0
            send("chat/completions", [chat_image, chat_text], 1)
            send("responses", [resp_text, resp_image], 1)
            send("messages", [msg_image, chat_text], 1)
            send("chat/completions", [chat_image, chat_text, chat_image], 2, stream=True)
            send("responses", [resp_image, resp_text], 1, stream=True)
            send("responses", [resp_image, resp_image, resp_text], 2, stream=True)
            send("messages", [chat_text, msg_image], 1, stream=True)
            send("responses", [resp_text], 0)
            assert engine.encoded == 1, "the same PNG should hit the image cache"
        finally:
            server.shutdown()
            server.server_close()
            vision.close()
    print(f"Passed {len(seen)} HTTP requests with real 1214 tokenizer, mock vision rows and text. No inference.")


if __name__ == "__main__":
    main()
