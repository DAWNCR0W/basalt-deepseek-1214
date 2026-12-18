"""Check 1214 reasoning budgets using synthetic replies, a real tokenizer and no GPU."""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import os
import random
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from run_1214 import arguments, prepare


def main() -> None:
    if not __debug__:
        sys.exit("Run without -O so all checks are active")
    args = arguments(sys.argv[1:])
    config, env = prepare(args)
    model = config["models"][0]
    os.environ.update(env)
    from serve.server import tokenizer_of
    from serve.engine import modelfile
    from serve.engine.mock import MockEngine
    from serve.handler import serve
    from serve.models.deepseek41 import DeepSeek41, DeepseekTemplate, enc
    from serve.service import Service

    metadata = modelfile.ModelFile(Path(model["model"]))
    tokenizer = tokenizer_of(modelfile.tokenizer_files(metadata))
    stop = tokenizer.encode(enc.eos_token, parse_special=True)
    assert len(tokenizer.encode(DeepSeek41.reasoning_close, parse_special=True)) == 2
    rng = random.Random(512)
    data = " ".join("".join(rng.choices("abcdefghijklmnoprstuvw", k=9)) for _ in range(5400))
    ids = tokenizer.encode(data, parse_special=False)
    answer = tokenizer.encode("안녕", parse_special=False) + stop
    assert len(ids) > 16400
    engine = MockEngine(tokenizer, "", max_context=262144, batch=3)
    service = Service(engine, tokenizer, DeepseekTemplate(), dialect=DeepSeek41())
    service.stop_ids = set(stop)
    service.reasoning_effort = model["reasoning-effort"]
    service.reasoning_budget_tokens = model["reasoning-budget-tokens"]
    service.answer_room = "auto"
    passed = []

    def run(route, tier, limit, *, cap=28672, extra=None, auto=False, expected=None):
        engine.turns = 0
        engine.scripts = [ids, answer] if limit else [answer, answer]
        engine.script = engine.scripts[0]
        engine.requests.clear()
        request = dict(model="basalt", stream=False)
        prompt = "숫자를 곱하고 검산해 줘."
        if route == "responses":
            request.update(input=prompt, max_output_tokens=cap)
            if tier is not None:
                request["reasoning"] = {"effort": tier}
        else:
            request.update(messages=[dict(role="user", content=prompt)], max_tokens=cap)
            if tier is not None:
                if route == "messages":
                    request["output_config"] = {"effort": tier}
                else:
                    request["reasoning_effort"] = tier
        if not auto:
            request["reasoning_budget_tokens"] = 99999
        request.update(extra or {})
        client = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=20)
        try:
            client.request("POST", "/v1/" + route, json.dumps(request), {"Content-Type": "application/json"})
            response = client.getresponse()
            assert response.status == 200, (route, response.status)
            body = json.loads(response.read())
        finally:
            client.close()
        if route == "responses":
            result = "".join(t["text"] for item in body["output"] if item["type"] == "message"
                             for t in item["content"])
            n = body["usage"]["output_tokens_details"]["reasoning_tokens"]
            assert not any(item.get("content") or item.get("summary")
                           for item in body["output"] if item["type"] == "reasoning")
        elif route == "chat/completions":
            result = body["choices"][0]["message"]["content"]
            n = body["usage"]["completion_tokens_details"]["reasoning_tokens"]
        else:
            result = "".join(t["text"] for t in body["content"] if t["type"] == "text")
            n = 0 if not limit else len(engine.requests[-1][0]) - len(engine.requests[0][0])
        assert result.strip() == "안녕", (route, tier, n, len(result))
        assert 0 <= n <= limit and (limit == 0 or n > 0), (route, tier, n, limit)
        if expected is not None:
            assert expected == n, (route, tier, n, expected)
        passed.append(n)

    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        server = serve(service, host="127.0.0.1", port=0)
        try:
            for tier, n in [("low", 1024), ("medium", 4096), ("high", 8192), ("xhigh", 16384)]:
                run("responses", tier, n, expected=n)
            run("responses", "none", 0)
            run("responses", "low", 512, cap=512, expected=256)
            run("responses", "low", 1024, auto=True)
            run("responses", "xhigh", 4098, auto=True)
            run("responses", None, 73, extra={"reasoning_budget_tokens": 73}, expected=73)
            run("chat/completions", "low", 1024, extra={"_local_level_tokens": 99999}, expected=1024)
            run("chat/completions", "high", 401, extra={"thinking_budget_tokens": 401}, expected=401)
            run("chat/completions", None, 0, extra={"reasoning_budget": 0})
            run("messages", "low", 1024, extra={"thinking": {"type": "enabled", "budget_tokens": 33000}},
                expected=1024)
            run("messages", None, 0, extra={"thinking": {"type": "disabled"}})
            run("responses", None, 16384, expected=16384)
            service.reasoning_effort = "medium"
            run("responses", None, 4096, expected=4096)
            run("chat/completions", None, 4096, extra={"reasoning_budget": -1}, expected=4096)
            run("messages", None, 4096, extra={"thinking": {"type": "enabled", "budget_tokens": 25000}},
                expected=4096)
        finally:
            server.shutdown()
            server.server_close()
    print(f"Passed {len(passed)} scripted HTTP checks with the 1214 tokenizer. No inference.")


if __name__ == "__main__":
    main()
