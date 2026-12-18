"""Detect repeating, completed tool exchanges in the current DeepSeek request.

Use the normalized transcript, never a global set or a KV slot. A client can
move a conversation between slots or reuse a slot for a different user.
"""
from __future__ import annotations

import hashlib
import json
import re

KEY = "_local_ds_tool_loop"
MAX_PERIOD = 4
_MAX_ROWS = 64
_MAX_CALLS = 16
_MAX_TEXT = 256 << 10
_SHELL = {"exec_command", "shell_command", "run_command"}
# Only strip an execution envelope. Preserve the command's stdout, stderr,
# return code, numbers in its output and JSON fields that may denote progress.
_TIMING = re.compile(
    r"\A(?:Chunk ID: [\w.-]+\r?\n)?Wall time: [0-9.]+ seconds?\r?\n"
    r"(?=Process exited with code |Process running with session ID |Output:)"
)
_POLL = re.compile(r"(?:^|[._-])(?:poll|wait|watch|status|progress|sleep|heartbeat|wait_for|wait_agent)(?:$|[._-])", re.I)
_CHECK = re.compile(
    r"(?i)\b(?:start-sleep|wait-process|get-process|get-job|wait-job|nvidia-smi|tasklist|sleep|"
    r"tail\s+-[a-z]*f|jobs|uptime|poll|progress|heartbeat|hasexited)\b"
)


def fingerprint(name, args):
    """Canonical argument order. Never combine different namespaces or paths."""
    data = json.dumps(args, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return hashlib.sha256((name + "\0" + data).encode("utf-8", "surrogatepass")).hexdigest()


def _polling(tool, args):
    if tool == "write_stdin":
        return not args.get("chars")
    if tool in ("clock", "curr_time", "list_agents") or _POLL.search(tool):
        return True
    if tool in _SHELL:
        cmd = args.get("cmd", args.get("command"))
        return isinstance(cmd, str) and bool(_CHECK.search(cmd[:8192]))
    return False


def _result(tool, value):
    if isinstance(value, list):
        # Opaque media references can resolve to different pixels on each use.
        if not all(isinstance(x, dict) and x.get("type") in ("text", "input_text", "output_text")
                   and isinstance(x.get("text"), str) for x in value):
            return None
        if sum(len(x["text"]) for x in value) > _MAX_TEXT:
            return None
        value = "\n".join(x["text"] for x in value)
    if not isinstance(value, str) or len(value) > _MAX_TEXT:
        return None
    if tool in _SHELL:
        value = _TIMING.sub("", value, count=1)
    return hashlib.sha256(value.encode("utf-8", "surrogatepass")).digest()


def _rounds(rows):
    """Newest first, with one complete result per call. Never cross fresh instructions."""
    i = len(rows)
    floor = max(0, i - _MAX_ROWS)
    for _ in range(2 * MAX_PERIOD):
        end = i
        while i > floor and rows[i - 1].get("role") == "tool":
            i -= 1
        if i <= floor or i == end or end - i > _MAX_CALLS:
            return
        assistant = rows[i - 1]
        calls = assistant.get("tool_calls")
        if assistant.get("role") != "assistant" or not isinstance(calls, list) or len(calls) != end - i:
            return
        group = {}
        for call, result in zip(calls, rows[i:end]):
            fn = call.get("function") if isinstance(call, dict) else None
            if not isinstance(fn, dict):
                return
            name, args = fn.get("name"), fn.get("arguments")
            if not isinstance(name, str) or not name or not isinstance(args, dict):
                return
            try:
                key = fingerprint(name, args)
            except (TypeError, ValueError, RecursionError):
                return
            if key in group:
                return  # ambiguous pairing
            tool = name.rsplit(".", 1)[-1]
            output = None if _polling(tool, args) else _result(tool, result.get("content"))
            group[key] = output
        yield group
        i -= 1


def blocked_calls(rows):
    """Two identical completed cycles are enough evidence to filter a third.

    Check one-call loops, parallel groups and alternation (A,B,A,B). Only
    filter the actual repeated calls. Other calls can advance the task.
    """
    if len(rows) < 4 or rows[-1].get("role") != "tool":
        return ()
    groups = list(_rounds(rows))
    blocked = set()
    for period in range(1, min(MAX_PERIOD, len(groups) // 2) + 1):
        recent, older = groups[:period], groups[period:2 * period]
        if period > 1 and any(a.keys() != b.keys() for a, b in zip(recent, older)):
            continue
        for a, b in zip(recent, older):
            blocked.update(k for k, value in a.items() if value is not None and b.get(k) == value)
    return tuple(sorted(blocked))


def reminder(korean, retry=False):
    if korean:
        prefix = "방금 제안한 중복 호출은 실행되지 않았습니다. " if retry else ""
        return prefix + ("같은 도구 요청에서 이미 같은 결과를 받았습니다. 그 호출을 반복하지 마세요. "
                         "확인된 결과를 활용해 필요한 다른 작업을 하거나, 답변과 남은 한계를 알려 주세요.")
    prefix = "The last duplicate call was withheld and did not run. " if retry else ""
    return prefix + ("An identical tool request has already returned the same result. Do not repeat it. "
                     "Use the available results to take a different necessary step or answer and state any remaining blocker.")


def retry_ids(tokenizer, korean):
    from serve.models.deepseek41 import enc
    note = enc.eos_token + enc.SYSTEM_SP_TOKEN + reminder(korean, retry=True)
    return tokenizer.encode(note + enc.ASSISTANT_SP_TOKEN + enc.thinking_end_token, parse_special=True)


def notice(korean):
    if korean:
        return "같은 결과가 반복되어 중복 도구 호출을 중단했습니다. 추가 실행은 하지 않았습니다."
    return "I stopped a repeated tool call because the same result had already been returned."
