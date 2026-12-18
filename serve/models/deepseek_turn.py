"""Strict V4.1 turn boundaries for the local engine.

Only a completed invocation is executable. Reasoning, output and DSML are
different languages. A completed tool block is terminal, even without EOS.
"""
from __future__ import annotations

import json
import os
import re

from serve.frontend import Event, ToolCall, hold_back
from serve.models.deepseek_tool_loop import KEY, STOP_TOOLS, fingerprint
from serve.models.deepseek41 import (
    DeepseekParser, CALLS_START, CALLS_END, THINK_END, PARAM_HEAD, enc,
)

_OPEN = enc.thinking_start_token
_GAP = "\n\n"
_DSML = "<" + enc.dsml_token
_DSML_END = "</" + enc.dsml_token
_STRUCTURAL = (_DSML, _DSML_END, "<tool_result>", "</tool_result>",
               "<tool_response>", "</tool_response>", enc.eos_token,
               enc.bos_token, enc.ASSISTANT_SP_TOKEN, enc.USER_SP_TOKEN)
_MARKS = (CALLS_START, _OPEN, THINK_END) + _STRUCTURAL
_STARTS = (_GAP + CALLS_START,) + _MARKS
_PREFACE = re.compile(r"^\s*(?:the user (?:is asking|wants|has requested|asks)|we (?:need to|should|have to) |I (?:should|need to|must) |let.s (?:think|analy[sz]e)|analysis\s*:|(?:用户(?:想要|要求)|使用者(?:要求|想要)|사용자가 (?:요청한 것은|원하는 것은)))", re.I)
_HIT = re.compile("|".join(map(re.escape, _MARKS)))
# A pass boundary can land inside the UTF-8 spelling of a special marker.
# A malformed prefix followed by a restarted reasoning block is never prose.
_BROKEN_CONTROL = re.compile(r"^\s*</?(?:｜D(?:S(?:M(?:L)?)?)?\ufffd|｜DSML｜\s*(?:c|ca|cal|call|calls)\ufffd)")


def _matches(data, rule):
    # Only constraints that are unambiguous without schema resolution.
    kind = rule.get("type")
    if isinstance(kind, str):
        kind = [kind]
    if isinstance(kind, list) and kind:
        typ = {str: "string", dict: "object", list: "array", type(None): "null",
               bool: "boolean", int: "integer", float: "number"}.get(type(data))
        if typ not in kind:
            if not ((typ == "integer" and "number" in kind) or
                    (typ == "number" and "integer" in kind and data.is_integer())):
                return False
    if isinstance(rule.get("enum"), list) and data not in rule["enum"]:
        return False
    return "const" not in rule or data == rule["const"]


class TurnParser(DeepseekParser):
    def __init__(self, thinking=True, tools=None, stream_tools=True):
        # Use the field parser but defer tool streaming until the arguments
        # have ended. Do not execute a prefix of an interrupted command.
        super().__init__(thinking, tools, stream_tools=False)
        self.emit_parts = stream_tools
        self.rules = {x["name"]: x.get("parameters") or {} for x in tools or [] if x.get("name")}
        # A standalone decoder can inspect recorded DSML with no schema.
        # A serving request always supplies options and is closed by default.
        self._decode_only = tools is None
        self.limit = 4
        self.structured = False
        self.verbatim = False
        self.appendix = None
        self._ordinary = False
        self._visible_tail = ""
        self.terminal = ""
        self.turn_signatures = set()
        self.blocked = ()
        self.blocked_ko = False
        self.skipped = 0
        self.duplicates = 0
        self.had_calls = False
        self._pending = ""
        self._sent = False
        self.draft = None
        self._defer = bool(thinking)
        self._fence = False
        self._ticks = 0
        self._inline = False
        self._depth = 0
        self._string = False
        self._escape = False
        self._first = True
        self._fields = set()
        self.reopened = 0
        self.no_reopen = False
        self._closed = False

    def options(self, sampling):
        self._decode_only = False
        if not isinstance(sampling, dict):
            return
        history = sampling.get(KEY)
        if isinstance(history, tuple):
            self.blocked, self.blocked_ko = history
        self.verbatim = bool(sampling.get("_local_verbatim"))
        self._ordinary = bool(sampling.get("_local_prose_hint")) and not self.verbatim
        guide = os.environ.get("BASALT_DEEPSEEK_APPEND")
        plan = sampling.get("_local_answer_plan")
        if (self._ordinary and guide in ("1","2","3","4","5","6","7","8","9") and
                (guide in ("2","4","6","7","8","9") or (plan and plan[0]=="prose") or sampling.get("_local_prose_goal"))):
            from serve.models.deepseek_tail import Appendix
            self.appendix = Appendix(sampling.get("_local_prose_goal",0),int(guide)>=3,int(guide)>=5,
                                     guide in ("7","8") and bool(plan and plan[0]=="difficult"),
                                     int(guide)>=8,sampling.get("_local_prose_blocks",0))
        if sampling.get("parallel_tool_calls") is False:
            self.limit = 1
        fmt = sampling.get("response_format") or (sampling.get("text") or {}).get("format")
        self.structured = isinstance(fmt, dict) and fmt.get("type") in ("json_schema", "json_object")

    def _tick_flush(self):
        if self._ticks:
            if self._ticks >= 3:
                self._fence = not self._fence
                self._inline = False
            elif not self._fence:
                self._inline = not self._inline
            self._ticks = 0

    def _literal(self):
        self._tick_flush()
        return self._string or self._fence or self._inline

    def _write(self, s, out):
        if not s:
            return
        if self.appendix and not self.structured and not self._depth:
            candidate, part = self.appendix.candidate, s
            s = self.appendix.trial(s)
            if (not s and self.draft and self.draft.korean and self.appendix.candidate
                    and not self.appendix.inspect and not self.appendix.matching
                    and not self.appendix.quoted and not self.appendix.code and not self.appendix.inline
                    and self.draft.foreign_candidate(self.appendix.candidate)):
                self.draft.reason = "language"
                self.draft.bad = self.draft.release() + self.appendix.candidate
                self.appendix.candidate = ""
                return
            if self.appendix.outcome:
                if self.draft and self.appendix.outcome in ("repeat_guard", "language_switch") and not s:
                    self.draft.reason = "language" if self.appendix.outcome == "language_switch" else "cycle"
                    self.draft.bad = self.draft.release() + candidate + part
                    return
                self._stop(self.appendix.outcome)
            if not s:
                return
        if self._ordinary:
            self._visible_tail = (self._visible_tail+s)[-128:]
        if self._first and s.strip():
            self._first = False
            self._depth = int(self.structured)
            if not self._depth and s.lstrip()[:1] in ("{", "["):
                self._depth = -1  # count the first opening delimiter below
        if self._ticks or chr(96) in s or self._inline or self._depth:
            for ch in s:
                if self._string:
                    if self._escape:
                        self._escape = False
                    elif ch == "\\":
                        self._escape = True
                    elif ch in '"\r\n':
                        self._string = False
                    continue
                if ch == chr(96):
                    self._ticks += 1
                    continue
                self._tick_flush()
                if ch == "\n":
                    self._inline = False
                if self._fence or self._inline or not self._depth:
                    continue
                if ch in "[{":
                    self._depth = max(0, self._depth) + 1
                elif ch in "]}":
                    self._depth = max(0, self._depth - 1)
                elif ch == '"':
                    self._string = True
        if self.draft is not None:
            if self._inline or self._fence or self._depth or self._ticks or chr(96) in s:
                s = self.draft.literal() + s
            else:
                s = self.draft.feed(s)
            if not s:
                return
        if self._sent or self.structured:
            self._sent = True
            out.append(Event("content", s))
        else:
            # Briefly hold a second, unlabelled preamble. Some generations
            # close the first reasoning span twice, split across tokens.
            self._pending += s
            if self._defer and _BROKEN_CONTROL.match(self._pending):
                if len(self._pending)>4096:
                    self._stop("incomplete_control")
                return
            if len(self._pending) >= 100 or self._fence:
                if self.appendix and self.appendix.early and not self._fence and not self._depth and self._defer:
                    from serve.models.deepseek_tail import Appendix, editorial_prefix
                    preamble = editorial_prefix(self._pending)
                    if preamble is None:
                        return
                    if preamble:
                        rest = self._pending[preamble:]
                        self.appendix = Appendix(self.appendix.goal,True,self.appendix.broad,self.appendix.technical,
                                                 self.appendix.guard,self.appendix.parts)
                        self._pending = self.appendix.trial(rest)
                        self._visible_tail = self._pending[-128:]
                        print("[server] excluded drafting preface before the answer",flush=True)
                if self._defer and len(self._pending) < 1536 and not self._fence and _PREFACE.match(self._pending):
                    return
                self._flush(out)

    def _flush(self, out, trim=False):
        if self.draft is not None:
            self._pending += self.draft.release()
        if self.appendix and self.appendix.candidate:
            self._pending += self.appendix.release()
        if self._defer and _BROKEN_CONTROL.match(self._pending):
            self._pending = ""
        s = self._pending.rstrip("\n") if trim else self._pending
        self._pending = ""
        if s:
            self._sent = True
            out.append(Event("content", s))

    def _stop(self, why):
        self.terminal = why
        self.buf = ""
        self.call = None
        self.state = "content"
        self._pvalue_parts.clear()

    def _content(self, out):
        s = self.buf
        hit = _HIT.search(s)
        keep = hold_back(s, _STARTS)
        if not hit or (keep and hit.start() >= len(s) - keep):
            n = len(s) - keep
            self._write(s[:n], out)
            if self.terminal:
                return False
            self.buf = s[n:]
            return False
        tag = hit.group()
        prefix = s[:hit.start()]
        if tag == CALLS_START and prefix.endswith(_GAP):
            prefix = prefix[:-2]
        self._write(prefix, out)
        if self.terminal:
            return False
        self.buf = s[hit.end():]
        if self._literal():
            if tag == CALLS_START and s[:hit.start()].endswith(_GAP):
                self._write(_GAP, out)
            self._write(tag, out)
            return bool(self.buf)
        if tag == THINK_END:
            # A second closing tag after a complete visible Korean answer
            # often leads into a fresh draft. Never continue a second turn.
            # Fenced examples and structured strings were handled above.
            if (self._ordinary and self._sent and not self._depth and not self.structured and
                    re.search(r"[가-힣][.!?](?:[*_]{1,2})?\s*$", self._visible_tail)):
                self._stop("duplicate_reasoning_end")
                return False
            self._pending = ""
            if not self._sent:
                self._visible_tail = ""
            return bool(self.buf)
        self._flush(out, trim=(tag == CALLS_START or tag in _STRUCTURAL))
        if tag == _OPEN:
            self.reopened += 1
            if self.no_reopen or self.reopened > 2:
                self._stop("reasoning_reopen_limit")
                return False
            self.state = "reasoning"
            return bool(self.buf)
        if tag == CALLS_START and (self.rules or self._decode_only):
            self.state, self.sub, self.block_called = "call", "between", False
            return bool(self.buf)
        # A role boundary or a tool result has to come from the client.
        self._stop("unexpected_control")
        return False

    def _end_call(self, out):
        name = self.call.name
        schema = {} if self._decode_only else self.rules.get(name)
        if not isinstance(schema, dict) or not all(k in self.args for k in (schema.get("required") or [])):
            self._stop("invalid_call")
            return
        properties = schema.get("properties") or {}
        if not isinstance(properties, dict):
            self._stop("invalid_call")
            return
        if schema.get("additionalProperties") is False and not schema.get("patternProperties") and set(self.args).difference(properties):
            self._stop("invalid_call")
            return
        for k, value in self.args.items():
            rule = properties.get(k)
            if isinstance(rule, dict) and not _matches(value, rule):
                self._stop("invalid_call")
                return
        try:
            args = json.dumps(self.args, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            signature = fingerprint(name, self.args, exact=True)
        except (TypeError, ValueError, RecursionError):
            self._stop("invalid_call")
            return
        if self.blocked and (STOP_TOOLS in self.blocked or fingerprint(name, self.args) in self.blocked):
            # No start, argument delta or completed call has been exposed. Keep
            # parsing the group so a different, useful sibling can still run.
            self.skipped += 1
            self.call = None
            self._fields.clear()
            if self.skipped >= 4:
                self._stop("tool_loop")
            return
        if signature in self.turn_signatures:
            self.duplicates += 1
            self.call = None
            self._fields.clear()
            if self.duplicates >= 4:
                self._stop("duplicate_tool")
            return
        self.turn_signatures.add(signature)
        self.had_calls = True
        if self.emit_parts:
            out.append(Event("tool_start", call=self.call))
            out.append(Event("tool_args", args, call=self.call))
        out.append(Event("tool_call", call=ToolCall(name, self.args, id=self.call.id)))
        self.call = None
        self._fields.clear()
        if len(self.turn_signatures) >= self.limit:
            self._stop("tool_group_limit")

    def _call(self, out):
        if self.sub != "value":
            s = self.buf.lstrip()
            if self.sub == "between" and s.startswith(CALLS_END):
                if self.skipped:
                    self._stop("tool_loop")
                elif self.duplicates:
                    self._stop("duplicate_tool")
                else:
                    self._stop("tool_block" if self.had_calls else "invalid_call")
                return False
            if self.sub == "invoke":
                m = PARAM_HEAD.match(s)
                if m:
                    if m.group(1) in self._fields:
                        self._stop("duplicate_field")
                        return False
                    self._fields.add(m.group(1))
        mark = len(out)
        more = super()._call(out)
        if self.terminal:
            return False
        if self.state != "call":
            del out[mark:]
            self._stop("malformed_call")
            return False
        if self.call and not self._decode_only and self.call.name not in self.rules:
            self._stop("unknown_tool")
            return False
        return more

    def feed(self, delta):
        if self.terminal or self._closed:
            return []
        self.buf += delta
        out = []
        while self.buf and not self.terminal:
            if self.state == "reasoning":
                more = self._reasoning(out)
            elif self.state == "content":
                more = self._content(out)
            else:
                more = self._call(out)
            if not more:
                break
        return out

    def finish(self):
        if self._closed:
            return []
        self._closed = True
        out = []
        if self.state == "reasoning":
            if self.buf:
                out.append(Event("reasoning", self.buf))
        elif self.state == "content":
            if self.buf and (self._literal() or not self.buf.lstrip().startswith(("<" + enc.dsml_token, "</" + enc.dsml_token))):
                self._write(self.buf, out)
        # No speculative item is published when the stream ends in a call.
        self.buf = ""
        self._flush(out)
        return out
