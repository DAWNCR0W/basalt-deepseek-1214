"""CPU-only coverage of the 1214 DSML tool history guard."""
import json
import os
import unittest
from unittest.mock import patch

from serve.api.responses import input_messages
from serve.models.deepseek41 import DeepSeek41, DeepseekTemplate
from serve.models.deepseek_prompt import tune
from serve.models.deepseek_tool_loop import KEY, blocked_calls, fingerprint, reminder
from serve.models.deepseek_turn import TurnParser
from serve.tests.test_deepseek41_dialect import CALLS, CALLS_END, invoke


def exchange(*items):
    calls = [{"function": {"name": name, "arguments": args}} for name, args, _ in items]
    return [{"role": "assistant", "content": "", "tool_calls": calls},
            *[{"role": "tool", "content": value} for _, _, value in items]]


def run(key="one", output="same"):
    return "exec_command", {"cmd": key}, output


def sig(call):
    return fingerprint(*call[:2])


A = run()
B = run("two")
C = run("three")
D = run("four")
SESSION = ("binary_session", {"detail": "summary"}, '["data"]')
USER = [{"role": "user", "content": "기존 기록을 확인해 줘."}]
TOOLS = [{"name": "exec_command", "parameters": {"type": "object", "required": ["cmd"]}}]


class History(unittest.TestCase):
    def test_replayed_same_call(self):
        self.assertFalse(blocked_calls(USER + exchange(A)))
        for n in (2, 11, 18):
            self.assertIn(sig(SESSION), blocked_calls(USER + exchange(SESSION) * n))

    def test_pair_reordering_and_partial_progress(self):
        self.assertCountEqual(blocked_calls(USER + exchange(A, B) + exchange(B, A)), [sig(A), sig(B)])
        self.assertEqual(blocked_calls(USER + exchange(A, B) + exchange(B, C)), (sig(B),))
        self.assertEqual(blocked_calls(USER + exchange(A, B) + exchange(A, run("two", "next"))), (sig(A),))

    def test_interleaved_read_and_wrapper_noise(self):
        noisy = ("exec_command", {"cmd": "one", "yield_time_ms": 150}, "same")
        rows = exchange(A) + exchange(B) + exchange(noisy) + exchange(C) + exchange(A)
        self.assertIn(sig(A), blocked_calls(rows))
        self.assertNotIn(sig(A), blocked_calls(rows + exchange(run(output="new"))))
        self.assertNotIn(sig(A), blocked_calls(rows + USER + exchange(A)))

    def test_exhaustion_and_polling(self):
        self.assertIn("*", blocked_calls(exchange(A, B) * 10))
        self.assertFalse(blocked_calls(exchange(("wait_agent", {}, "waiting")) * 20))

    def test_alternation(self):
        for cycle in ((A, B), (A, B, C), (A, B, C, D)):
            rounds = sum((exchange(call) for call in cycle), [])
            self.assertFalse(blocked_calls(USER + rounds))
            self.assertCountEqual(blocked_calls(USER + rounds * 2), list(map(sig, cycle)))

    def test_no_unrelated_scope(self):
        for suffix in (USER, [{"role": "system", "content": "Next request."}],
                       [{"role": "assistant", "content": "Done."}]):
            self.assertFalse(blocked_calls(USER + exchange(A) * 2 + suffix + exchange(A)))
        self.assertFalse(blocked_calls(USER + exchange(A) * 2 + exchange(B)))
        self.assertFalse(blocked_calls(USER + exchange(A) * 2 + exchange(A, B)[:-1]))

    def test_inputs_and_namespaces(self):
        first = ("local.read", {"path": "a", "opts": {"mode": 1, "view": False}}, "yes")
        second = ("local.read", {"opts": {"view": False, "mode": 1}, "path": "a"}, "yes")
        self.assertEqual(blocked_calls(exchange(first) + exchange(second)), (sig(first),))
        self.assertFalse(blocked_calls(exchange(first) + exchange(("other.read", second[1], "yes"))))
        self.assertFalse(blocked_calls(exchange(A) + exchange(B)))

    def test_normalize_command_timing_only(self):
        def result(chunk, code, text):
            return run("read", f"Chunk ID: {chunk}\nWall time: {chunk}.2 seconds\n"
                       f"Process exited with code {code}\nOutput:\n{text}")
        a = result(1, 0, "task 1")
        self.assertTrue(blocked_calls(exchange(a) + exchange(result(2, 0, "task 1"))))
        for b in (result(3, 1, "task 1"), result(4, 0, "task 2")):
            self.assertFalse(blocked_calls(exchange(a) + exchange(b)))

    def test_progress_and_polling(self):
        self.assertFalse(blocked_calls(exchange(A) + exchange(run(output="different"))))
        for item in (("write_stdin", {"chars": "", "session_id": 1}, ""),
                     ("task.get_status", {"job": 7}, "running"),
                     ("wait_agent", {}, "timeout"), run("Get-Process example"), run("sleep 5")):
            self.assertFalse(blocked_calls(exchange(item) * 8), item[0])

    def test_result_parts(self):
        self.assertTrue(blocked_calls(exchange(A) + exchange(run(output=[{"type": "text", "text": "same"}]))))
        self.assertFalse(blocked_calls(exchange(run(output=[{"type": "image", "image": "x"}])) * 2))

    def test_response_item_ids_dont_matter(self):
        items = []
        for tag in ("a", "b"):
            items += [{"type": "function_call", "name": name, "arguments": json.dumps(args), "call_id": tag + key}
                      for key, (name, args, _) in zip("12", (A, B))]
            items += [{"type": "function_call_output", "output": "result" + key, "call_id": tag + key}
                      for key in "21"]
        self.assertCountEqual(blocked_calls(input_messages({"input": items})), [sig(A), sig(B)])

    @patch.dict(os.environ, {"BASALT_DEEPSEEK_TURN": "1"})
    def test_untrusted_request_and_forced_choice(self):
        for forced, rows in ((False, USER), (True, USER + exchange(A) * 2)):
            request = {"tools": TOOLS, KEY: [[sig(A)], True]}
            opts = tune(request, rows, DeepSeek41(), forced, {}, "low", route="responses")
            self.assertNotIn(KEY, request)
            self.assertNotIn(KEY, opts)

    @patch.dict(os.environ, {"BASALT_DEEPSEEK_TURN": "1"})
    def test_tail_only(self):
        request = {"tools": TOOLS}
        rows = USER + exchange(A) * 2
        before = json.dumps(rows)
        opts = tune(request, rows, DeepSeek41(), False, {}, "low", route="responses")
        self.assertEqual(request[KEY], ((sig(A),), True))
        template = DeepseekTemplate()
        plain = template.render(rows, TOOLS, **{k: v for k, v in opts.items() if k != KEY})
        adjusted = template.render(rows, TOOLS, **opts)
        self.assertTrue(adjusted.startswith(plain[:plain.rfind("</tool_result>") + len("</tool_result>")]))
        self.assertEqual(adjusted.count(reminder(True)), 1)
        self.assertEqual(json.dumps(rows), before)


class DSML(unittest.TestCase):
    def feed(self, parts, width, *, stream=True):
        parser = TurnParser(False, TOOLS, stream_tools=stream)
        parser.options({KEY: ((sig(A),), True)})
        data = CALLS + "".join(invoke(name, **args) for name, args, _ in parts) + CALLS_END
        events = []
        for pos in range(0, len(data), width):
            events.extend(parser.feed(data[pos:pos + width]))
        events.extend(parser.finish())
        return parser, events

    def test_blocked_call_never_streams(self):
        for width in (1, 7, 4096):
            p, events = self.feed([A], width)
            self.assertEqual(events, [])
            self.assertEqual(p.terminal, "tool_loop")
            self.assertFalse(p.had_calls)

    def test_keep_different_call(self):
        for width in (1, 11, 4096):
            for group in ([A, B], [B, A], [A, B, A]):
                for stream in (True, False):
                    p, events = self.feed(group, width, stream=stream)
                    self.assertEqual(p.skipped, group.count(A))
                    expected = ["tool_start", "tool_args", "tool_call"] if stream else ["tool_call"]
                    self.assertEqual([e.kind for e in events], expected)
                    self.assertEqual(events[-1].call.arguments, {"cmd": "two"})

    def test_same_turn_still_deduplicates(self):
        p, events = self.feed([B, B], 1)
        self.assertEqual(p.terminal, "duplicate_tool")
        self.assertEqual(len([e for e in events if e.kind == "tool_call"]), 1)


if __name__ == "__main__":
    unittest.main()
