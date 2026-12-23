"""Strict prompt and token-ID validation without a running service."""
import asyncio
import importlib.util
import io
import json
from contextlib import redirect_stderr
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aisbench_test import parse_arguments
from strict_tokens import TokenTrace, fit_prompt, prompt_target, verify_run, verify_token_data


class Tokenizer:
    def encode(self, text, add_special_tokens):
        return list(map(ord, text))

    def decode(self, ids, clean_up_tokenization_spaces):
        return "".join(map(chr, ids))

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking=False):
        text = "".join(m["role"] + ":" + m["content"] for m in messages)
        if add_generation_prompt:
            text += "assistant:"
        if enable_thinking:
            text += "<think>"
        return {"input_ids": self.encode(text, False)}


class StrictTokensTests(unittest.TestCase):
    def test_cli(self):
        self.assertFalse(parse_arguments(["--turns", "2"]).strict_token_length)
        self.assertFalse(parse_arguments(["--turns", "2"]).validate_tokens)
        args = parse_arguments("--turns 3 --strict_token_length --input_len 4096 --output_len 4096".split())
        self.assertEqual(args.turn_input_len, 4096)
        self.assertEqual([prompt_target(i, args.input_len, args.turn_input_len, args.output_len)
                          for i in range(3)], [4096, 12288, 20480])
        for options in ("", "--turns 2 --infer_mode last", "--turns 2 --infer_mode every_with_gt",
                        "--turns 2 --length_min 1 --length_max 3"):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_arguments(["--strict_token_length", *options.split()])
        for options in ("--dataset_type multiturn --validate_tokens --infer_mode last",
                        "--dataset_type multiturn --validate_tokens --infer_mode every_with_gt"):
            with self.subTest(options=options):
                self.assertTrue(parse_arguments(options.split()).validate_tokens)
        combined = parse_arguments("--turns 2 --validate_tokens --strict_token_length".split())
        self.assertTrue(combined.validate_tokens)
        self.assertTrue(combined.strict_token_length)
        self.assertEqual(combined.infer_mode, "every")
        for options in ("--validate_tokens",):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_arguments(options.split())

    def test_only_current_user_message_changes(self):
        tok = Tokenizer()
        messages = [{"role": "user", "content": "a" * 100}]
        fit_prompt(tok, messages, 64, {"enable_thinking": True})
        first = messages[0]["content"]
        self.assertEqual(len(first), 64 - len("user:assistant:<think>"))
        messages += [{"role": "assistant", "content": "reply"}, {"role": "user", "content": "b"}]
        fit_prompt(tok, messages, 128, {"enable_thinking": True})
        self.assertEqual(messages[0]["content"], first)
        self.assertEqual(messages[1]["content"], "reply")
        self.assertTrue(messages[-1]["content"].startswith("b"))
        self.assertEqual(len(tok.apply_chat_template(messages, True, True, True)["input_ids"]), 128)
        with self.assertRaises(ValueError):
            fit_prompt(tok, messages, 3, {})

    def test_streaming_ids_and_real_prefix(self):
        first = TokenTrace()
        first.observe({"prompt_token_ids": [1, 2], "choices": [{"delta": {"role": "assistant"}}]})
        for ids in ([3], [4, 5]):
            first.observe({"choices": [{"token_ids": ids}]})
        first.observe({"usage": {"prompt_tokens": 2, "completion_tokens": 3}, "choices": []})
        self.assertEqual(first.check(2, 3, None)["errors"], [])
        previous = first.prompt + first.generated
        second = TokenTrace()
        second.observe({"prompt_token_ids": [1, 2, 3, 4, 5, 6], "choices": [{"token_ids": [7]}],
                        "usage": {"prompt_tokens": 6, "completion_tokens": 1}})
        self.assertEqual(second.check(6, 1, previous)["matched_tokens"], 5)
        self.assertEqual(second.check(6, 1, previous)["errors"], [])
        second.prompt[3] = 0
        result = second.check(6, 1, previous)
        self.assertEqual(result["matched_tokens"], 3)
        self.assertIn("index 3", result["errors"][0])

    def test_missing_ids_and_bad_usage_fail_even_if_text_looks_correct(self):
        for prompt, generated, count in ((None, [2], 1), ([1], None, 1), ([1], [True], 1),
                                         ([1], [2], None), ([1], [2], 2), ([1], [2, 3], 1)):
            with self.subTest(prompt=prompt, generated=generated, count=count):
                trace = TokenTrace()
                trace.observe({"prompt_token_ids": prompt, "choices": [{"token_ids": generated}],
                               "usage": {"prompt_tokens": count, "completion_tokens": 1}})
                self.assertTrue(trace.check(1, 1, None)["errors"])

    def test_check_tokens_reports_expected_vs_actual_and_history(self):
        trace = TokenTrace()
        trace.observe({"prompt_token_ids": [1, 2, 3],
                       "choices": [{"token_ids": [4, 5]}],
                       "usage": {"prompt_tokens": 3, "completion_tokens": 2}})
        check = trace.check_tokens([1, 2, 3], 2, None)
        self.assertEqual(check["errors"], [])
        self.assertEqual((check["expected_prompt_tokens"], check["prompt_tokens"],
                          check["prompt_token_ids"]), (3, 3, 3))
        self.assertEqual((check["expected_completion_tokens"], check["completion_tokens"],
                          check["generated_token_ids"]), (2, 2, 2))
        self.assertIsNone(check["history_tokens"])
        mismatch = trace.check_tokens([1, 9, 3], 2, None)
        self.assertEqual(mismatch["errors"][0],
                         "prompt token IDs differ from local render at token index 1 "
                         "(zero-based; expected_len=3, actual_len=3, "
                         "expected_id=9, actual_id=2)")
        self.assertTrue(trace.check_tokens([1, 2, 3], 3, None)["errors"])
        trace.prompt = None
        self.assertTrue(trace.check_tokens([1, 2, 3], 2, [1, 2, 3])["errors"])

        following = TokenTrace()
        following.observe({"prompt_token_ids": [1, 2, 3, 4, 5, 6],
                           "choices": [{"token_ids": [7]}],
                           "usage": {"prompt_tokens": 6, "completion_tokens": 1}})
        check = following.check_tokens([1, 2, 3, 4, 5, 6], 1, [1, 2, 3, 4, 5])
        self.assertEqual((check["matched_tokens"], check["history_tokens"], check["errors"]),
                         (5, 5, []))
        following.prompt[3] = 0
        check = following.check_tokens([1, 2, 3, 4, 5, 6], 1, [1, 2, 3, 4, 5])
        self.assertEqual(check["matched_tokens"], 3)
        self.assertIn("index 3", check["errors"][0])

    def test_verify_token_data_by_turn_and_infer_mode(self):
        stats = {"expected_requests": 2, "sessions": 1}

        def row(uid, turn, prompt, completion, history, matched, success=True, errors=None):
            return dict(uuid=uid, turn_id=turn, success=success, extra_perf_data={
                "token_check": dict(expected_prompt_tokens=prompt, prompt_tokens=prompt,
                                    prompt_token_ids=prompt, expected_completion_tokens=2,
                                    completion_tokens=completion, generated_token_ids=completion,
                                    history_tokens=history, matched_tokens=matched,
                                    expected_prompt_content=f"expected-input-{turn}",
                                    prompt_content=f"actual-input-{turn}",
                                    generation_content=f"actual-output-{turn}",
                                    history_content=(f"history-{turn}" if history is not None else None),
                                    errors=[] if errors is None else errors)})

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "details.jsonl"

            def check(rows, mode="every", expected_requests=2, sessions=1):
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                verify_token_data(path, dict(expected_requests=expected_requests, sessions=sessions),
                                  mode, 2)

            good = [row("a", 0, 8, 2, None, None), row("a", 1, 14, 2, 10, 10)]
            with self.assertLogs(level="INFO") as logs:
                check(good[::-1])
            self.assertIn("Token check PASS turn=1 requests=1 failed=0/1 "
                          "input expected=8 actual_usage=8 prompt_ids=8", logs.output[0])
            self.assertIn("input expected=14 actual_usage=14 prompt_ids=14", logs.output[1])
            self.assertIn("history matched=10/10", logs.output[1])
            check([row("a", 0, 8, 2, None, None)], mode="last", expected_requests=1, sessions=1)
            cases = [
                ([row("a", 0, 8, 1, None, None), row("a", 1, 14, 2, 10, 10)], ("FAIL", "FAIL")),
                ([row("a", 0, 8, 2, None, None), row("a", 1, 14, 2, 10, 8)], ("PASS", "FAIL")),
                ([row("a", 0, 8, 2, None, None, success=False),
                  row("a", 1, 14, 2, 10, 10)], ("FAIL", "PASS")),
                ([row("a", 0, 8, 2, None, None), row("a", 1, 14, 2, None, None)], ("PASS", "FAIL")),
            ]
            for bad, statuses in cases:
                with self.subTest(bad=bad), self.assertLogs(level="INFO") as logs:
                    check(bad)
                output = "\n".join(logs.output)
                self.assertIn("Token check FAILED", output)
                self.assertIn(f"Token check {statuses[0]} turn=1", output)
                self.assertIn(f"Token check {statuses[1]} turn=2", output)
                self.assertIn("failed=1/1", output)
                self.assertIn("actual_input_content=actual-input-", output)
                self.assertIn("expected_input_content=expected-input-", output)
                self.assertIn("actual_output_content=", output)
                self.assertIn("不影响测试结果", logs.output[-1])
            with self.assertLogs(level="WARNING") as logs:
                check([row("a", 0, 8, 2, None, None)])
            self.assertIn("会话或轮次不完整", logs.output[0])
            with self.assertLogs(level="WARNING"):
                check([row("a", 0, 8, 2, 0, 0)], mode="last", expected_requests=1, sessions=1)
            with self.assertLogs(level="WARNING"):
                check([row("a", 0, 8, 2, None, None)], expected_requests=2)
            missing = Path(tmp) / "missing.jsonl"
            verify_token_data(missing, stats, "every", 2)

    def test_missing_duplicate_or_mismatched_details_fail_run(self):
        stats = {"expected_requests": 2, "sessions": 1}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "details.jsonl"

            def check(rows):
                path.write_text("".join(json.dumps(r) + "\n" for r in rows))
                verify_run(path, stats, 8, 4, 2)

            rows = [dict(uuid="a", turn_id=i, success=True, extra_perf_data={
                "strict_tokens": dict(prompt_tokens=n, completion_tokens=2, errors=[],
                                      matched_tokens=history, history_tokens=history)})
                    for i, n, history in [(0, 8, None), (1, 14, 10)]]
            check(rows[::-1])
            for bad in (rows[:1], rows[:1] * 2, [rows[0], dict(rows[1], uuid="b")]):
                with self.assertRaises(RuntimeError):
                    check(bad)
            rows[1]["extra_perf_data"]["strict_tokens"]["matched_tokens"] = 8
            with self.assertLogs(level="ERROR"), self.assertRaises(RuntimeError):
                check(rows)


@unittest.skipUnless(importlib.util.find_spec("ais_bench"), "requires the AISBench Python package")
class ChatAdapterTests(unittest.IsolatedAsyncioTestCase):
    async def test_parallel_chats_keep_their_actual_sent_questions(self):
        from ais_bench.benchmark.models.output import RequestOutput
        from aisbench_cache_chat import StrictTokenChat

        tok = Tokenizer()
        with patch("aisbench_cache_chat.AutoTokenizer.from_pretrained", return_value=tok):
            chat = StrictTokenChat(strict_lengths=[64, 32], path="mock", model="mock",
                                   generation_kwargs={}, retry=1)

        async def respond(body, output):
            await asyncio.sleep(0)
            self.assertTrue(body["return_token_ids"])
            ids = tok.apply_chat_template(body["messages"], True, True)["input_ids"]
            await chat.parse_text_response({
                "prompt_token_ids": ids,
                "choices": [{"message": {"content": "ok"}, "token_ids": [111, 107]}],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": 2},
            }, output)
            output.success = True

        async def conversation(uid):
            history = [dict(role="HUMAN", prompt=uid * 64)]
            for turn in range(3):
                output = RequestOutput(True)
                output.uuid, output.turn_id = uid, turn
                await chat.generate(history, 2, output, session=object())
                check = output.extra_perf_data["strict_tokens"]
                self.assertEqual(check["errors"], [])
                self.assertEqual(check["prompt_tokens"], 64 + turn * 34)
                self.assertEqual(output.input[0]["content"], uid * 49)
                history.extend([dict(role="BOT", prompt=output.content), dict(role="HUMAN", prompt=uid * 32)])

        async def render_inline(render, *args):
            return render(*args)

        with patch.object(chat, "text_infer", side_effect=respond), \
                patch("aisbench_cache_chat.asyncio.to_thread", render_inline):
            await asyncio.gather(conversation("a"), conversation("b"))

    async def test_strict_chat_records_token_check_when_combined(self):
        from ais_bench.benchmark.models.output import RequestOutput
        from aisbench_cache_chat import StrictTokenChat

        tok = Tokenizer()
        with patch("aisbench_cache_chat.AutoTokenizer.from_pretrained", return_value=tok):
            chat = StrictTokenChat(strict_lengths=[64, 32], validate_tokens=True,
                                   validate_history=True, path="mock", model="mock",
                                   generation_kwargs={}, retry=1)
        sent = []

        async def respond(body, output):
            self.assertTrue(body["return_token_ids"])
            ids = tok.apply_chat_template(body["messages"], True, True)["input_ids"]
            sent.append(ids)
            await chat.parse_text_response({
                "prompt_token_ids": ids,
                "choices": [{"message": {"content": "ok"}, "token_ids": [111, 107]}],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": 2},
            }, output)
            output.success = True

        async def render_inline(render, *args):
            return render(*args)

        history = [dict(role="HUMAN", prompt="a" * 64)]
        with patch.object(chat, "text_infer", side_effect=respond), \
                patch("aisbench_cache_chat.asyncio.to_thread", render_inline):
            for turn in range(3):
                output = RequestOutput(True)
                output.uuid, output.turn_id = "a", turn
                await chat.generate(history, 2, output, session=object())
                strict = output.extra_perf_data["strict_tokens"]
                check = output.extra_perf_data["token_check"]
                self.assertEqual(strict["errors"], [])
                self.assertEqual(check["errors"], [])
                self.assertEqual(check["expected_prompt_tokens"], len(sent[-1]))
                self.assertEqual(check["prompt_tokens"], len(sent[-1]))
                self.assertEqual(check["prompt_token_ids"], len(sent[-1]))
                self.assertEqual(check["expected_completion_tokens"], 2)
                self.assertEqual(check["completion_tokens"], 2)
                self.assertEqual(check["generated_token_ids"], 2)
                self.assertEqual(check["prompt_content"], tok.decode(sent[-1], False))
                self.assertEqual(check["expected_prompt_content"], tok.decode(sent[-1], False))
                self.assertEqual(check["generation_content"], "ok")
                if turn:
                    self.assertEqual(check["history_tokens"], len(sent[turn - 1]) + 2)
                    self.assertEqual(check["matched_tokens"], len(sent[turn - 1]) + 2)
                else:
                    self.assertIsNone(check["history_tokens"])
                history.extend([dict(role="BOT", prompt=output.content),
                                dict(role="HUMAN", prompt="b" * 32)])

    async def test_validate_chat_records_expected_tokens_and_history(self):
        from ais_bench.benchmark.models.output import RequestOutput
        from aisbench_cache_chat import ValidateTokenChat

        tok = Tokenizer()
        with patch("aisbench_cache_chat.AutoTokenizer.from_pretrained", return_value=tok):
            chat = ValidateTokenChat(validate_tokens=True, validate_history=True, path="mock",
                                     model="mock", generation_kwargs={}, retry=1)
        sent = []

        async def respond(body, output):
            self.assertTrue(body["return_token_ids"])
            ids = tok.apply_chat_template(body["messages"], True, True)["input_ids"]
            sent.append(ids)
            await chat.parse_text_response({
                "prompt_token_ids": ids,
                "choices": [{"message": {"content": "ok"}, "token_ids": [111, 107]}],
                "usage": {"prompt_tokens": len(ids), "completion_tokens": 2},
            }, output)
            output.success = True

        async def render_inline(render, *args):
            return render(*args)

        history = [dict(role="HUMAN", prompt="a" * 8)]
        with patch.object(chat, "text_infer", side_effect=respond), \
                patch("aisbench_cache_chat.asyncio.to_thread", render_inline):
            for turn in range(2):
                output = RequestOutput(True)
                output.uuid, output.turn_id = "a", turn
                await chat.generate(history, 2, output, session=object())
                check = output.extra_perf_data["token_check"]
                self.assertEqual(check["errors"], [])
                self.assertEqual(check["expected_prompt_tokens"], len(sent[-1]))
                self.assertEqual(check["prompt_tokens"], len(sent[-1]))
                self.assertEqual(check["prompt_token_ids"], len(sent[-1]))
                self.assertEqual(check["generated_token_ids"], 2)
                self.assertEqual(check["prompt_content"], tok.decode(sent[-1], False))
                self.assertEqual(check["expected_prompt_content"], tok.decode(sent[-1], False))
                self.assertEqual(check["generation_content"], "ok")
                if turn:
                    self.assertEqual(check["history_tokens"], len(sent[0]) + 2)
                    self.assertEqual(check["history_content"], tok.decode(sent[0] + [111, 107], False))
                    self.assertEqual(check["history_tokens"], len(sent[0]) + 2)
                else:
                    self.assertIsNone(check["history_tokens"])
                history.extend([dict(role="BOT", prompt=output.content),
                                dict(role="HUMAN", prompt="b" * 4)])


if __name__ == "__main__":
    unittest.main()
