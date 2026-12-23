"""AISBench chat adapter that keeps per-request usage in the performance details."""
import asyncio
from contextvars import ContextVar

from ais_bench.benchmark.models import VLLMCustomAPIChat
from transformers import AutoTokenizer

from strict_tokens import (TokenTrace, add_content_details, fit_prompt,
                           prompt_target, render_prompt_ids)


# MultiTurnGenInferencer runs all turns of one conversation in one async task.
_history = ContextVar("strict_chat_history")
_validate_history = ContextVar("validate_chat_history")


class CacheUsageChat(VLLMCustomAPIChat):
    async def _parse_usage(self, json_content, output):
        await super()._parse_usage(json_content, output)
        usage = json_content.get("usage")
        if not isinstance(usage, dict):
            return
        # Keep both counters from the same (last) usage event. AISBench can
        # estimate input_tokens locally when the service omits prompt_tokens.
        details = usage.get("prompt_tokens_details")
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        output.extra_perf_data["cached_tokens"] = cached
        output.extra_perf_data["usage_prompt_tokens"] = usage.get("prompt_tokens")


class StrictTokenChat(CacheUsageChat):
    """Fit live conversations and compare server IDs, isolated per AISBench task."""

    def __init__(self, *, strict_lengths, validate_tokens=False, validate_history=False, **kwargs):
        super().__init__(**kwargs)
        self.first, self.followup = strict_lengths
        self.validate = validate_tokens
        self.validate_history = validate_history
        self.tokenizer = AutoTokenizer.from_pretrained(self.path)

    async def get_request_body(self, input, max_out_len, output, **kwargs):
        body = dict(await super().get_request_body(input, max_out_len, output, **kwargs))
        # MMEngine's dict subclasses expose arbitrary attributes, which makes
        # Transformers mistake a single chat for a batch of conversations.
        messages = [dict(message) for message in body["messages"]]
        output.input = body["messages"] = messages
        if output.turn_id:
            # The native inferencer replays the dataset's original questions.
            # Keep the adjusted questions sent on the wire and append its new reply/question.
            uid, turn, previous_messages, _ = _history.get()
            if uid != output.uuid or turn + 1 != output.turn_id:
                raise RuntimeError("Strict token check lost the preceding conversation turn")
            messages[:-2] = previous_messages
        target = prompt_target(output.turn_id, self.first, self.followup, max_out_len)
        template_kwargs = body.get("chat_template_kwargs", {})
        await asyncio.to_thread(fit_prompt, self.tokenizer, messages, target, template_kwargs)
        if self.validate:
            output.validate_expected_prompt = await asyncio.to_thread(
                render_prompt_ids, self.tokenizer, messages, template_kwargs)
            output.validate_output_len = max_out_len
        body["return_token_ids"] = True
        return body

    async def _parse_usage(self, json_content, output):
        output.token_trace.observe(json_content)
        await super()._parse_usage(json_content, output)

    async def generate(self, input_data, max_out_len, output, **kwargs):
        previous = _history.get()[3] if output.turn_id else None
        trace = output.token_trace = TokenTrace()
        try:
            result = await super().generate(input_data, max_out_len, output, **kwargs)
        finally:
            del output.token_trace
        target = prompt_target(output.turn_id, self.first, self.followup, max_out_len)
        output.extra_perf_data["strict_tokens"] = trace.check(target, max_out_len, previous)
        if self.validate:
            expected = getattr(output, "validate_expected_prompt", None)
            expected_len = getattr(output, "validate_output_len", None)
            for attr in ("validate_expected_prompt", "validate_output_len"):
                if hasattr(output, attr):
                    delattr(output, attr)
            if not isinstance(expected, list) or type(expected_len) is not int:
                raise RuntimeError("Token validation did not capture the rendered prompt")
            history = previous if self.validate_history else None
            output.extra_perf_data["token_check"] = add_content_details(
                trace.check_tokens(expected, expected_len, history),
                self.tokenizer, expected, trace, history)
        history_ids = trace.prompt + trace.generated if trace.prompt and trace.generated else []
        _history.set((output.uuid, output.turn_id, output.input, history_ids))
        return result


class ValidateTokenChat(CacheUsageChat):
    """Compare each request's expected prompt/answer tokens with the server response."""

    def __init__(self, *, validate_tokens=False, validate_history=False, **kwargs):
        super().__init__(**kwargs)
        self.validate = validate_tokens
        self.validate_history = validate_history
        self.tokenizer = AutoTokenizer.from_pretrained(self.path)

    async def get_request_body(self, input, max_out_len, output, **kwargs):
        body = dict(await super().get_request_body(input, max_out_len, output, **kwargs))
        messages = [dict(message) for message in body["messages"]]
        output.input = body["messages"] = messages
        output.validate_expected_prompt = await asyncio.to_thread(
            render_prompt_ids, self.tokenizer, messages,
            body.get("chat_template_kwargs", {}))
        output.validate_output_len = max_out_len
        body["return_token_ids"] = True
        return body

    async def _parse_usage(self, json_content, output):
        output.token_trace.observe(json_content)
        await super()._parse_usage(json_content, output)

    async def generate(self, input_data, max_out_len, output, **kwargs):
        previous = None
        history_error = None
        if self.validate_history and output.turn_id:
            try:
                uid, turn, previous = _validate_history.get()
            except LookupError:
                uid = turn = None
            if uid != output.uuid or turn is None or turn + 1 != output.turn_id:
                previous = None
                history_error = "token check lost the preceding conversation turn"
        trace = output.token_trace = TokenTrace()
        try:
            result = await super().generate(input_data, max_out_len, output, **kwargs)
        finally:
            del output.token_trace
        expected = getattr(output, "validate_expected_prompt", None)
        expected_len = getattr(output, "validate_output_len", None)
        for attr in ("validate_expected_prompt", "validate_output_len"):
            if hasattr(output, attr):
                delattr(output, attr)
        if not isinstance(expected, list) or type(expected_len) is not int:
            raise RuntimeError("Token validation did not capture the rendered prompt")
        history = previous if self.validate_history else None
        check = trace.check_tokens(expected, expected_len, history)
        if history_error:
            check["errors"].append(history_error)
        output.extra_perf_data["token_check"] = add_content_details(
            check, self.tokenizer, expected, trace, history)
        history_ids = trace.prompt + trace.generated if trace.prompt and trace.generated else []
        if self.validate_history:
            _validate_history.set((output.uuid, output.turn_id, history_ids))
        return result
