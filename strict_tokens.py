"""Full chat length fitting and server-side token ID checks for multi-turn runs."""
from collections import Counter
from collections.abc import Mapping
import json
import logging


def prompt_target(turn, first, followup, output):
    """AISBench turn IDs start at zero."""
    return first + turn * (followup + output)


def render_prompt_ids(tokenizer, messages, template_kwargs):
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, **template_kwargs)
    return list(rendered["input_ids"] if isinstance(rendered, Mapping) else rendered)


def first_difference(left, right):
    return next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                min(len(left), len(right)))


def fit_prompt(tokenizer, messages, target, template_kwargs):
    """Change only the last user text, measuring the complete rendered prompt."""
    if not messages or messages[-1]["role"] != "user":
        raise ValueError("Strict mode requires a final user message")
    current = messages[-1]
    text = current["content"]

    def measure(candidate):
        current["content"] = candidate
        return len(render_prompt_ids(tokenizer, messages, template_kwargs))

    size = measure(text)
    if size == target:
        return
    ids = tokenizer.encode(text, add_special_tokens=False)
    # Re-render after each edit: decoding, whitespace stripping and merges at
    # template boundaries can change the number of tokens.
    cut = min(len(ids), len(ids) + target - size)
    cut = max(1, cut)
    for _ in range(12):
        candidate = text if cut == len(ids) else tokenizer.decode(
            ids[:cut], clean_up_tokenization_spaces=False).rstrip("\ufffd")
        if candidate.strip():
            remaining = target - measure(candidate)
            if remaining == 0:
                return
            if remaining > 0:
                for pad in (" x", " 1", "."):
                    if measure(candidate + pad * remaining) == target:
                        return
            cut -= max(1, -remaining)
        else:
            cut -= 1
        if cut < 1:
            break
    raise ValueError(f"无法将完整 prompt 调整到 {target} tokens，请检查模板、历史长度及输入预算")


def valid_ids(ids):
    return isinstance(ids, list) and all(type(i) is int and i >= 0 for i in ids)


def decode_ids(tokenizer, ids):
    """Best-effort text for logging; never let diagnostics fail the run."""
    if not valid_ids(ids):
        return None
    try:
        return tokenizer.decode(ids, clean_up_tokenization_spaces=False)
    except Exception:
        return None


def add_content_details(check, tokenizer, expected_prompt, trace, previous):
    check["expected_prompt_content"] = decode_ids(tokenizer, expected_prompt)
    check["prompt_content"] = decode_ids(tokenizer, trace.prompt)
    check["generation_content"] = decode_ids(tokenizer, trace.generated)
    if previous is not None:
        check["history_content"] = decode_ids(tokenizer, previous)
    return check


class TokenTrace:
    """Accumulate one vLLM response, including the initial and final SSE chunks."""

    def __init__(self):
        self.prompt = None
        self.generated = []
        self.usage = {}

    def observe(self, data):
        prompt = data.get("prompt_token_ids")
        if prompt is not None:
            self.prompt = prompt if valid_ids(prompt) else None
        for choice in data.get("choices", []):
            delta = choice.get("token_ids")
            if delta is not None and self.generated is not None:
                if not valid_ids(delta) or choice.get("index", 0) != 0:
                    self.generated = None
                else:
                    self.generated.extend(delta)
        if isinstance(data.get("usage"), dict):
            self.usage = data["usage"]

    def check(self, target, output_len, previous):
        prompt_count = self.usage.get("prompt_tokens")
        output_count = self.usage.get("completion_tokens")
        errors = []
        for field, count, ids, expected in (
            ("prompt", prompt_count, self.prompt, target),
            ("completion", output_count, self.generated, output_len),
        ):
            if type(count) is not int or count != expected:
                errors.append(f"usage.{field}_tokens={count!r}, expected {expected}")
            if not ids or len(ids) != expected:
                errors.append(f"{field} token IDs: got {len(ids or [])}, expected {expected} "
                              "(check return_token_ids and proxy)")
        matched = None
        if previous is not None:
            if previous and self.prompt:
                matched = next((i for i, (a, b) in enumerate(zip(previous, self.prompt)) if a != b),
                               min(len(previous), len(self.prompt)))
                if matched != len(previous):
                    errors.append(f"history first mismatch at token index {matched} (zero-based)")
            else:
                errors.append("missing token IDs for history check")
        return dict(target=target, prompt_tokens=prompt_count, completion_tokens=output_count,
                    history_tokens=len(previous) if previous is not None else None,
                    matched_tokens=matched, errors=errors)

    def check_tokens(self, expected_prompt, output_len, previous):
        """Compare one response with the locally rendered prompt and expected output length."""
        prompt_count = self.usage.get("prompt_tokens")
        output_count = self.usage.get("completion_tokens")
        expected_len = len(expected_prompt)
        prompt_len = len(self.prompt) if self.prompt is not None else 0
        generated_len = len(self.generated) if self.generated is not None else 0
        errors = []
        if type(prompt_count) is not int or prompt_count != expected_len:
            errors.append(f"usage.prompt_tokens={prompt_count!r}, expected local prompt tokens={expected_len}")
        if not valid_ids(self.prompt):
            errors.append(f"prompt token IDs: got {prompt_len}, expected {expected_len} "
                          "(check return_token_ids and proxy)")
        elif self.prompt != expected_prompt:
            index = first_difference(expected_prompt, self.prompt)
            expected_id = expected_prompt[index] if index < len(expected_prompt) else None
            actual_id = self.prompt[index] if index < len(self.prompt) else None
            errors.append(
                f"prompt token IDs differ from local render at token index {index} (zero-based; "
                f"expected_len={expected_len}, actual_len={prompt_len}, "
                f"expected_id={expected_id}, actual_id={actual_id})")
        if type(output_count) is not int or output_count != output_len:
            errors.append(f"usage.completion_tokens={output_count!r}, expected output_len={output_len}")
        if not valid_ids(self.generated) or generated_len != output_len:
            errors.append(f"completion token IDs: got {generated_len}, expected output_len={output_len} "
                          "(check return_token_ids and proxy)")
        matched = None
        if previous is not None:
            if previous and valid_ids(self.prompt):
                matched = first_difference(previous, self.prompt)
                if matched != len(previous):
                    prev_prompt_len = max(0, len(previous) - output_len)
                    prev_output_len = len(previous) - prev_prompt_len
                    if matched < prev_prompt_len:
                        where = f"inside previous prompt at offset {matched}/{prev_prompt_len}"
                    else:
                        where = (f"inside previous generated answer at offset "
                                 f"{matched - prev_prompt_len}/{prev_output_len}")
                    expected_id = previous[matched] if matched < len(previous) else None
                    actual_id = self.prompt[matched] if matched < len(self.prompt) else None
                    errors.append(
                        f"history prefix mismatch at token index {matched} (zero-based; "
                        f"matched {matched}/{len(previous)} history tokens; {where}; "
                        f"expected_id={expected_id}, actual_id={actual_id}, "
                        f"current_prompt_len={len(self.prompt)})")
            else:
                errors.append(
                    "missing token IDs for history check: "
                    f"previous_ids={'missing' if not previous else len(previous)}, "
                    f"current_prompt_ids={'missing' if not valid_ids(self.prompt) else len(self.prompt)}")
        return dict(expected_prompt_tokens=expected_len, prompt_tokens=prompt_count,
                    prompt_token_ids=prompt_len, expected_completion_tokens=output_len,
                    completion_tokens=output_count, generated_token_ids=generated_len,
                    history_tokens=len(previous) if previous is not None else None,
                    matched_tokens=matched, errors=errors)


def _read_rows(path, stats, label):
    turns = Counter()
    rows = []
    seen = set()
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            uid, turn = row.get("uuid"), row.get("turn_id")
            if not uid or type(turn) is not int or turn < 0 or (uid, turn) in seen:
                raise RuntimeError(f"{label}发现无效或重复的会话轮次 {uid}/{turn}")
            seen.add((uid, turn))
            turns[turn] += 1
            rows.append(row)
    if (len(seen) != stats["expected_requests"] or turns[0] != stats["sessions"]
            or any(turn and (uid, turn - 1) not in seen for uid, turn in seen)):
        raise RuntimeError(f"{label}的会话或轮次不完整，实际 {len(seen)} 条，预期 {stats['expected_requests']} 条")
    return rows, turns


def _span(values):
    if not values:
        return "N/A"
    low, high = min(values), max(values)
    return str(low) if low == high else f"{low}..{high}"


def verify_run(path, stats, first, followup, output):
    """Fail closed if AISBench returns success but drops a row or a validation."""
    rows, turns = _read_rows(path, stats, "严格校验")
    failures = 0
    for row in rows:
        uid, turn = row["uuid"], row["turn_id"]
        check = (row.get("extra_perf_data") or {}).get("strict_tokens") or {}
        target = prompt_target(turn, first, followup, output)
        history = target - followup if turn else None
        if (row.get("success") is not True or check.get("errors") != []
                or check.get("prompt_tokens") != target or check.get("completion_tokens") != output
                or check.get("history_tokens") != history or check.get("matched_tokens") != history):
            failures += 1
            if failures <= 10:
                logging.error(
                    "Strict token check FAILED session=%s turn=%d "
                    "expected_input=%d actual_prompt_tokens=%s "
                    "expected_output=%d actual_completion_tokens=%s "
                    "expected_history=%s recorded_history=%s matched_history=%s errors=%s details=%s",
                    uid, turn + 1, target, check.get("prompt_tokens"),
                    output, check.get("completion_tokens"),
                    history, check.get("history_tokens"), check.get("matched_tokens"),
                    check.get("errors"), check or "missing validation")
    if failures:
        raise RuntimeError(f"严格 token 校验失败 {failures}/{len(rows)}，请检查 {path}")
    for turn, count in sorted(turns.items()):
        target = prompt_target(turn, first, followup, output)
        logging.info("Strict token check PASS turn=%d requests=%d prompt=%d output=%d history=%s",
                     turn + 1, count, target, output, target - followup if turn else "N/A")


def verify_token_data(path, stats, mode, output_len):
    """Log per-turn expected/actual tokens for debugging; never fails the run."""
    try:
        source = path.open(encoding="utf-8")
    except OSError as error:
        logging.warning("Token 校验无法读取详情 %s: %s", path, error)
        return
    rows, turns, seen, skipped = [], Counter(), set(), 0
    with source:
        for line in source:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                skipped += 1
                continue
            uid, turn = row.get("uuid"), row.get("turn_id")
            if not uid or type(turn) is not int or turn < 0 or (uid, turn) in seen:
                skipped += 1
                continue
            seen.add((uid, turn))
            turns[turn] += 1
            rows.append(row)
    if skipped:
        logging.warning("Token 校验忽略 %d 条无效或重复记录", skipped)
    if (len(seen) != stats["expected_requests"] or turns[0] != stats["sessions"]
            or any(turn and (uid, turn - 1) not in seen for uid, turn in seen)):
        logging.warning(
            "Token 校验的会话或轮次不完整：实际记录=%d，预期请求=%s，实际会话=%s，预期会话=%s "
            "（仅用于调试）", len(seen), stats["expected_requests"], turns[0], stats["sessions"])

    by_key = {(row["uuid"], row["turn_id"]): row for row in rows}
    checks = {key: row.get("extra_perf_data") or {} for key, row in by_key.items()}
    fields = ("expected_prompt_tokens", "prompt_tokens", "prompt_token_ids",
              "expected_completion_tokens", "completion_tokens", "generated_token_ids")
    failures = 0
    failed_turns = Counter()
    summary = {}
    for (uid, turn), data in checks.items():
        check = data.get("token_check") or {}
        errors = check.get("errors")
        issues = list(errors) if isinstance(errors, list) else []
        if not check:
            issues.append("missing extra_perf_data.token_check")
        elif not isinstance(errors, list):
            issues.append(f"invalid token_check.errors={errors!r}")
        if check:
            for field in fields:
                if type(check.get(field)) is not int:
                    issues.append(f"{field}={check.get(field)!r} is not an integer")
            if all(type(check.get(field)) is int for field in fields):
                if check["expected_prompt_tokens"] != check["prompt_tokens"]:
                    issues.append(
                        f"input mismatch: expected_prompt_tokens={check['expected_prompt_tokens']} "
                        f"!= usage.prompt_tokens={check['prompt_tokens']}")
                if check["prompt_tokens"] != check["prompt_token_ids"]:
                    issues.append(
                        f"input mismatch: usage.prompt_tokens={check['prompt_tokens']} "
                        f"!= len(prompt_token_ids)={check['prompt_token_ids']}")
                if check["expected_completion_tokens"] != output_len:
                    issues.append(
                        f"output mismatch: expected_completion_tokens="
                        f"{check['expected_completion_tokens']} != output_len={output_len}")
                if check["completion_tokens"] != output_len:
                    issues.append(
                        f"output mismatch: usage.completion_tokens={check['completion_tokens']} "
                        f"!= output_len={output_len}")
                if check["generated_token_ids"] != output_len:
                    issues.append(
                        f"output mismatch: len(choices[0].token_ids)={check['generated_token_ids']} "
                        f"!= output_len={output_len}")
        expected_history = None
        if mode == "every":
            if turn == 0:
                if check.get("history_tokens") is not None or check.get("matched_tokens") is not None:
                    issues.append(
                        f"first turn should have no history, got history_tokens="
                        f"{check.get('history_tokens')}, matched_tokens={check.get('matched_tokens')}")
            else:
                previous = (checks.get((uid, turn - 1)) or {}).get("token_check") or {}
                if (type(previous.get("prompt_tokens")) is int
                        and type(previous.get("completion_tokens")) is int):
                    expected_history = previous["prompt_tokens"] + previous["completion_tokens"]
                if expected_history is None:
                    issues.append("cannot compute expected history from previous turn check")
                else:
                    if check.get("history_tokens") != expected_history:
                        issues.append(
                            f"history expected {expected_history} tokens (previous prompt+completion) "
                            f"but recorded history_tokens={check.get('history_tokens')}")
                    if check.get("matched_tokens") != expected_history:
                        issues.append(
                            f"history matched {check.get('matched_tokens')}/{expected_history} tokens")
        else:
            if check.get("history_tokens") is not None or check.get("matched_tokens") is not None:
                issues.append(
                    f"mode {mode} should not record history prefix check, got history_tokens="
                    f"{check.get('history_tokens')}, matched_tokens={check.get('matched_tokens')}")
        success = by_key[(uid, turn)].get("success")
        if success is not True:
            issues.append(f"request success={success!r}")
        if issues:
            failures += 1
            failed_turns[turn] += 1
            if failures <= 10:
                history_text = "N/A"
                if mode == "every" and turn:
                    history_text = (f"expected={expected_history} recorded={check.get('history_tokens')} "
                                    f"matched={check.get('matched_tokens')}/{expected_history}")
                logging.error(
                    "Token check FAILED session=%s turn=%d "
                    "input expected=%s actual_usage=%s actual_prompt_ids=%s "
                    "output expected=%s actual_usage=%s actual_generated_ids=%s "
                    "history %s issues=%s "
                    "expected_input_content=%s actual_input_content=%s "
                    "actual_output_content=%s history_content=%s",
                    uid, turn + 1,
                    check.get("expected_prompt_tokens"), check.get("prompt_tokens"),
                    check.get("prompt_token_ids"), check.get("expected_completion_tokens"),
                    check.get("completion_tokens"), check.get("generated_token_ids"),
                    history_text, issues,
                    check.get("expected_prompt_content"), check.get("prompt_content"),
                    check.get("generation_content"), check.get("history_content"))
        bucket = summary.setdefault(turn, {key: [] for key in (
            "expected_prompt_tokens", "prompt_tokens", "prompt_token_ids",
            "expected_completion_tokens", "completion_tokens", "generated_token_ids",
            "matched_tokens", "history_tokens")})
        for key in bucket:
            if type(check.get(key)) is int:
                bucket[key].append(check[key])

    for turn, numbers in sorted(summary.items()):
        status = "PASS" if not failed_turns[turn] else "FAIL"
        history = "history=N/A"
        if mode == "every" and turn:
            history = (f"history matched={_span(numbers['matched_tokens'])}/"
                       f"{_span(numbers['history_tokens'])}")
        logging.info(
            "Token check %s turn=%d requests=%d failed=%d/%d "
            "input expected=%s actual_usage=%s prompt_ids=%s "
            "output expected=%s actual_usage=%s generated_ids=%s %s",
            status, turn + 1, turns[turn], failed_turns[turn], turns[turn],
            _span(numbers["expected_prompt_tokens"]), _span(numbers["prompt_tokens"]),
            _span(numbers["prompt_token_ids"]), _span(numbers["expected_completion_tokens"]),
            _span(numbers["completion_tokens"]), _span(numbers["generated_token_ids"]),
            history)
    if failures:
        logging.warning("Token 校验发现 %d/%d 条不一致（仅用于调试，不影响测试结果）",
                        failures, len(rows))
