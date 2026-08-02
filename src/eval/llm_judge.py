from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from src.utils.seed import DEFAULT_SEED, set_seed

logger = logging.getLogger(__name__)

JUDGE_MODEL = "gemini-3.5-flash-lite"
FALLBACK_JUDGE_MODEL = "gpt-4o-2024-08-06"
PRICE_TABLE_USD_PER_M = {
    "gemini-3.5-flash-lite": (0.0, 0.0),
    "gpt-4o-2024-08-06": (2.50, 10.00),
}
EST_COMPLETION_TOKENS = 120
GEMINI_API_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/" "{model}:generateContent"
)
GEMINI_MIN_CALL_INTERVAL_SECONDS = 3.5
GEMINI_MAX_RETRY_SLEEP_SECONDS = 90.0
GEMINI_MAX_OUTPUT_TOKENS = 200
DEFAULT_COST_CAP_USD = 5.0
MAX_RETRIES = 3
RETRY_BASE_DELAY_SECONDS = 2.0
VERDICTS = ("correct", "incorrect", "refusal")
ERROR_VERDICT = "error"

CORRECTNESS_RUBRIC = (
    "You are grading answers to financial questions. Compare the model answer "
    "against the gold answer and return a JSON object with keys: verdict, "
    "faithful, reasoning.\n"
    "verdict must be exactly one of:\n"
    '- "correct": the model answer states the same fact or value as the gold '
    "answer. Numeric values match if they agree after rounding to the "
    "precision of the gold answer or differ only by clearly stated units or "
    "scale. Extra correct context does not make an answer incorrect.\n"
    '- "incorrect": the model answer states a different fact or value than '
    "the gold answer, contradicts it, or answers a different question.\n"
    '- "refusal": the model declines to answer, says the information is '
    "unavailable or not covered, or gives no substantive answer.\n"
    "faithful: true if every factual claim in the model answer is supported "
    "by the SOURCE EVIDENCE section, false otherwise. If no SOURCE EVIDENCE "
    "section is present, set faithful to false.\n"
    "reasoning: one or two sentences justifying the verdict."
)


class JudgeError(Exception):
    pass


class CostCapExceededError(JudgeError):
    pass


class JudgeClient(Protocol):
    def complete(self, messages: list[dict[str, str]]) -> str: ...


class OpenAIJudgeClient:
    def __init__(self, model: str = FALLBACK_JUDGE_MODEL) -> None:
        from openai import OpenAI

        self._client = OpenAI()
        self.model = model

    def complete(self, messages: list[dict[str, str]]) -> str:
        response = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        if content is None:
            raise JudgeError("Judge returned empty completion.")
        return content


GEMINI_RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "verdict": {
            "type": "STRING",
            "enum": ["correct", "incorrect", "refusal"],
        },
        "faithful": {"type": "BOOLEAN"},
        "reasoning": {"type": "STRING"},
    },
    "required": ["verdict", "faithful", "reasoning"],
}


_RETRY_HINT_PATTERN = re.compile(r"retry in (\d+(?:\.\d+)?)s", re.IGNORECASE)


def _retry_delay_seconds(response: Any) -> float:
    retry_after = response.headers.get("Retry-After")
    if retry_after is not None and retry_after.isdigit():
        return min(float(retry_after), GEMINI_MAX_RETRY_SLEEP_SECONDS)
    match = _RETRY_HINT_PATTERN.search(response.text)
    if match:
        return min(float(match.group(1)) + 1.0, GEMINI_MAX_RETRY_SLEEP_SECONDS)
    return RETRY_BASE_DELAY_SECONDS


def extract_gemini_text(payload: Mapping[str, Any]) -> str:
    candidates = payload.get("candidates") or []
    if not candidates:
        raise JudgeError(f"Gemini returned no candidates: {payload}")
    parts = candidates[0].get("content", {}).get("parts") or []
    if not parts or "text" not in parts[0]:
        raise JudgeError(f"Gemini candidate has no text part: {candidates[0]}")
    return parts[0]["text"]


class GeminiJudgeClient:
    def __init__(
        self,
        model: str = JUDGE_MODEL,
        api_key: str | None = None,
        min_call_interval: float = GEMINI_MIN_CALL_INTERVAL_SECONDS,
    ) -> None:
        import os

        self.model = model
        self._api_key = api_key or os.environ["GEMINI_API_KEY"]
        self._min_call_interval = min_call_interval
        self._last_call_time = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_call_time
        wait = self._min_call_interval - elapsed
        if wait > 0:
            time.sleep(wait)
        self._last_call_time = time.monotonic()

    def complete(self, messages: list[dict[str, str]]) -> str:
        import requests

        system_text = "\n".join(
            message["content"] for message in messages if message["role"] == "system"
        )
        user_text = "\n".join(
            message["content"] for message in messages if message["role"] == "user"
        )
        body = {
            "contents": [{"role": "user", "parts": [{"text": user_text}]}],
            "systemInstruction": {"parts": [{"text": system_text}]},
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": GEMINI_MAX_OUTPUT_TOKENS,
                "responseMimeType": "application/json",
                "responseSchema": GEMINI_RESPONSE_SCHEMA,
            },
        }
        self._throttle()
        response = requests.post(
            GEMINI_API_URL.format(model=self.model),
            headers={"x-goog-api-key": self._api_key},
            json=body,
            timeout=120,
        )
        if response.status_code == 429:
            time.sleep(_retry_delay_seconds(response))
            raise JudgeError("Gemini rate limit (429).")
        response.raise_for_status()
        return extract_gemini_text(response.json())


def make_judge_client(model: str = JUDGE_MODEL) -> JudgeClient:
    if model.startswith("gemini"):
        return GeminiJudgeClient(model=model)
    return OpenAIJudgeClient(model=model)


def build_judge_messages(
    question: str,
    gold_answer: str,
    model_answer: str,
    evidence_text: str | None = None,
) -> list[dict[str, str]]:
    sections = [f"QUESTION:\n{question}", f"GOLD ANSWER:\n{gold_answer}"]
    if evidence_text is not None:
        sections.append(f"SOURCE EVIDENCE:\n{evidence_text}")
    sections.append(f"MODEL ANSWER:\n{model_answer}")
    return [
        {"role": "system", "content": CORRECTNESS_RUBRIC},
        {"role": "user", "content": "\n\n".join(sections)},
    ]


def prompt_hash(model: str, messages: Sequence[Mapping[str, str]]) -> str:
    payload = json.dumps({"model": model, "messages": list(messages)}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def parse_judge_response(raw: str, expect_faithful: bool) -> dict[str, Any]:
    parsed = json.loads(raw)
    verdict = parsed["verdict"]
    if verdict not in VERDICTS:
        raise ValueError(f"Invalid verdict {verdict!r}")
    faithful = parsed.get("faithful")
    if not expect_faithful:
        faithful = None
    elif not isinstance(faithful, bool):
        raise ValueError(f"Invalid faithful flag {faithful!r}")
    return {
        "verdict": verdict,
        "faithful": faithful,
        "reasoning": str(parsed.get("reasoning", "")),
    }


def judge_answer(
    client: JudgeClient,
    question: str,
    gold_answer: str,
    model_answer: str,
    evidence_text: str | None = None,
) -> dict[str, Any]:
    messages = build_judge_messages(question, gold_answer, model_answer, evidence_text)
    last_error: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            raw = client.complete(messages)
            return parse_judge_response(raw, expect_faithful=evidence_text is not None)
        except Exception as error:
            last_error = error
            if attempt < MAX_RETRIES - 1:
                time.sleep(RETRY_BASE_DELAY_SECONDS * 2**attempt)
    logger.warning("Judge failed after %d attempts: %s", MAX_RETRIES, last_error)
    return {
        "verdict": ERROR_VERDICT,
        "faithful": None,
        "reasoning": f"judge error: {last_error}",
    }


def count_tokens(text: str) -> int:
    import tiktoken

    encoding = tiktoken.get_encoding("o200k_base")
    return len(encoding.encode(text))


def estimate_batch_cost_usd(
    message_batches: Sequence[Sequence[Mapping[str, str]]],
    model: str = JUDGE_MODEL,
) -> float:
    price_input, price_output = PRICE_TABLE_USD_PER_M.get(
        model, max(PRICE_TABLE_USD_PER_M.values())
    )
    if price_input == 0.0 and price_output == 0.0:
        return 0.0
    input_tokens = sum(
        count_tokens(message["content"])
        for messages in message_batches
        for message in messages
    )
    output_tokens = EST_COMPLETION_TOKENS * len(message_batches)
    return (input_tokens * price_input + output_tokens * price_output) / 1_000_000


def load_verdict_cache(cache_path: str | Path) -> dict[str, dict[str, Any]]:
    path = Path(cache_path)
    if not path.exists():
        return {}
    cache: dict[str, dict[str, Any]] = {}
    with path.open() as handle:
        for line in handle:
            record = json.loads(line)
            cache[record["prompt_hash"]] = record
    return cache


def append_verdict_cache(cache_path: str | Path, record: Mapping[str, Any]) -> None:
    path = Path(cache_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        handle.write(json.dumps(dict(record)) + "\n")


def judge_many(
    client: JudgeClient,
    tasks: Sequence[Mapping[str, Any]],
    cache_path: str | Path,
    cost_cap_usd: float = DEFAULT_COST_CAP_USD,
    model: str = JUDGE_MODEL,
) -> list[dict[str, Any]]:
    cache = load_verdict_cache(cache_path)
    pending: list[tuple[int, str, list[dict[str, str]]]] = []
    results: list[dict[str, Any] | None] = [None] * len(tasks)
    for index, task in enumerate(tasks):
        messages = build_judge_messages(
            task["question"],
            task["gold_answer"],
            task["model_answer"],
            task.get("evidence_text"),
        )
        key = prompt_hash(model, messages)
        if key in cache:
            results[index] = cache[key]["result"]
        else:
            pending.append((index, key, messages))
    if pending:
        estimated = estimate_batch_cost_usd(
            [messages for _, _, messages in pending], model=model
        )
        if estimated > cost_cap_usd:
            raise CostCapExceededError(
                f"Estimated judge cost ${estimated:.2f} exceeds cap "
                f"${cost_cap_usd:.2f} for {len(pending)} uncached calls."
            )
        logger.info(
            "Judging %d uncached of %d tasks (est. $%.2f, %d cached)",
            len(pending),
            len(tasks),
            estimated,
            len(tasks) - len(pending),
        )
    for index, key, messages in pending:
        task = tasks[index]
        result = judge_answer(
            client,
            task["question"],
            task["gold_answer"],
            task["model_answer"],
            task.get("evidence_text"),
        )
        results[index] = result
        if result["verdict"] != ERROR_VERDICT:
            append_verdict_cache(
                cache_path,
                {"prompt_hash": key, "model": model, "result": result},
            )
    assert all(result is not None for result in results)
    return [result for result in results if result is not None]


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle]


def summarize_verdicts(
    records: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    scored = [r for r in records if r["verdict"] != ERROR_VERDICT]
    n_error = len(records) - len(scored)
    by_type: dict[str, dict[str, int]] = {}
    for record in scored:
        bucket = by_type.setdefault(
            record["answer_type"],
            {"n": 0, "n_correct": 0, "n_incorrect": 0, "n_refusal": 0},
        )
        bucket["n"] += 1
        bucket[f"n_{record['verdict']}"] += 1
    per_type = {
        answer_type: {
            **bucket,
            "correct_rate": bucket["n_correct"] / bucket["n"] if bucket["n"] else 0.0,
        }
        for answer_type, bucket in sorted(by_type.items())
    }
    n_scored = len(scored)
    counts = {
        verdict: sum(1 for r in scored if r["verdict"] == verdict)
        for verdict in VERDICTS
    }
    return {
        "n_total": len(records),
        "n_scored": n_scored,
        "n_error": n_error,
        "n_correct": counts["correct"],
        "n_incorrect": counts["incorrect"],
        "n_refusal": counts["refusal"],
        "correct_rate": counts["correct"] / n_scored if n_scored else 0.0,
        "refusal_rate": counts["refusal"] / n_scored if n_scored else 0.0,
        "per_answer_type": per_type,
    }


def score_file_llm(
    predictions_path: str | Path,
    eval_set_path: str | Path,
    output_path: str | Path,
    client: JudgeClient,
    cost_cap_usd: float = DEFAULT_COST_CAP_USD,
    cache_path: str | Path | None = None,
    model: str = JUDGE_MODEL,
) -> dict[str, Any]:
    predictions = {r["id"]: r for r in load_jsonl(predictions_path)}
    eval_set = load_jsonl(eval_set_path)
    tasks = []
    question_ids = []
    answer_types = []
    for item in eval_set:
        question_id = item["question_id"]
        prediction = predictions.get(question_id)
        if prediction is None:
            continue
        tasks.append(
            {
                "question": item["question"],
                "gold_answer": item["gold_answer_text"],
                "model_answer": prediction["prediction"],
                "evidence_text": item.get("evidence_text"),
            }
        )
        question_ids.append(question_id)
        answer_types.append(item["answer_type"])
    output = Path(output_path)
    effective_cache = (
        Path(cache_path)
        if cache_path is not None
        else output.parent / "judge_verdict_cache.jsonl"
    )
    verdicts = judge_many(
        client, tasks, effective_cache, cost_cap_usd=cost_cap_usd, model=model
    )
    per_question = [
        {
            "question_id": question_id,
            "answer_type": answer_type,
            "verdict": verdict["verdict"],
            "faithful": verdict["faithful"],
        }
        for question_id, answer_type, verdict in zip(
            question_ids, answer_types, verdicts
        )
    ]
    summary = summarize_verdicts(per_question)
    summary["n_missing_predictions"] = len(eval_set) - len(tasks)
    summary["model"] = model
    result = {"summary": summary, "per_question": per_question}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--eval-set", default="data/financebench_eval.jsonl")
    parser.add_argument("--output", required=True)
    parser.add_argument("--cost-cap", type=float, default=DEFAULT_COST_CAP_USD)
    parser.add_argument("--model", default=JUDGE_MODEL)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    set_seed(args.seed)
    result = score_file_llm(
        args.predictions,
        args.eval_set,
        args.output,
        make_judge_client(args.model),
        cost_cap_usd=args.cost_cap,
        model=args.model,
    )
    summary = result["summary"]
    logger.info(
        "Judged %d: correct_rate=%.3f refusal_rate=%.3f errors=%d",
        summary["n_scored"],
        summary["correct_rate"],
        summary["refusal_rate"],
        summary["n_error"],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
