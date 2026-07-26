from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.utils.seed import DEFAULT_SEED, set_seed

logger = logging.getLogger(__name__)

FINQA_COMMIT_SHA = "0f16e2867befa6840783e58be38c9efb9229d742"
FINQA_TRAIN_URL = (
    "https://raw.githubusercontent.com/czyssrs/FinQA/"
    f"{FINQA_COMMIT_SHA}/dataset/train.json"
)
DEFAULT_CACHE_PATH = "data/finqa_train_raw.json"
DEFAULT_OUTPUT_PATH = "data/finqa_train_clean.jsonl"
MIN_RECORDS = 6000
MIN_PARSEABLE_RATIO = 0.95

_STEP_PATTERN = re.compile(r"(?P<op>[a-z_]+)\((?P<args>[^)]*)\)")
_PLAIN_NUMBER_PATTERN = re.compile(r"-?\d[\d,]*(?:\.\d+)?%?")
_PERCENT_QUESTION_PATTERN = re.compile(r"(?i)percent|percentage|%")


def parse_program(program: str) -> list[tuple[str, list[str]]]:
    steps = []
    for match in _STEP_PATTERN.finditer(program):
        args = [arg.strip() for arg in match.group("args").split(",") if arg.strip()]
        steps.append((match.group("op"), args))
    return steps


def parse_answer_numeric(raw: str) -> float | None:
    text = str(raw).strip().rstrip("%")
    if not text:
        return None
    try:
        return float(text.replace(",", ""))
    except ValueError:
        return None


def format_value(value: float) -> str:
    if value == int(value) and abs(value) < 1e15:
        rendered = f"{int(value):,}"
    else:
        rendered = f"{value:,.2f}".rstrip("0").rstrip(".")
    return rendered


def is_plain_number(token: str) -> bool:
    return _PLAIN_NUMBER_PATTERN.fullmatch(token) is not None


def render_result(question: str, result: float) -> str:
    if _PERCENT_QUESTION_PATTERN.search(question) and abs(result) < 1:
        return f"{result * 100:.1f}%"
    return format_value(result)


def build_prose(question: str, program: str, answer: str) -> str:
    if answer.strip().lower() in ("yes", "no"):
        return answer.strip().capitalize() + "."
    result = parse_answer_numeric(answer)
    if result is None:
        return f"The answer is {answer.strip()}."
    rendered = render_result(question, result)
    steps = parse_program(program)
    if (
        len(steps) == 2
        and steps[0][0] == "subtract"
        and steps[1][0] == "divide"
        and len(steps[0][1]) == 2
        and steps[1][1] == ["#0", steps[0][1][1]]
        and all(is_plain_number(arg) for arg in steps[0][1])
        and abs(result) < 1
    ):
        minuend, subtrahend = steps[0][1]
        return (
            f"The change was approximately {result * 100:.1f}%, "
            f"from {subtrahend} to {minuend}."
        )
    if len(steps) == 1 and all(is_plain_number(arg) for arg in steps[0][1]):
        op, args = steps[0]
        if op == "add" and len(args) == 2:
            return f"The total is {rendered}, the sum of {args[0]} and {args[1]}."
        if op == "subtract" and len(args) == 2:
            return (
                f"The difference is {rendered}, "
                f"from subtracting {args[1]} from {args[0]}."
            )
        if op == "multiply" and len(args) == 2:
            return f"The result is {rendered}, {args[0]} multiplied by {args[1]}."
        if op == "divide" and len(args) == 2:
            return (
                f"The ratio is approximately {rendered}, "
                f"{args[0]} divided by {args[1]}."
            )
    return f"The answer is approximately {rendered}."


def convert_record(record: Mapping[str, Any]) -> dict[str, Any]:
    answer = str(record.get("answer") or "").strip()
    if not answer:
        answer = str(record.get("final_result") or "").strip()
    program = str(record.get("program_re") or "")
    question = str(record["question"])
    return {
        "id": record["id"],
        "question": question,
        "context_tables": record.get("table") or [],
        "context_text": " ".join(
            [*(record.get("pre_text") or []), *(record.get("post_text") or [])]
        ),
        "gold_answer_numeric": parse_answer_numeric(answer),
        "gold_answer_prose": build_prose(question, program, answer),
        "program": program,
    }


def convert_all(records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [convert_record(record) for record in records]


def normalize_raw_record(raw: Mapping[str, Any]) -> dict[str, Any]:
    qa = raw.get("qa") or {}
    exe_ans = qa.get("exe_ans")
    answer = "" if exe_ans is None else str(exe_ans).strip()
    return {
        "id": raw["id"],
        "question": qa.get("question", ""),
        "pre_text": raw.get("pre_text") or [],
        "post_text": raw.get("post_text") or [],
        "table": raw.get("table") or [],
        "answer": answer,
        "final_result": str(qa.get("answer") or "").strip(),
        "program_re": str(qa.get("program") or ""),
        "gold_inds": qa.get("gold_inds") or [],
    }


def load_finqa_train(
    cache_path: str | Path = DEFAULT_CACHE_PATH,
) -> list[dict[str, Any]]:
    import requests

    path = Path(cache_path)
    if not path.exists():
        logger.info("Downloading FinQA train split from %s", FINQA_TRAIN_URL)
        response = requests.get(FINQA_TRAIN_URL, timeout=120)
        response.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = path.with_suffix(".tmp")
        temp_path.write_bytes(response.content)
        temp_path.replace(path)
    with path.open() as handle:
        raw_records = json.load(handle)
    return [normalize_raw_record(raw) for raw in raw_records]


def write_output(
    converted: Sequence[Mapping[str, Any]], output_path: str | Path
) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(".tmp")
    with temp_path.open("w") as handle:
        for record in converted:
            handle.write(json.dumps(record) + "\n")
    temp_path.replace(path)


def validate(converted: Sequence[Mapping[str, Any]]) -> None:
    if len(converted) < MIN_RECORDS:
        raise ValueError(
            f"Expected at least {MIN_RECORDS} records, got {len(converted)}"
        )
    failures = [r["id"] for r in converted if r["gold_answer_numeric"] is None]
    parseable_ratio = 1 - len(failures) / len(converted)
    logger.info(
        "Parseable numeric gold: %.1f%% (%d failures)",
        parseable_ratio * 100,
        len(failures),
    )
    for failed_id in failures[:20]:
        logger.info("Non-parseable numeric gold: %s", failed_id)
    if parseable_ratio < MIN_PARSEABLE_RATIO:
        raise ValueError(
            f"Only {parseable_ratio:.1%} records have parseable numeric gold "
            f"(need >= {MIN_PARSEABLE_RATIO:.0%})"
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    set_seed(args.seed)
    records = load_finqa_train()
    converted = convert_all(records)
    validate(converted)
    write_output(converted, args.output)
    logger.info("Wrote %d records to %s", len(converted), args.output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
