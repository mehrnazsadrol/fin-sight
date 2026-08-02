from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_TOLERANCE = 0.01
ZERO_GOLD_ABSOLUTE_TOLERANCE = 1e-6
EXTRACTION_FAILURE_WARNING_RATE = 0.4

_SCALE_SUFFIXES = {
    "billion": 1e9,
    "bn": 1e9,
    "b": 1e9,
    "million": 1e6,
    "mm": 1e6,
    "m": 1e6,
    "thousand": 1e3,
    "k": 1e3,
}
_DOWNSCALE_FACTORS = (1e-3, 1e-6, 1e-9)

_NUMBER_PATTERN = re.compile(
    r"(?P<paren>\()?\s*(?P<sign>[-+])?\s*(?:(?i:usd)\s*)?[$€£]?\s*"
    r"(?P<digits>\d[\d,]*(?:\.\d+)?|\.\d+)\s*"
    r"(?P<suffix>%|(?i:billion|bn|million|mm|thousand|[bmk])\b)?"
    r"(?(paren)\s*\))"
)


@dataclass(frozen=True)
class ExtractedNumber:
    value: float
    scaled: bool
    percent: bool


def extract_numbers(text: str) -> list[ExtractedNumber]:
    results = []
    for match in _NUMBER_PATTERN.finditer(text):
        raw_digits = match.group("digits").replace(",", "")
        value = float(raw_digits)
        if match.group("paren") or match.group("sign") == "-":
            value = -value
        suffix = match.group("suffix")
        scaled = False
        percent = False
        if suffix == "%":
            percent = True
        elif suffix is not None:
            value *= _SCALE_SUFFIXES[suffix.lower()]
            scaled = True
        results.append(ExtractedNumber(value=value, scaled=scaled, percent=percent))
    return results


def extract_number(text: str) -> float | None:
    candidates = extract_numbers(text)
    return candidates[0].value if candidates else None


def numeric_correct(
    pred: float, gold: float, tolerance: float = DEFAULT_TOLERANCE
) -> bool:
    if gold == 0:
        return abs(pred) <= ZERO_GOLD_ABSOLUTE_TOLERANCE
    return abs(pred - gold) <= tolerance * abs(gold)


def numeric_match(
    candidates: list[ExtractedNumber],
    gold: float,
    gold_text: str,
    tolerance: float = DEFAULT_TOLERANCE,
) -> bool:
    gold_is_percent = gold_text.rstrip().endswith("%")
    for candidate in candidates:
        values = [candidate.value]
        if candidate.scaled:
            values.extend(candidate.value * factor for factor in _DOWNSCALE_FACTORS)
        if gold_is_percent and not candidate.percent:
            values.append(candidate.value * 100)
        if candidate.percent and not gold_is_percent:
            values.append(candidate.value / 100)
        if any(numeric_correct(value, gold, tolerance) for value in values):
            return True
    return False


def score_file(
    predictions_path: str | Path,
    eval_set_path: str | Path,
    tolerance: float = DEFAULT_TOLERANCE,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    predictions = {}
    with Path(predictions_path).open() as handle:
        for line in handle:
            record = json.loads(line)
            predictions[record["id"]] = record["prediction"]

    numeric_records = []
    with Path(eval_set_path).open() as handle:
        for line in handle:
            record = json.loads(line)
            if record["answer_type"] == "numeric":
                numeric_records.append(record)

    n_correct = 0
    n_extraction_failed = 0
    n_multi_number = 0
    n_missing_predictions = 0
    n_scored = 0
    per_question = []
    for record in numeric_records:
        prediction = predictions.get(record["question_id"])
        if prediction is None:
            n_missing_predictions += 1
            continue
        n_scored += 1
        candidates = extract_numbers(prediction)
        correct = False
        if not candidates:
            n_extraction_failed += 1
        else:
            if len(candidates) > 1:
                n_multi_number += 1
            correct = numeric_match(
                candidates,
                record["gold_answer_numeric"],
                record["gold_answer_text"],
                tolerance,
            )
        if correct:
            n_correct += 1
        per_question.append({"question_id": record["question_id"], "correct": correct})

    accuracy = n_correct / n_scored if n_scored else 0.0
    extraction_failure_rate = n_extraction_failed / n_scored if n_scored else 0.0
    result = {
        "n_total": len(predictions),
        "n_numeric_gold": n_scored,
        "n_correct": n_correct,
        "accuracy": accuracy,
        "n_extraction_failed": n_extraction_failed,
        "extraction_failure_rate": extraction_failure_rate,
        "n_multi_number": n_multi_number,
        "n_missing_predictions": n_missing_predictions,
        "tolerance": tolerance,
        "per_question": per_question,
    }
    if extraction_failure_rate > EXTRACTION_FAILURE_WARNING_RATE:
        result["extraction_failure_warning"] = True
        logger.warning(
            "Numeric extraction failed for %.0f%% of predictions (threshold %.0f%%)",
            extraction_failure_rate * 100,
            EXTRACTION_FAILURE_WARNING_RATE * 100,
        )
    if output_path is not None:
        with Path(output_path).open("w") as handle:
            json.dump(result, handle, indent=2)
    return result
