from __future__ import annotations

import json
from pathlib import Path

import pytest

from src.eval.numeric_scorer import (
    extract_number,
    extract_numbers,
    numeric_correct,
    numeric_match,
    score_file,
)

EVAL_SET_PATH = Path("data/financebench_eval.jsonl")


def match_text(text: str, gold: float, gold_text: str = "") -> bool:
    return numeric_match(extract_numbers(text), gold, gold_text)


def test_exact_match() -> None:
    assert numeric_correct(1577.0, 1577.0)
    assert match_text("The revenue was $1,577.00 million.", 1577.0)


def test_within_tolerance() -> None:
    assert numeric_correct(1570.0, 1577.0)


def test_outside_tolerance() -> None:
    assert not numeric_correct(1500.0, 1577.0)
    assert not match_text("Revenue was $1,500 million.", 1577.0)


def test_percent_format() -> None:
    assert extract_number("The margin was 2.8%.") == 2.8
    assert match_text("The margin was 2.8%.", 2.8, "2.8%")


def test_percent_leniency_both_directions() -> None:
    assert match_text("The margin was 0.028.", 2.8, "2.8%")
    assert match_text("The ratio was 50%.", 0.5, "0.5")


def test_parenthesized_negative() -> None:
    assert extract_number("Net loss was ($1,234).") == -1234.0
    assert extract_number("-42.5 change") == -42.5


def test_extraction_failure() -> None:
    assert extract_number("This isn't covered in the provided documents.") is None
    assert extract_numbers("No figures available.") == []


def test_gold_zero_edge() -> None:
    assert numeric_correct(0.0, 0.0)
    assert not numeric_correct(0.5, 0.0)


def test_scale_suffixes() -> None:
    assert extract_number("$1.58B") == pytest.approx(1.58e9)
    assert extract_number("about 1.58 billion dollars") == pytest.approx(1.58e9)
    assert extract_number("$400 million") == pytest.approx(4e8)
    assert extract_number("USD 25K") == pytest.approx(25000.0)
    assert extract_number("2.5mm units") == pytest.approx(2.5e6)


def test_suffixed_prediction_matches_reporting_unit_gold() -> None:
    assert match_text("Capex was $1.58 billion.", 1577.0)
    assert match_text("They paid $400 million in dividends.", 0.4)


def test_bare_number_never_rescaled() -> None:
    assert not match_text("The EPS was 1500.", 1.5)
    assert not match_text("The value was 0.0015.", 1.5)


def test_any_match_multi_number() -> None:
    text = "Revenue rose from $1,400 million in FY2017 to $1,577 million in FY2018."
    assert match_text(text, 1577.0)
    assert match_text("Revenue was $1,577M, up from $1,400M.", 1577.0)
    assert not match_text("Revenue rose from $1,400M to $1,600M.", 1577.0)


@pytest.mark.skipif(not EVAL_SET_PATH.exists(), reason="eval set not present")
def test_extractor_consistent_with_gold_parsing() -> None:
    with EVAL_SET_PATH.open() as handle:
        records = [json.loads(line) for line in handle]
    numeric_records = [r for r in records if r["answer_type"] == "numeric"]
    assert len(numeric_records) > 0
    for record in numeric_records:
        extracted = extract_number(record["gold_answer_text"])
        assert extracted == pytest.approx(record["gold_answer_numeric"]), record[
            "question_id"
        ]


def test_score_file_end_to_end(tmp_path) -> None:
    eval_records = [
        {
            "question_id": "q1",
            "answer_type": "numeric",
            "gold_answer_text": "$1577.00",
            "gold_answer_numeric": 1577.0,
        },
        {
            "question_id": "q2",
            "answer_type": "numeric",
            "gold_answer_text": "2.8%",
            "gold_answer_numeric": 2.8,
        },
        {
            "question_id": "q3",
            "answer_type": "numeric",
            "gold_answer_text": "0",
            "gold_answer_numeric": 0.0,
        },
        {
            "question_id": "q4",
            "answer_type": "narrative",
            "gold_answer_text": "growth",
            "gold_answer_numeric": None,
        },
    ]
    predictions = [
        {"id": "q1", "prediction": "Revenue was $1.577 billion."},
        {"id": "q2", "prediction": "The margin declined."},
        {"id": "q3", "prediction": "Zero, i.e. 0."},
        {"id": "q4", "prediction": "Strong growth."},
    ]
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text("\n".join(json.dumps(r) for r in eval_records) + "\n")
    pred_path = tmp_path / "preds.jsonl"
    pred_path.write_text("\n".join(json.dumps(r) for r in predictions) + "\n")
    output_path = tmp_path / "numeric_scores.json"

    result = score_file(pred_path, eval_path, output_path=output_path)

    assert result["n_total"] == 4
    assert result["n_numeric_gold"] == 3
    assert result["n_correct"] == 2
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert 0.0 <= result["accuracy"] <= 1.0
    assert result["n_extraction_failed"] == 1
    assert result["n_missing_predictions"] == 0
    assert result["per_question"] == [
        {"question_id": "q1", "correct": True},
        {"question_id": "q2", "correct": False},
        {"question_id": "q3", "correct": True},
    ]
    assert json.loads(output_path.read_text()) == result


def test_score_file_missing_predictions(tmp_path) -> None:
    eval_records = [
        {
            "question_id": "q1",
            "answer_type": "numeric",
            "gold_answer_text": "5",
            "gold_answer_numeric": 5.0,
        },
        {
            "question_id": "q2",
            "answer_type": "numeric",
            "gold_answer_text": "7",
            "gold_answer_numeric": 7.0,
        },
    ]
    eval_path = tmp_path / "eval.jsonl"
    eval_path.write_text("\n".join(json.dumps(r) for r in eval_records) + "\n")
    pred_path = tmp_path / "preds.jsonl"
    pred_path.write_text(json.dumps({"id": "q1", "prediction": "5"}) + "\n")

    result = score_file(pred_path, eval_path)

    assert result["n_numeric_gold"] == 1
    assert result["n_missing_predictions"] == 1
    assert result["n_correct"] == 1
