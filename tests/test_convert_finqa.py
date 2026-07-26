from __future__ import annotations

import json

import pytest

from scripts.convert_finqa import (
    build_prose,
    convert_all,
    convert_record,
    load_finqa_train,
    normalize_raw_record,
    parse_answer_numeric,
    parse_program,
    validate,
    write_output,
)


def make_record(**overrides) -> dict:
    record = {
        "id": "example_1",
        "question": "What was the revenue?",
        "pre_text": ["Revenue grew steadily."],
        "post_text": ["See notes."],
        "table": [["year", "revenue"], ["2018", "1577"]],
        "answer": "1577",
        "final_result": "",
        "program_re": "add(1000, 577)",
        "gold_inds": [],
    }
    record.update(overrides)
    return record


def test_parse_program() -> None:
    steps = parse_program("subtract(111, 89), divide(#0, 89)")
    assert steps == [("subtract", ["111", "89"]), ("divide", ["#0", "89"])]


def test_parse_answer_numeric() -> None:
    assert parse_answer_numeric("0.24719") == pytest.approx(0.24719)
    assert parse_answer_numeric("1,577") == 1577.0
    assert parse_answer_numeric("14.1%") == pytest.approx(14.1)
    assert parse_answer_numeric("yes") is None
    assert parse_answer_numeric("") is None


def test_add_prose() -> None:
    prose = build_prose("What was the combined total?", "add(1000, 577)", "1577")
    assert prose == "The total is 1,577, the sum of 1000 and 577."


def test_subtract_prose() -> None:
    prose = build_prose("What was the decline?", "subtract(111, 89)", "22")
    assert prose == "The difference is 22, from subtracting 89 from 111."


def test_multiply_prose() -> None:
    prose = build_prose("What was the value?", "multiply(25, 4)", "100")
    assert prose == "The result is 100, 25 multiplied by 4."


def test_divide_prose() -> None:
    prose = build_prose("What was the ratio?", "divide(100, 4)", "25")
    assert prose == "The ratio is approximately 25, 100 divided by 4."


def test_pct_change_idiom_answer_first_no_intermediate() -> None:
    prose = build_prose(
        "What was the percentage change in revenue?",
        "subtract(111, 89), divide(#0, 89)",
        "0.24719",
    )
    assert prose == "The change was approximately 24.7%, from 89 to 111."
    assert "22" not in prose


def test_pct_change_idiom_renders_percent_without_keyword() -> None:
    prose = build_prose(
        "What was the change in revenue?",
        "subtract(57.6, 52.3), divide(#0, 52.3)",
        "0.10134",
    )
    assert prose == "The change was approximately 10.1%, from 52.3 to 57.6."


def test_pct_change_idiom_mismatched_base_falls_back() -> None:
    prose = build_prose(
        "What was the percentage change?",
        "subtract(7132, 7443), divide(#0, 533)",
        "-0.583",
    )
    assert prose == "The answer is approximately -58.3%."
    assert "from 7443" not in prose


def test_pct_change_idiom_large_result_falls_back() -> None:
    prose = build_prose(
        "What was the change in revenue?",
        "subtract(300, 100), divide(#0, 100)",
        "2.0",
    )
    assert prose == "The answer is approximately 2."


def test_percent_rendering_gated_on_question_and_magnitude() -> None:
    ratio_prose = build_prose(
        "What was the ratio of debt to equity?", "divide(50, 200)", "0.25"
    )
    assert "25.0%" not in ratio_prose
    pct_prose = build_prose(
        "What was the percentage of total?", "divide(50, 200)", "0.25"
    )
    assert "25.0%" in pct_prose


def test_yes_no_prose() -> None:
    assert build_prose("Did revenue grow?", "greater(111, 89)", "yes") == "Yes."
    assert build_prose("Did costs fall?", "greater(89, 111)", "no") == "No."


def test_const_operand_falls_back() -> None:
    prose = build_prose(
        "What was the value in millions?", "divide(1577000000, const_1000000)", "1577"
    )
    assert prose == "The answer is approximately 1,577."


def test_empty_answer_falls_back_to_final_result() -> None:
    record = make_record(answer="", final_result="42")
    converted = convert_record(record)
    assert converted["gold_answer_numeric"] == 42.0


def test_convert_record_schema() -> None:
    converted = convert_record(make_record())
    assert set(converted) == {
        "id",
        "question",
        "context_tables",
        "context_text",
        "gold_answer_numeric",
        "gold_answer_prose",
        "program",
    }
    assert converted["context_text"] == "Revenue grew steadily. See notes."
    assert converted["gold_answer_numeric"] == 1577.0


def test_validate_thresholds() -> None:
    good = [convert_record(make_record(id=f"r{i}")) for i in range(6000)]
    validate(good)
    with pytest.raises(ValueError):
        validate(good[:100])
    bad = [
        convert_record(make_record(id=f"b{i}", answer="yes", final_result=""))
        for i in range(400)
    ]
    with pytest.raises(ValueError):
        validate(good[:5601] + bad)


def test_normalize_raw_record() -> None:
    raw = {
        "id": "ADI/2009/page_49.pdf-3",
        "pre_text": ["Some text."],
        "post_text": ["More text."],
        "table": [["a", "b"]],
        "qa": {
            "question": "What was the change?",
            "answer": "24.7%",
            "exe_ans": 0.24719,
            "program": "subtract(111, 89), divide(#0, 89)",
            "gold_inds": {"text_1": "evidence"},
        },
    }
    normalized = normalize_raw_record(raw)
    assert normalized["answer"] == "0.24719"
    assert normalized["final_result"] == "24.7%"
    assert normalized["program_re"] == "subtract(111, 89), divide(#0, 89)"
    assert normalized["question"] == "What was the change?"
    converted = convert_record(normalized)
    assert converted["gold_answer_numeric"] == pytest.approx(0.24719)


def test_normalize_yes_answer() -> None:
    raw = {
        "id": "x-1",
        "qa": {"question": "Did it grow?", "answer": "yes", "exe_ans": "yes"},
    }
    normalized = normalize_raw_record(raw)
    converted = convert_record(normalized)
    assert converted["gold_answer_numeric"] is None
    assert converted["gold_answer_prose"] == "Yes."


def test_load_finqa_train_uses_cache(tmp_path) -> None:
    raw = [
        {
            "id": "x-1",
            "pre_text": ["Some text."],
            "post_text": [],
            "table": [["a", "b"]],
            "qa": {
                "question": "What was the change?",
                "answer": "24.7%",
                "exe_ans": 0.24719,
                "program": "subtract(111, 89), divide(#0, 89)",
                "gold_inds": {"text_1": "evidence"},
            },
        }
    ]
    cache_path = tmp_path / "train.json"
    cache_path.write_text(json.dumps(raw))
    records = load_finqa_train(cache_path=cache_path)
    assert len(records) == 1
    assert records[0]["id"] == "x-1"
    assert records[0]["answer"] == "0.24719"
    assert records[0]["question"] == "What was the change?"


def test_write_output_idempotent(tmp_path) -> None:
    converted = convert_all([make_record(), make_record(id="example_2")])
    output_path = tmp_path / "out.jsonl"
    write_output(converted, output_path)
    first_bytes = output_path.read_bytes()
    write_output(converted, output_path)
    assert output_path.read_bytes() == first_bytes
    lines = [json.loads(line) for line in output_path.read_text().splitlines()]
    assert [record["id"] for record in lines] == ["example_1", "example_2"]
