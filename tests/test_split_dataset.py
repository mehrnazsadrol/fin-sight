from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from scripts.split_dataset import (
    HAS_GOLD_TOLERANCE,
    as_question_records,
    build_stats,
    has_gold_ratio,
    load_questions_by_id,
    page_group,
    split_records,
    validate,
    write_outputs,
)


def _record(record_id: str, has_gold: bool) -> dict[str, Any]:
    return {"id": record_id, "has_gold": has_gold, "prompt": "p", "answer": "a"}


GROUP_SIZE_CYCLE = (1, 2, 3, 4, 4, 2, 5, 6, 4, 3)


def _synthetic(n_pages: int = 200) -> list[dict[str, Any]]:
    records = []
    for page in range(n_pages):
        for k in range(GROUP_SIZE_CYCLE[page % len(GROUP_SIZE_CYCLE)]):
            records.append(
                _record(f"CO{page % 7}/2020/page_{page}.pdf-{k}", (page + k) % 4 != 0)
            )
    return records


def _questions(records: list[dict[str, Any]]) -> dict[str, str]:
    return {r["id"]: f"what is the value for {r['id']}?" for r in records}


def _fb(questions: list[str], extra_id: str | None = None) -> list[dict[str, Any]]:
    fb = [
        {"question_id": f"financebench_id_{i:05d}", "question": q}
        for i, q in enumerate(questions)
    ]
    if extra_id is not None:
        fb.append({"question_id": extra_id, "question": "unrelated placeholder text"})
    return fb


def test_page_group_strips_trailing_index() -> None:
    assert page_group("AAL/2014/page_18.pdf-1") == "AAL/2014/page_18.pdf"
    assert page_group("AAL/2014/page_18.pdf-12") == "AAL/2014/page_18.pdf"


def test_page_group_keeps_internal_hyphens() -> None:
    assert page_group("A-B/2014/page-7.pdf-3") == "A-B/2014/page-7.pdf"


def test_page_group_rejects_unparseable_id() -> None:
    with pytest.raises(ValueError, match="does not match"):
        page_group("no-trailing-index.pdf")


def test_split_sizes_sum_to_total() -> None:
    records = _synthetic()
    train, val = split_records(records)
    assert len(train) + len(val) == len(records)


def test_split_holds_out_about_five_percent() -> None:
    records = _synthetic()
    _, val = split_records(records)
    assert 0.03 <= len(val) / len(records) <= 0.07


def test_split_has_gold_ratio_within_tolerance() -> None:
    records = _synthetic()
    train, val = split_records(records)
    assert abs(has_gold_ratio(train) - has_gold_ratio(val)) <= HAS_GOLD_TOLERANCE


def test_split_shares_no_page_group() -> None:
    records = _synthetic()
    train, val = split_records(records)
    train_groups = {page_group(r["id"]) for r in train}
    val_groups = {page_group(r["id"]) for r in val}
    assert not train_groups & val_groups


def test_split_shares_no_id() -> None:
    records = _synthetic()
    train, val = split_records(records)
    assert not {r["id"] for r in train} & {r["id"] for r in val}


def test_split_is_deterministic_under_seed() -> None:
    records = _synthetic()
    first = [r["id"] for r in split_records(records, seed=42)[1]]
    second = [r["id"] for r in split_records(records, seed=42)[1]]
    assert first == second


def test_split_changes_with_seed() -> None:
    records = _synthetic()
    first = [r["id"] for r in split_records(records, seed=42)[1]]
    other = [r["id"] for r in split_records(records, seed=7)[1]]
    assert first != other


def test_validate_accepts_a_clean_split() -> None:
    records = _synthetic()
    train, val = split_records(records)
    validate(records, train, val, _fb([]), _questions(records))


def test_validate_rejects_financebench_overlap() -> None:
    records = _synthetic()
    train, val = split_records(records)
    with pytest.raises(ValueError, match="FinanceBench"):
        validate(
            records, train, val, _fb([], extra_id=val[0]["id"]), _questions(records)
        )


def test_validate_rejects_shared_page_group() -> None:
    records = _synthetic()
    train, val = split_records(records)
    sibling = dict(val[0])
    sibling["id"] = f"{page_group(val[0]['id'])}-99"
    leaked = train + [sibling]
    with pytest.raises(ValueError, match="page group"):
        validate(
            records + [sibling], leaked, val, _fb([]), _questions(records + [sibling])
        )


def test_validate_rejects_missing_stratum() -> None:
    records = [_record(f"CO/2020/page_{i}.pdf-0", True) for i in range(40)]
    with pytest.raises(ValueError, match="needs >="):
        validate(records, records[:38], records[38:], _fb([]), _questions(records))


def test_validate_rejects_size_mismatch() -> None:
    records = _synthetic()
    train, val = split_records(records)
    with pytest.raises(ValueError, match="sum to"):
        validate(records, train[:-5], val, _fb([]), _questions(records))


def test_validate_rejects_has_gold_imbalance() -> None:
    train = [_record(f"X/2020/page_{i}.pdf-0", True) for i in range(90)] + [
        _record(f"X/2020/page_{i}.pdf-1", False) for i in range(90, 100)
    ]
    val = [_record(f"Y/2020/page_{i}.pdf-0", False) for i in range(10)]
    with pytest.raises(ValueError, match="has_gold ratio differs"):
        validate(train + val, train, val, _fb([]), _questions(train + val))


def test_validate_rejects_train_val_id_overlap() -> None:
    records = _synthetic()
    train, val = split_records(records)
    leaked = train + [dict(val[0])]
    with pytest.raises(ValueError, match="share 1 id"):
        validate(records + [dict(val[0])], leaked, val, _fb([]), _questions(records))


def test_validate_rejects_near_duplicate_financebench_question() -> None:
    records = _synthetic()
    train, val = split_records(records)
    questions = _questions(records)
    with pytest.raises(ValueError, match="near-duplicate question"):
        validate(records, train, val, _fb([questions[val[0]["id"]]]), questions)


def test_validate_accepts_unrelated_financebench_questions() -> None:
    records = _synthetic()
    train, val = split_records(records)
    validate(
        records,
        train,
        val,
        _fb(["did the company report positive free cash flow in fiscal 2022?"]),
        _questions(records),
    )


def test_as_question_records_skips_ids_without_questions() -> None:
    records = _synthetic(n_pages=20)
    questions = _questions(records)
    del questions[records[0]["id"]]
    mapped = as_question_records(records, questions)
    assert len(mapped) == len(records) - 1
    assert all(set(item) == {"id", "question"} for item in mapped)


def test_load_questions_by_id_reads_clean_records(tmp_path: Path) -> None:
    path = tmp_path / "clean.jsonl"
    path.write_text(
        json.dumps({"id": "A/2020/page_1.pdf-1", "question": "what is revenue?"}) + "\n"
    )
    assert load_questions_by_id(path) == {"A/2020/page_1.pdf-1": "what is revenue?"}


@pytest.mark.parametrize("fraction", [0.0, 1.0, 0.5, -0.1])
def test_split_rejects_degenerate_val_fraction(fraction: float) -> None:
    with pytest.raises(ValueError, match="val_fraction must be"):
        split_records(_synthetic(n_pages=40), val_fraction=fraction)


def test_synthetic_fixture_covers_heterogeneous_group_sizes() -> None:
    import collections

    records = _synthetic()
    sizes = collections.Counter(
        collections.Counter(page_group(r["id"]) for r in records).values()
    )
    assert 1 in sizes and 6 in sizes


def test_build_stats_reports_split_shape() -> None:
    records = _synthetic()
    train, val = split_records(records)
    stats = build_stats(records, train, val, seed=42)
    assert stats["n_total"] == len(records)
    assert stats["n_train"] == len(train)
    assert stats["n_val"] == len(val)
    assert stats["n_shared_groups"] == 0
    assert stats["val_gold_count"] + stats["val_refusal_count"] == len(val)
    assert stats["seed"] == 42


def test_write_outputs_roundtrips(tmp_path: Path) -> None:
    records = _synthetic(n_pages=40)
    train, val = split_records(records)
    stats = build_stats(records, train, val, seed=42)
    train_path = tmp_path / "train.jsonl"
    val_path = tmp_path / "val.jsonl"
    stats_path = tmp_path / "stats.json"
    write_outputs(train, val, stats, train_path, val_path, stats_path)
    written_train = [json.loads(line) for line in train_path.read_text().splitlines()]
    written_val = [json.loads(line) for line in val_path.read_text().splitlines()]
    assert written_train == train
    assert written_val == val
    assert json.loads(stats_path.read_text())["n_val"] == len(val)
