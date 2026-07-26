from __future__ import annotations

import json

import pytest

from scripts.check_contamination import (
    CompanyResolver,
    find_doc_overlap,
    find_numeric_crossref,
    find_question_overlap,
    jaccard,
    main,
    normalize_company_name,
    normalize_question,
    parse_finqa_ticker_year,
    token_set,
    write_report,
)

SEC_ENTRIES = [
    {"cik_str": 1, "ticker": "WMT", "title": "Walmart Inc."},
    {"cik_str": 2, "ticker": "GLW", "title": "CORNING INC /NY"},
    {"cik_str": 3, "ticker": "AWK", "title": "American Water Works Company, Inc."},
    {"cik_str": 4, "ticker": "AMJB", "title": "JPMorgan Chase Financial Co. LLC"},
    {"cik_str": 5, "ticker": "JPM", "title": "JPMORGAN CHASE & CO"},
]


def make_finqa(record_id: str, question: str, numeric: float | None = 1.0) -> dict:
    return {"id": record_id, "question": question, "gold_answer_numeric": numeric}


def make_fb(
    question_id: str,
    question: str,
    company: str = "Walmart",
    fiscal_year: int = 2018,
    numeric: float | None = None,
) -> dict:
    return {
        "question_id": question_id,
        "question": question,
        "company": company,
        "fiscal_year": fiscal_year,
        "gold_answer_numeric": numeric,
    }


def test_normalize_question() -> None:
    assert (
        normalize_question("What  was the Revenue, in 2019?")
        == "what was the revenue in 2019"
    )


def test_jaccard() -> None:
    assert jaccard(token_set("a b c"), token_set("a b c")) == 1.0
    assert jaccard(token_set("a b"), token_set("c d")) == 0.0
    assert jaccard(token_set("a b c d"), token_set("a b c e")) == pytest.approx(0.6)
    assert jaccard(frozenset(), frozenset()) == 0.0


def test_parse_finqa_ticker_year() -> None:
    assert parse_finqa_ticker_year("ADI/2009/page_49.pdf-1") == ("ADI", 2009)
    assert parse_finqa_ticker_year("malformed") is None
    assert parse_finqa_ticker_year("ADI/notayear/page.pdf-1") is None


def test_normalize_company_name() -> None:
    assert normalize_company_name("Walmart Inc.") == "walmart"
    assert normalize_company_name("CORNING INC /NY") == "corning ny"
    assert (
        normalize_company_name("American Water Works Company, Inc.")
        == "american water works"
    )


def test_company_resolver_exact_and_prefix() -> None:
    resolver = CompanyResolver(SEC_ENTRIES)
    assert resolver.resolve("Walmart") == "WMT"
    assert resolver.resolve("American Water Works") == "AWK"
    assert resolver.resolve("Corning") == "GLW"
    assert resolver.resolve("Nonexistent Megacorp") is None


def test_company_resolver_aliases_beat_prefix() -> None:
    resolver = CompanyResolver(SEC_ENTRIES)
    assert resolver.resolve("JPMorgan") == "JPM"
    assert resolver.resolve("Foot Locker") == "FL"
    assert resolver.resolve("Activision Blizzard") == "ATVI"


def test_find_question_overlap_flags_identical() -> None:
    finqa = [make_finqa("WMT/2018/p1.pdf-1", "What was the revenue in 2018?")]
    fb = [make_fb("fb_1", "what was the revenue in 2018")]
    flagged, near = find_question_overlap(finqa, fb)
    assert len(flagged) == 1
    assert flagged[0]["jaccard"] == 1.0
    assert near == []


def test_find_question_overlap_same_template_different_year_is_flagged() -> None:
    finqa = [make_finqa("WMT/2018/p1.pdf-1", "what was the revenue in 2019")]
    fb = [make_fb("fb_1", "what was the revenue in 2018")]
    flagged, near = find_question_overlap(finqa, fb)
    assert len(flagged) == 1
    assert flagged[0]["jaccard"] == pytest.approx(5 / 7)
    assert near == []


def test_find_question_overlap_near_miss_band() -> None:
    finqa = [make_finqa("WMT/2018/p1.pdf-1", "what was the revenue in 2019")]
    fb = [make_fb("fb_1", "what was the net revenue in 2018")]
    flagged, near = find_question_overlap(finqa, fb)
    assert flagged == []
    assert len(near) == 1
    assert near[0]["jaccard"] == pytest.approx(5 / 8)


def test_find_question_overlap_clean() -> None:
    finqa = [make_finqa("WMT/2018/p1.pdf-1", "what portion of automobile leases end?")]
    fb = [make_fb("fb_1", "did corning have positive working capital")]
    flagged, near = find_question_overlap(finqa, fb)
    assert flagged == []
    assert near == []


def test_find_doc_overlap() -> None:
    resolver = CompanyResolver(SEC_ENTRIES)
    finqa = [
        make_finqa("WMT/2018/p1.pdf-1", "q1"),
        make_finqa("WMT/2018/p2.pdf-1", "q2"),
        make_finqa("ADI/2009/p1.pdf-1", "q3"),
    ]
    fb = [
        make_fb("fb_1", "q", company="Walmart", fiscal_year=2018),
        make_fb("fb_2", "q", company="Walmart", fiscal_year=2022),
        make_fb("fb_3", "q", company="Nonexistent Megacorp", fiscal_year=2018),
    ]
    overlaps, unmatched = find_doc_overlap(finqa, fb, resolver)
    assert overlaps == [
        {
            "ticker": "WMT",
            "year": 2018,
            "company": "Walmart",
            "finqa_records": 2,
            "financebench_questions": 1,
        }
    ]
    assert unmatched == ["Nonexistent Megacorp"]


def test_find_numeric_crossref() -> None:
    resolver = CompanyResolver(SEC_ENTRIES)
    finqa = [
        make_finqa("WMT/2018/p1.pdf-1", "q1", numeric=500.4),
        make_finqa("WMT/2018/p2.pdf-1", "q2", numeric=7.0),
        make_finqa("WMT/2018/p3.pdf-1", "q3", numeric=None),
    ]
    fb = [
        make_fb("fb_1", "q", numeric=500.4),
        make_fb("fb_2", "q", numeric=None),
        make_fb("fb_3", "q", fiscal_year=2019, numeric=7.0),
    ]
    matches = find_numeric_crossref(finqa, fb, resolver)
    assert len(matches) == 1
    assert matches[0]["finqa_id"] == "WMT/2018/p1.pdf-1"
    assert matches[0]["financebench_id"] == "fb_1"
    assert matches[0]["value"] == 500.4


def test_write_report_sections_present_when_empty(tmp_path) -> None:
    report_path = tmp_path / "report.txt"
    write_report(report_path, [], [], [], [], [], 10, 5)
    text = report_path.read_text()
    assert "[1] Question pairs with Jaccard > 0.7 (FAIL if any): 0" in text
    assert "[2] Near-miss question pairs" in text
    assert "[3] Company+year present in both datasets (log-only): 0" in text
    assert "[4] Numeric answers equal for same company+year (log-only): 0" in text
    assert "[5] FinanceBench companies with no ticker match" in text
    first_bytes = report_path.read_bytes()
    write_report(report_path, [], [], [], [], [], 10, 5)
    assert report_path.read_bytes() == first_bytes


def write_fixtures(tmp_path, finqa_question: str) -> list[str]:
    finqa_path = tmp_path / "finqa.jsonl"
    fb_path = tmp_path / "fb.jsonl"
    tickers_path = tmp_path / "tickers.json"
    report_path = tmp_path / "report.txt"
    finqa_path.write_text(
        json.dumps(make_finqa("WMT/2018/p1.pdf-1", finqa_question)) + "\n"
    )
    fb_path.write_text(
        json.dumps(make_fb("fb_1", "what was the total revenue in fiscal 2018")) + "\n"
    )
    tickers_path.write_text(
        json.dumps({str(i): entry for i, entry in enumerate(SEC_ENTRIES)})
    )
    return [
        "--finqa",
        str(finqa_path),
        "--financebench",
        str(fb_path),
        "--tickers",
        str(tickers_path),
        "--report",
        str(report_path),
    ]


def test_main_exit_zero_on_clean(tmp_path) -> None:
    argv = write_fixtures(tmp_path, "how many shares were repurchased?")
    assert main(argv) == 0
    assert (tmp_path / "report.txt").exists()


def test_main_exit_nonzero_on_overlap(tmp_path) -> None:
    argv = write_fixtures(tmp_path, "What was the total revenue in fiscal 2018?")
    assert main(argv) == 1
    text = (tmp_path / "report.txt").read_text()
    assert "J=1.000" in text
