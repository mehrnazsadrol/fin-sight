from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import requests

from scripts import locate_finqa_gold
from scripts.fetch_finqa_filings import (
    candidate_filings,
    eval_tickers,
    fetch_key,
    fetch_summary,
    filing_chunks,
    filing_stem,
    finqa_key,
    select_filing_keys,
    write_jsonl,
    write_report,
)
from scripts.locate_finqa_gold import (
    chunks_for_key,
    holds_all_operands,
    holds_operand,
    is_weak_operand,
    locate,
    locate_all,
    operand_value,
    page_text,
    program_operands,
    program_steps,
    strong_operands,
    text_values,
    visible_text,
    with_rendered,
)
from src.rag.edgar_fetcher import EdgarError

MANIFEST = {
    "documents": [
        {"ticker": "MMM", "source_set": "eval"},
        {"ticker": "AAPL", "source_set": "corpus"},
        {"ticker": "ko", "source_set": "eval"},
    ]
}

FILINGS = [
    {"filing_date": "2015-02-25", "accession": "0001-15-1", "cik": "1"},
    {"filing_date": "2014-02-26", "accession": "0001-14-1", "cik": "1"},
    {"filing_date": "2013-02-27", "accession": "0001-13-1", "cik": "1"},
]

RAW = {
    "id": "AAL/2014/page_18.pdf-1",
    "pre_text": ["mainline operating expenses rose as fuel costs fell ."],
    "post_text": ["fuel was 33.2% of total mainline operating expenses ."],
    "table": [["", "2014"], ["aircraft fuel", "$ 10592"]],
    "qa": {"program": "divide(10592, 33.2%)"},
}

GOLD_TEXT = (
    "Mainline operating expenses: aircraft fuel and related taxes were $10,592 "
    "million, 33.2% of total mainline operating expenses in 2014."
)
OTHER_TEXT = "Revenue passenger miles increased 2.4% in 2014 to 10,592 thousand."


def chunk(
    chunk_id: str, text: str, rendered: str | None = None, accession: str = "a"
) -> dict:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "rendered": text if rendered is None else rendered,
        "accession": accession,
        "section": "item_7",
    }


class WordTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


INDEX_FILING = {
    "filing_date": "2015-02-25",
    "accession": "0001-15-1",
    "cik": "1",
    "primary_document": "aal-10k.htm",
}


class FakeFetcher:
    def __init__(self, index=None, download_error=None, index_error=None):
        self.index = [INDEX_FILING] if index is None else index
        self.download_error = download_error
        self.index_error = index_error
        self.downloads: list[str] = []

    def get_filing_index(self, ticker: str, form_type: str) -> list[dict]:
        if self.index_error is not None:
            raise self.index_error
        return self.index

    def download_filing(self, accession, primary_document, cik, out_dir):
        self.downloads.append(accession)
        if self.download_error is not None:
            raise self.download_error
        path = Path(out_dir) / f"{accession}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Item 7. Management's Discussion\n" + GOLD_TEXT)
        return str(path)


def first_words(count: int):
    return lambda text: " ".join(text.split()[:count])


def test_finqa_key_parses_ticker_and_year():
    assert finqa_key("AAL/2014/page_18.pdf-1") == ("AAL", 2014)
    assert finqa_key("bad-id") is None


def test_eval_tickers_reads_only_eval_documents():
    assert eval_tickers(MANIFEST) == {"MMM", "KO"}


def test_select_filing_keys_drops_eval_companies_and_old_years():
    ids = [
        "AAL/2014/p.pdf-1",
        "AAL/2014/p.pdf-2",
        "MMM/2015/p.pdf-1",
        "AAL/2008/p.pdf-1",
    ]
    keys = select_filing_keys(ids, {"MMM"}, min_year=2009)
    assert keys == {("AAL", 2014): 2}


def test_candidate_filings_prefers_next_year_then_same_year():
    chosen = candidate_filings(FILINGS, 2014)
    assert [filing["accession"] for filing in chosen] == ["0001-15-1", "0001-14-1"]


def test_filing_stem_removes_dashes():
    assert filing_stem("AAL", 2014, "0001-15-1") == "AAL_2014_0001151"


def test_write_jsonl_round_trips(tmp_path: Path):
    path = tmp_path / "out" / "a.jsonl"
    write_jsonl(path, [{"a": 1}, {"b": 2}])
    assert [json.loads(line) for line in path.read_text().splitlines()] == [
        {"a": 1},
        {"b": 2},
    ]


def test_program_steps_and_operands_skip_references_and_constants():
    program = "subtract(57.6, 52.3), divide(#0, 52.3), multiply(#1, const_100)"
    assert program_steps(program)[0] == ("subtract", ["57.6", "52.3"])
    assert program_operands(program) == ["57.6", "52.3"]


def test_program_operands_keep_negative_numbers():
    assert program_operands("subtract(-5.3, 2.1)") == ["-5.3", "2.1"]


def test_program_operands_rejects_table_operations():
    assert program_operands("table_average(revenue, none)") is None


def test_operand_value_keeps_precision_and_drops_sign_and_percent():
    assert operand_value("33.2%") == (33.2, 1)
    assert operand_value("-1500") == (1500.0, 0)


def test_text_values_strip_commas():
    assert text_values("$10,592 and (2,312) or 33.2%") == [10592.0, 2312.0, 33.2]


def test_text_values_keep_comma_separated_years_apart():
    assert text_values("2014,2013 and 1,234,567") == [2014.0, 2013.0, 1234567.0]


def test_holds_operand_requires_the_printed_value():
    assert holds_operand([10592.0], "10592")
    assert not holds_operand([10592.3], "10592")
    assert not holds_operand([5.2], "5")
    assert holds_operand([33.2], "33.2%")
    assert holds_operand([5.20], "5.2")


def test_weak_operands_are_small_integers_and_years():
    assert is_weak_operand("12")
    assert is_weak_operand("100")
    assert is_weak_operand("2014")
    assert not is_weak_operand("12.5")
    assert is_weak_operand("5%")
    assert not is_weak_operand("150%")
    assert not is_weak_operand("10592")
    assert strong_operands(["2014", "10592", "33.2%"]) == ["10592", "33.2%"]


def test_holds_all_operands_requires_every_operand():
    assert holds_all_operands(GOLD_TEXT, ["10592", "33.2%"])
    assert not holds_all_operands(OTHER_TEXT, ["10592", "33.2%"])


def test_page_text_joins_text_and_table():
    text = page_text(RAW)
    assert "mainline operating expenses rose" in text
    assert "aircraft fuel $ 10592" in text


def test_locate_picks_the_chunk_with_all_operands():
    result = locate(RAW, [chunk("other", OTHER_TEXT), chunk("gold", GOLD_TEXT)])
    assert result["status"] == "ok"
    assert result["chunk_id"] == "gold"
    assert result["n_matching"] == 1
    assert result["operands"] == ["10592", "33.2%"]


def test_locate_reports_why_it_failed():
    assert locate(RAW, [])["status"] == "no_filing"
    years = {**RAW, "qa": {"program": "subtract(2014, 2010)"}}
    assert locate(years, [chunk("gold", GOLD_TEXT)])["status"] == "weak_operands"
    assert locate(RAW, [chunk("other", OTHER_TEXT)])["status"] == "no_chunk"
    table = {**RAW, "qa": {"program": "table_sum(revenue, none)"}}
    assert locate(table, [chunk("gold", GOLD_TEXT)])["status"] == "table_op"


def test_locate_matches_only_the_rendered_text():
    cut = chunk("gold", GOLD_TEXT, rendered=" ".join(GOLD_TEXT.split()[:10]))
    result = locate(RAW, [cut])
    assert result["status"] == "cut_by_cap"
    assert result["n_matching_full"] == 1


def test_with_rendered_applies_the_renderer():
    rows = with_rendered([{"chunk_id": "c", "text": "a b c d"}], first_words(2))
    assert rows[0]["rendered"] == "a b"
    assert rows[0]["text"] == "a b c d"


def test_visible_text_drops_a_number_cut_at_the_boundary():
    assert visible_text("fuel was 1,234,567 in total", "fuel was 1,234") == "fuel was "
    assert visible_text("fuel was 12", "fuel was 12") == "fuel was 12"


def test_locate_flags_two_filings_that_match_equally():
    same = locate(
        RAW,
        [
            chunk("y1", GOLD_TEXT, accession="a1"),
            chunk("y0", GOLD_TEXT, accession="a0"),
        ],
    )
    assert same["status"] == "ambiguous_filing"
    assert same["n_accessions"] == 2
    one = locate(RAW, [chunk("g1", GOLD_TEXT), chunk("g2", GOLD_TEXT + " more")])
    assert one["status"] == "ok"
    assert one["accession_margin"] is None


def test_locate_flags_weak_page_overlap():
    unrelated = chunk("odd", "Values 10592 and 33.2 appear in a lease schedule only.")
    result = locate(RAW, [unrelated], min_page_overlap=0.9)
    assert result["status"] == "weak_match"


def test_locate_all_reads_chunks_per_filing_key(tmp_path: Path):
    write_jsonl(
        tmp_path / "chunks" / "AAL_2014_0001151.jsonl", [chunk("gold", GOLD_TEXT)]
    )
    assert [row["chunk_id"] for row in chunks_for_key(tmp_path, "AAL", 2014)] == [
        "gold"
    ]
    records = [RAW, {**RAW, "id": "XYZ/2014/p.pdf-1"}]
    rows = locate_all(records, tmp_path, {("AAL", 2014)}, first_words(100))
    assert len(rows) == 1
    assert rows[0]["id"] == RAW["id"]
    assert rows[0]["status"] == "ok"
    cut_rows = locate_all(records, tmp_path, {("AAL", 2014)}, first_words(10))
    assert cut_rows[0]["status"] == "cut_by_cap"


def test_main_stamps_the_chunk_cap_on_every_location(tmp_path: Path, monkeypatch):
    write_jsonl(
        tmp_path / "chunks" / "AAL_2014_0001151.jsonl", [chunk("gold", GOLD_TEXT)]
    )
    (tmp_path / "fetch_report.json").write_text(
        json.dumps({"complete": True, "keys": [{"ticker": "AAL", "year": 2014}]})
    )
    raw_path = tmp_path / "raw.json"
    raw_path.write_text(json.dumps([RAW, {**RAW, "id": "AAL/2014/page_19.pdf-1"}]))
    monkeypatch.setattr(locate_finqa_gold, "cap_renderer", first_words)
    args = ["--raw", str(raw_path), "--sec-dir", str(tmp_path), "--chunk-cap", "240"]
    assert locate_finqa_gold.main(args) == 0
    rows = locate_finqa_gold.read_jsonl(tmp_path / "gold_locations.jsonl")
    assert len(rows) == 2
    assert all(row["chunk_cap"] == 240 for row in rows)
    summary = json.loads((tmp_path / "gold_locations_summary.json").read_text())
    assert summary["chunk_cap"] == 240


def test_filing_chunks_tags_every_chunk_with_the_filing(tmp_path: Path):
    path = tmp_path / "aal.txt"
    path.write_text("Item 7. Management's Discussion\n" + GOLD_TEXT)
    sections, records = filing_chunks(path, "AAL", 2014, INDEX_FILING, WordTokenizer())
    assert sections
    assert records
    for index, record in enumerate(records):
        assert record["chunk_id"] == f"AAL_2014_0001151_{index}"
        assert record["accession"] == "0001-15-1"
        assert record["source_set"] == "finqa"


def test_fetch_key_fetches_then_reuses_cached_filings(tmp_path: Path):
    fetcher = FakeFetcher()
    args = (tmp_path / "out", tmp_path / "raw", WordTokenizer())
    first = fetch_key(fetcher, {}, "AAL", 2014, *args)
    assert first["status"] == "ok"
    assert [filing["status"] for filing in first["filings"]] == ["fetched"]
    assert (tmp_path / "out" / "sections" / "AAL_2014_0001151.json").exists()
    second = fetch_key(fetcher, {}, "AAL", 2014, *args)
    assert [filing["status"] for filing in second["filings"]] == ["cached"]
    assert fetcher.downloads == ["0001-15-1"]


def test_fetch_key_refetches_when_sections_are_missing(tmp_path: Path):
    fetcher = FakeFetcher()
    args = (tmp_path / "out", tmp_path / "raw", WordTokenizer())
    fetch_key(fetcher, {}, "AAL", 2014, *args)
    (tmp_path / "out" / "sections" / "AAL_2014_0001151.json").unlink()
    again = fetch_key(fetcher, {}, "AAL", 2014, *args)
    assert [filing["status"] for filing in again["filings"]] == ["fetched"]


def test_fetch_key_records_network_and_edgar_errors(tmp_path: Path):
    args = (tmp_path / "out", tmp_path / "raw", WordTokenizer())
    timeout = FakeFetcher(download_error=requests.ConnectionError("reset"))
    result = fetch_key(timeout, {}, "AAL", 2014, *args)
    assert result["filings"][0]["status"].startswith("error:")
    missing = FakeFetcher(index_error=EdgarError("no cik"))
    assert fetch_key(missing, {}, "XYZ", 2014, *args)["status"] == "no_filing"
    empty = FakeFetcher(index=[])
    assert fetch_key(empty, {}, "AAL", 2014, *args)["status"] == "no_filing"


def test_fetch_report_is_written_while_running(tmp_path: Path):
    keys = Counter({("AAL", 2014): 3, ("ADI", 2010): 2})
    ordered = sorted(keys)
    report = [{"ticker": "AAL", "year": 2014, "status": "ok"}]
    summary = fetch_summary(keys, ordered, {"MMM"}, 2009, report)
    write_report(tmp_path, summary)
    saved = json.loads((tmp_path / "fetch_report.json").read_text())
    assert saved["complete"] is False
    assert saved["n_keys_done"] == 1
    assert saved["n_questions"] == 5
    assert saved["status_counts"] == {"ok": 1}
