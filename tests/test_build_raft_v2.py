from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.build_raft_v2 import (
    LAYOUT_GOLD_ONLY,
    LAYOUT_SAME_FILING,
    LAYOUT_TWO_FILINGS,
    MAX_ROW_TOKENS,
    SFT_MAX_ROW_TOKENS,
    SPECIAL_TOKEN_ALLOWANCE,
    ChunkStore,
    answers_agree,
    build_all,
    build_record,
    build_stats,
    check_program,
    check_row_lengths,
    constant_value,
    display_answer,
    evaluate_program,
    format_result,
    infix_expression,
    inherited_unit,
    is_clean_negative,
    load_locations,
    quote_spans,
    refusal_ids,
    scale_match,
    split_groups,
    split_rows,
)
from scripts.build_raft_v2 import main as build_main
from src.prompt_template import (
    MAX_CHUNK_TOKENS,
    PROMPT_TEMPLATE_HASH,
    REFUSAL_TEXT,
    truncate_to_tokens,
)
from src.rag import chunker


class WordTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


TOKENIZER = WordTokenizer()
GOLD_TEXT = (
    "Aircraft fuel expense was $ 5,829 million in 2015\n"
    "compared with $ 5,735 million in 2014 on higher consumption."
)
QUESTION = "what was the percent change in fuel expense from 2014 to 2015?"
PROGRAM = "subtract(5829, 5735), divide(#0, 5735)"
RAW = {
    "id": "AAL/2015/page_40.pdf-2",
    "qa": {
        "question": QUESTION,
        "program": PROGRAM,
        "answer": "1.6%",
        "exe_ans": 0.01639,
    },
}
LOCATION = {
    "id": RAW["id"],
    "status": "ok",
    "ticker": "AAL",
    "chunk_id": "AAL_2015_0001_0",
    "accession": "0001",
    "operands": ["5829", "5735"],
    "required_operands": ["5829", "5735"],
}
SIBLINGS = [
    "Passenger yields rose across regions.",
    "Fleet renewal continued with deliveries.",
    "Fuel hedging programs ended in prior years.",
    "Labor costs reflected new agreements.",
    "Regional capacity purchase expense grew.",
]
OTHERS = ("ADI", "BA", "CAT")
ALLOWED = set(OTHERS)


def chunk(chunk_id: str, text: str, ticker: str, section: str = "item_7") -> dict:
    return {
        "chunk_id": chunk_id,
        "text": text,
        "ticker": ticker,
        "filing": "10-K",
        "fy": 2015,
        "section": section,
        "accession": "0001",
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


@pytest.fixture()
def sec_dir(tmp_path: Path) -> Path:
    write_jsonl(
        tmp_path / "chunks" / "AAL_2015_0001.jsonl",
        [
            chunk("AAL_2015_0001_0", GOLD_TEXT, "AAL"),
            *(
                chunk(f"AAL_2015_0001_{i + 1}", text, "AAL")
                for i, text in enumerate(SIBLINGS)
            ),
            chunk("AAL_2015_0001_9", "Fuel was 5,829 in the hedge table.", "AAL"),
        ],
    )
    for ticker in OTHERS:
        write_jsonl(
            tmp_path / "chunks" / f"{ticker}_2012_0009.jsonl",
            [
                chunk(f"{ticker}_2012_0009_{i}", f"{ticker} {word} grew.", ticker)
                for i, word in enumerate(["revenue", "backlog", "margin"])
            ],
        )
    write_jsonl(
        tmp_path / "chunks" / "MMM_2015_0007.jsonl",
        [chunk("MMM_2015_0007_0", "MMM sales grew.", "MMM")],
    )
    write_jsonl(
        tmp_path / "gold_locations.jsonl",
        [
            {**row, "chunk_cap": MAX_CHUNK_TOKENS}
            for row in [
                LOCATION,
                {"id": "X/2015/p-1", "status": "no_chunk", "ticker": "X"},
                {"id": "MMM/2015/p-1", "status": "ok", "ticker": "MMM"},
            ]
        ],
    )
    return tmp_path


def store_for(sec_dir: Path, excluded: tuple[str, ...] = ("MMM",)) -> ChunkStore:
    return ChunkStore(
        sec_dir, lambda text: truncate_to_tokens(text, TOKENIZER), excluded
    )


def build(sec_dir: Path, seed: int, with_refusal: bool = True):
    return build_record(
        RAW, LOCATION, store_for(sec_dir), TOKENIZER, seed, with_refusal, ALLOWED
    )


def test_answers_agree_handles_rounding_scale_and_sign():
    assert answers_agree("1.6%", 0.01639)
    assert answers_agree("14.1%", 14.1)
    assert answers_agree("3,000", 3000.0)
    assert not answers_agree("-5", 5.0)
    assert not answers_agree("3000", 3100.0)
    assert answers_agree("yes", "yes")
    assert not answers_agree("no", "yes")


def test_scale_match_reports_the_factor():
    assert scale_match("3,000", 3000.0) == 1.0
    assert scale_match("1.6%", 0.01639) == 100.0
    assert scale_match("380", 3.8) == 100.0
    assert scale_match("12", 99.0) is None


def test_constant_value_covers_finqa_constants():
    assert constant_value("const_100") == 100.0
    assert constant_value("const_2") == 2.0
    assert constant_value("const_1000000") == 1_000_000.0
    assert constant_value("const_m1") == -1.0
    assert constant_value("5735") is None


def test_evaluate_program_follows_finqa_semantics():
    assert evaluate_program(PROGRAM) == pytest.approx(94 / 5735)
    assert evaluate_program("divide(10592, 33.2%)") == pytest.approx(10592 / 0.332)
    assert evaluate_program("multiply(0.5, const_100)") == pytest.approx(50.0)
    assert evaluate_program("add(4, 6), divide(#0, const_2)") == pytest.approx(5.0)
    assert evaluate_program("greater(5, 3)") == "yes"
    assert evaluate_program("table_sum(revenue, none)") is None
    assert evaluate_program("divide(5, 0)") is None
    assert evaluate_program("exp(10, 400)") is None


def test_infix_expression_nests_step_references():
    assert infix_expression(PROGRAM) == "(5829 - 5735) / 5735"
    assert infix_expression("multiply(0.5, const_100)") == "0.5 * 100"
    assert infix_expression("greater(5, 3)") == "5 > 3"


def test_format_result_keeps_small_fractions_precise():
    assert format_result(94 / 5735) == "0.0164"
    assert format_result(31903.614) == "31,903.61"
    assert format_result(3000.0) == "3,000"


def test_display_answer_uses_the_stated_finqa_answer():
    assert display_answer("1.6%", 0.01639) == "1.6%"
    assert display_answer("3989000", 3989000.0) == "3989000"
    assert display_answer("-1.8", -1.8) == "-1.8"
    assert display_answer(" 14.1 % ", 14.1) == "14.1%"
    assert display_answer("yes", "yes") == "Yes"


def test_inherited_unit_carries_shared_scale_through_sums():
    difference = "subtract(5829, 5735)"
    assert inherited_unit(GOLD_TEXT, ["5829", "5735"], difference) == (True, "million")
    assert inherited_unit(GOLD_TEXT, ["5829", "5735"], PROGRAM) == (False, None)
    mixed = "Revenue was $ 120 million and cost was 80 thousand."
    assert inherited_unit(mixed, ["120", "80"], "subtract(120, 80)") == (False, None)
    bare = "Units shipped were 120 and 80."
    assert inherited_unit(bare, ["120", "80"], "add(120, 80)") == (False, None)


def test_display_answer_adds_an_inherited_unit():
    assert display_answer("94", 94.0, (True, "million")) == "$94 million"
    assert display_answer("94", 94.0, (False, "billion")) == "94 billion"
    assert display_answer("1.6%", 0.016, (True, "million")) == "1.6%"


def test_check_program_drops_scale_ambiguous_answers():
    ambiguous = {"qa": {"program": "divide(38, 10)", "answer": "380", "exe_ans": 3.8}}
    assert check_program(ambiguous) == (None, "scale_ambiguous")
    assert check_program(RAW)[1] == "ok"
    boolean = {"qa": {"program": "greater(5, 3)", "answer": "yes", "exe_ans": "yes"}}
    assert check_program(boolean) == ("yes", "ok")


def test_quote_spans_are_verbatim_and_stay_on_their_line():
    quotes = quote_spans(GOLD_TEXT, ["5829", "5735"], context=10)
    assert quotes is not None
    assert len(quotes) == 2
    for quote in quotes:
        assert quote in GOLD_TEXT
        assert "\n" not in quote
    assert "5,829" in quotes[0]
    assert "5,735" in quotes[1]
    assert quote_spans(GOLD_TEXT, ["9999"]) is None


def test_quote_spans_merge_overlapping_windows():
    text = "Revenue was 1,200 and cost was 800 last year."
    assert quote_spans(text, ["1200", "800"]) == [text]


def test_is_clean_negative_rejects_operands_and_the_answer():
    assert is_clean_negative("Passenger yields rose.", ["5829"], 0.0164, "1.6%")
    assert not is_clean_negative("Fuel was 5,829 here.", ["5829"], 0.0164, "1.6%")
    assert not is_clean_negative("Growth was 1.6% in total.", ["5829"], 0.0164, "1.6%")
    assert is_clean_negative("Growth was 4%.", ["5829"], "yes", "yes")


def test_load_locations_keeps_ok_rows_outside_financebench(sec_dir: Path):
    assert sorted(load_locations(sec_dir)) == [
        "AAL/2015/page_40.pdf-2",
        "MMM/2015/p-1",
    ]
    assert list(load_locations(sec_dir, {"MMM"})) == [RAW["id"]]


@pytest.mark.parametrize("cap", [180, None])
def test_load_locations_rejects_locations_from_another_cap(sec_dir: Path, cap):
    row = {**LOCATION}
    if cap is not None:
        row["chunk_cap"] = cap
    write_jsonl(sec_dir / "gold_locations.jsonl", [row])
    with pytest.raises(ValueError, match="chunk_cap"):
        load_locations(sec_dir)


def test_chunk_store_drops_excluded_companies(sec_dir: Path):
    names = {path.name for path in store_for(sec_dir).paths}
    assert "MMM_2015_0007.jsonl" not in names
    assert "ADI_2012_0009.jsonl" in names


def test_build_record_emits_paired_rows_for_both_layouts(sec_dir: Path):
    layouts = set()
    for seed in range(12):
        rows, reason = build(sec_dir, seed)
        assert reason == "ok"
        answerable, refusal = rows
        layouts.add(answerable["layout"])
        assert answerable["has_gold"] and not refusal["has_gold"]
        assert refusal["answer"] == REFUSAL_TEXT
        assert refusal["id"] == f"{RAW['id']}#refusal"
        for row in rows:
            assert len(row["doc_ids"]) == 4
            assert row["group"] == "AAL"
            assert "AAL_2015_0001_9" not in row["doc_ids"]
            counts = {row["doc_tickers"].count(t) for t in row["doc_tickers"]}
            assert counts in ({4}, {2})
            if row["layout"] == LAYOUT_SAME_FILING:
                assert set(row["doc_tickers"]) == {"AAL"}
            else:
                assert row["doc_tickers"].count("AAL") == 2
        assert "AAL_2015_0001_0" not in refusal["doc_ids"]
    assert layouts == {LAYOUT_SAME_FILING, LAYOUT_TWO_FILINGS}


def test_build_record_gold_only_emits_one_grounded_doc(sec_dir: Path):
    rows, reason = build_record(
        RAW, LOCATION, store_for(sec_dir), TOKENIZER, 7, True, ALLOWED, True
    )
    assert reason == "ok"
    assert len(rows) == 1
    row = rows[0]
    assert row["has_gold"]
    assert row["layout"] == LAYOUT_GOLD_ONLY
    assert row["doc_ids"] == ["AAL_2015_0001_0"]
    assert row["gold_position"] == 1
    assert "[doc_1]" in row["prompt"] and "[doc_2]" not in row["prompt"]
    assert "[doc_1]" in row["answer"]


def test_build_record_gold_only_needs_no_negatives(tmp_path: Path):
    write_jsonl(
        tmp_path / "chunks" / "AAL_2015_0001.jsonl",
        [chunk("AAL_2015_0001_0", GOLD_TEXT, "AAL")],
    )
    store = store_for(tmp_path)
    assert build_record(RAW, LOCATION, store, TOKENIZER, 7, True, set()) == (
        [],
        "no_hard_negatives",
    )
    rows, reason = build_record(RAW, LOCATION, store, TOKENIZER, 7, True, set(), True)
    assert reason == "ok"
    assert [row["doc_ids"] for row in rows] == [["AAL_2015_0001_0"]]


def test_build_all_gold_only_has_no_refusal_rows(sec_dir: Path):
    locations = load_locations(sec_dir, {"MMM"})
    rows, reasons, _ = build_all(
        [RAW], locations, store_for(sec_dir), TOKENIZER, 7, 0.5, gold_only=True
    )
    assert reasons == {"ok": 1}
    assert [row["has_gold"] for row in rows] == [True]


def test_main_gold_only_writes_sft_files(sec_dir: Path, tmp_path: Path, monkeypatch):
    raw_path = tmp_path / "raw.json"
    raw_path.write_text(json.dumps([RAW]))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps({"documents": [{"ticker": "MMM", "source_set": "eval"}]})
    )
    out_dir = tmp_path / "out"
    monkeypatch.setattr(chunker, "get_tokenizer", lambda: TOKENIZER)
    args = ["--raw", str(raw_path), "--manifest", str(manifest)]
    args += ["--sec-dir", str(sec_dir), "--out-dir", str(out_dir), "--gold-only"]
    assert build_main(args) == 0
    assert sorted(path.name for path in out_dir.iterdir()) == [
        "sft_v2_stats.json",
        "sft_v2_train.jsonl",
        "sft_v2_val.jsonl",
    ]
    stats = json.loads((out_dir / "sft_v2_stats.json").read_text())
    assert stats["n_refusal"] == 0
    assert stats["doc_counts"] == {"1": 1}


def test_build_record_target_is_grounded_in_the_prompt(sec_dir: Path):
    answerable = build(sec_dir, 7)[0][0]
    position = answerable["gold_position"]
    assert answerable["doc_ids"][position - 1] == "AAL_2015_0001_0"
    assert "Calculation: (5829 - 5735) / 5735 = 0.0164" in answerable["answer"]
    assert answerable["answer"].endswith(f"Answer: 1.6% [doc_{position}] (item_7)")
    quoted = answerable["answer"].split("\n")[0].split(": ", 1)[1]
    for quote in quoted.split("; "):
        assert quote.strip('"') in answerable["prompt"]


def test_build_record_is_deterministic(sec_dir: Path):
    assert build(sec_dir, 7) == build(sec_dir, 7)


def test_build_record_reports_why_it_dropped(sec_dir: Path):
    store = store_for(sec_dir)
    wrong = {**RAW, "qa": {**RAW["qa"], "answer": "-1.6%"}}
    assert build_record(wrong, LOCATION, store, TOKENIZER, 7, False, ALLOWED)[1] == (
        "answer_disagrees"
    )
    missing = {**LOCATION, "chunk_id": "AAL_2015_0001_99"}
    assert build_record(RAW, missing, store, TOKENIZER, 7, False, ALLOWED)[1] == (
        "gold_missing"
    )
    other = {**LOCATION, "required_operands": ["4242"]}
    assert build_record(RAW, other, store, TOKENIZER, 7, False, ALLOWED)[1] == (
        "operand_not_shown"
    )
    reasons = {
        build_record(RAW, LOCATION, store, TOKENIZER, seed, False, set())[1]
        for seed in range(12)
    }
    assert "no_distractors" in reasons


def test_refusal_ids_target_a_quarter_of_rows():
    ids = [f"r{i}" for i in range(300)]
    chosen = refusal_ids(ids, 7, 0.25)
    assert len(chosen) == 100
    assert chosen == refusal_ids(list(reversed(ids)), 7, 0.25)


def test_split_groups_reach_the_row_share():
    counts = {f"T{i}": 10 for i in range(20)}
    counts["BIG"] = 100
    val = split_groups(counts, 7, 0.1)
    assert sum(counts[group] for group in val) >= 0.1 * sum(counts.values())
    assert val == split_groups(dict(reversed(list(counts.items()))), 7, 0.1)


def test_split_rows_keep_each_company_on_one_side():
    rows = [
        {"group": group, "id": f"{group}{i}"} for group in "ABCDE" for i in range(3)
    ]
    train, val = split_rows(rows, {"B", "D"})
    assert {row["group"] for row in val} == {"B", "D"}
    assert {row["group"] for row in train}.isdisjoint({"B", "D"})


def test_build_all_splits_first_and_keeps_distractors_on_their_side(sec_dir: Path):
    locations = load_locations(sec_dir, {"MMM"})
    rows, reasons, val_groups = build_all(
        [RAW], locations, store_for(sec_dir), TOKENIZER, 7, 0.5
    )
    assert val_groups == {"AAL"}
    assert sum(reasons.values()) == 1
    for row in rows:
        assert set(row["doc_tickers"]) == {"AAL"}


def test_build_stats_flags_financebench_and_shared_tickers(sec_dir: Path):
    rows = build(sec_dir, 7)[0]
    stats = build_stats(rows[:1], rows[1:], {"ok": 1}, TOKENIZER, 7, {"AAL"})
    assert stats["eval_ticker_hits"] == ["AAL"]
    assert stats["doc_counts"] == {4: 2}
    assert stats["refusal_fraction"] == 0.5
    assert stats["n_tickers_in_both_splits"] >= 1
    assert set(stats["layouts_by_split"]) == {"train", "val"}
    assert stats["chunk_cap"] == MAX_CHUNK_TOKENS
    assert stats["prompt_template_hash"] == PROMPT_TEMPLATE_HASH
    assert (
        stats["total_tokens_p95"]
        <= stats["total_tokens_p99"]
        <= stats["total_tokens_max"]
    )


def test_check_row_lengths_fails_when_the_target_would_be_cut():
    limit = MAX_ROW_TOKENS - SPECIAL_TOKEN_ALLOWANCE
    check_row_lengths({"total_tokens_max": limit})
    with pytest.raises(ValueError, match="target would be cut"):
        check_row_lengths({"total_tokens_max": limit + 1})


def test_check_row_lengths_uses_the_sft_limit_when_given():
    limit = SFT_MAX_ROW_TOKENS - SPECIAL_TOKEN_ALLOWANCE
    check_row_lengths({"total_tokens_max": limit}, SFT_MAX_ROW_TOKENS)
    with pytest.raises(ValueError, match="1024-token"):
        check_row_lengths({"total_tokens_max": limit + 1}, SFT_MAX_ROW_TOKENS)
