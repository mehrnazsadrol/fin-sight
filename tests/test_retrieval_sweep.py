from __future__ import annotations

import pytest

from scripts.retrieval_sweep import (
    cap_label,
    context_tokens,
    evidence_coverage,
    percentile,
    question_grid,
    summarize,
    survives_truncation,
    truncate_all,
)


class WordTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


EVIDENCE_TEXT = "capital expenditures were 1577 million in 2018"
GOLD_EARLY = "capital expenditures were 1577 million in 2018 filler filler filler"
GOLD_LATE = "filler filler filler filler capital expenditures were 1577 million in 2018"
OTHER = "revenue grew across segments during 2019"


def test_cap_label_names_the_full_chunk():
    assert cap_label(None) == "full"
    assert cap_label(180) == "180"


def test_survives_truncation_when_evidence_is_kept():
    assert survives_truncation(
        EVIDENCE_TEXT, GOLD_EARLY, "capital expenditures were 1577"
    )


def test_survives_truncation_fails_when_evidence_is_cut():
    assert not survives_truncation(EVIDENCE_TEXT, GOLD_LATE, "filler filler filler")


def test_survives_truncation_needs_shared_tokens():
    assert not survives_truncation(EVIDENCE_TEXT, OTHER, OTHER)


def test_evidence_coverage_counts_only_gold_chunks_in_top_k():
    full = {"gold": GOLD_EARLY, "other": OTHER}
    evidence = [(EVIDENCE_TEXT, {"gold"})]
    assert evidence_coverage(["other", "gold"], full, full, evidence, k=1) == 0.0
    assert evidence_coverage(["other", "gold"], full, full, evidence, k=2) == 1.0


def test_evidence_coverage_drops_a_gold_chunk_cut_before_its_evidence():
    full = {"gold": GOLD_LATE}
    truncated = {"gold": "filler filler filler filler"}
    evidence = [(EVIDENCE_TEXT, {"gold"})]
    assert evidence_coverage(["gold"], full, truncated, evidence, k=1) == 0.0


def test_evidence_coverage_averages_over_matchable_items():
    full = {"a": GOLD_EARLY, "b": OTHER}
    evidence = [(EVIDENCE_TEXT, {"a"}), (OTHER, {"b"}), ("unmatched", set())]
    assert evidence_coverage(["a"], full, full, evidence, k=1) == 0.5


def test_evidence_coverage_rejects_no_matchable_evidence():
    with pytest.raises(ValueError):
        evidence_coverage(["a"], {"a": OTHER}, {"a": OTHER}, [("x", set())], k=1)


def test_context_tokens_sums_top_k():
    assert context_tokens(["a", "b", "c"], {"a": 3, "b": 4, "c": 5}, k=2) == 7


def test_truncate_all_caps_tokens_and_keeps_full_text_for_none():
    texts = {"a": "one two three four"}
    truncated, counts = truncate_all(texts, WordTokenizer(), 2)
    assert truncated == {"a": "one two"}
    assert counts == {"a": 2}
    full, full_counts = truncate_all(texts, WordTokenizer(), None)
    assert full == texts
    assert full_counts == {"a": 4}


def test_question_grid_covers_every_combination():
    full = {"other": OTHER, "gold": GOLD_LATE}
    evidence = [(EVIDENCE_TEXT, {"gold"})]
    grid = question_grid(
        ["other", "gold"], full, evidence, WordTokenizer(), ks=(1, 2), caps=(4, None)
    )
    assert set(grid) == {"k1_cap4", "k2_cap4", "k1_capfull", "k2_capfull"}
    assert grid["k2_cap4"]["coverage"] == 0.0
    assert grid["k2_capfull"]["coverage"] == 1.0
    assert grid["k1_cap4"]["context_tokens"] == 4


def test_percentile_picks_upper_values():
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.95) == 10.0
    assert percentile([5], 0.95) == 5.0


def test_summarize_reports_coverage_tokens_and_budget():
    rows = [
        {"grid": {"k1_cap4": {"k": 1, "cap": 4, "coverage": 1.0, "context_tokens": 4}}},
        {"grid": {"k1_cap4": {"k": 1, "cap": 4, "coverage": 0.0, "context_tokens": 8}}},
    ]
    summary = summarize(rows, budget=6, seed=42)
    cell = summary["k1_cap4"]
    assert cell["coverage"]["mean"] == 0.5
    assert cell["context_tokens_mean"] == 6.0
    assert cell["context_tokens_p95"] == 8.0
    assert cell["within_budget"] is False
