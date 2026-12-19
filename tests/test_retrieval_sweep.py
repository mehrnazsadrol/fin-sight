from __future__ import annotations

import pytest

from scripts.retrieval_sweep import (
    CURRENT_COMBO,
    cap_label,
    doc_header,
    evidence_coverage,
    percentile,
    prompt_text,
    prompt_tokens,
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
META = {"ticker": "MMM", "filing": "10-K", "fy": "2018", "section": "item_7"}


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


def test_doc_header_matches_prompt_format():
    assert doc_header(2, META) == "[doc_2] (MMM 10-K FY2018 — item_7):"


def test_prompt_text_includes_only_top_k_blocks_and_question():
    metadata = {"a": META, "b": META}
    truncated = {"a": "alpha text", "b": "beta text"}
    text = prompt_text("What was capex?", ["a", "b"], metadata, truncated, k=1)
    assert "[doc_1] (MMM 10-K FY2018 — item_7):\nalpha text" in text
    assert "beta text" not in text
    assert "Question: What was capex?" in text
    assert text.startswith("<|system|>")


def test_prompt_tokens_grows_with_k():
    metadata = {"a": META, "b": META}
    truncated = {"a": "alpha text", "b": "beta text"}
    one = prompt_tokens("q?", ["a", "b"], metadata, truncated, WordTokenizer(), k=1)
    two = prompt_tokens("q?", ["a", "b"], metadata, truncated, WordTokenizer(), k=2)
    assert two > one


def test_truncate_all_caps_tokens_and_keeps_full_text_for_none():
    texts = {"a": "one two three four"}
    assert truncate_all(texts, WordTokenizer(), 2) == {"a": "one two"}
    assert truncate_all(texts, WordTokenizer(), None) == texts


def test_question_grid_covers_every_combination():
    full = {"other": OTHER, "gold": GOLD_LATE}
    metadata = {"other": META, "gold": META}
    evidence = [(EVIDENCE_TEXT, {"gold"})]
    grid = question_grid(
        "q?",
        ["other", "gold"],
        full,
        metadata,
        evidence,
        WordTokenizer(),
        ks=(1, 2),
        caps=(4, None),
    )
    assert set(grid) == {"k1_cap4", "k2_cap4", "k1_capfull", "k2_capfull"}
    assert grid["k2_cap4"]["coverage"] == 0.0
    assert grid["k2_capfull"]["coverage"] == 1.0
    assert grid["k2_capfull"]["prompt_tokens"] > grid["k2_cap4"]["prompt_tokens"]


def test_percentile_uses_the_nearest_rank():
    assert percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.95) == 10.0
    assert percentile(list(range(1, 21)), 0.95) == 19.0
    assert percentile([5], 0.95) == 5.0


def make_row(current: float, other: float, tokens: int) -> dict:
    return {
        "grid": {
            CURRENT_COMBO: {
                "k": 4,
                "cap": 180,
                "coverage": current,
                "prompt_tokens": 900,
            },
            "k8_capfull": {
                "k": 8,
                "cap": None,
                "coverage": other,
                "prompt_tokens": tokens,
            },
        }
    }


def test_summarize_reports_coverage_tokens_budget_and_paired_gain():
    rows = [make_row(0.0, 1.0, 1000), make_row(0.0, 0.0, 1600)]
    summary = summarize(rows, budget=1400, seed=42)
    cell = summary["k8_capfull"]
    assert cell["coverage"]["mean"] == 0.5
    assert cell["coverage_vs_current"]["mean_diff"] == 0.5
    assert cell["prompt_tokens_mean"] == 1300.0
    assert cell["prompt_tokens_p95"] == 1600.0
    assert cell["within_budget"] is False
    assert summary[CURRENT_COMBO]["coverage_vs_current"]["mean_diff"] == 0.0
    assert summary[CURRENT_COMBO]["within_budget"] is True
