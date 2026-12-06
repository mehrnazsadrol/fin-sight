from __future__ import annotations

import pytest

from src.eval.retrieval_metrics import (
    MATCHERS,
    PRIMARY_MATCHER,
    containment,
    gold_chunk_ids,
    jaccard,
    overlap_coefficient,
    recall_at_k,
    token_set,
)


def test_recall_perfect():
    assert recall_at_k(["a", "b", "c"], [{"a"}], k=1) == 1.0


def test_recall_miss():
    assert recall_at_k(["a", "b", "c"], [{"z"}], k=3) == 0.0


def test_recall_multi_gold():
    assert recall_at_k(["a", "b", "c"], [{"a"}, {"z"}], k=3) == 0.5
    assert recall_at_k(["a", "b", "c"], [{"c", "d"}], k=2) == 0.0
    assert recall_at_k(["a", "b", "c"], [{"c", "d"}], k=3) == 1.0


def test_recall_skips_unmatchable_evidence_and_raises_when_none_left():
    assert recall_at_k(["a"], [set(), {"a"}], k=1) == 1.0
    with pytest.raises(ValueError):
        recall_at_k(["a"], [set()], k=1)


def test_token_set_keeps_formatted_numbers():
    assert token_set("Capex was $1,577.5 million") == frozenset(
        {"capex", "was", "1,577.5", "million"}
    )


def test_containment_rewards_chunks_that_hold_the_evidence():
    evidence = token_set("capex was 1,577 million")
    chunk = token_set("in fy2018 capex was 1,577 million and dividends rose sharply")
    assert containment(evidence, chunk) == 1.0
    assert jaccard(evidence, chunk) == pytest.approx(4 / 10)
    assert containment(frozenset(), chunk) == 0.0
    assert jaccard(frozenset(), frozenset()) == 0.0


def test_gold_chunk_ids_by_method():
    chunks = {
        "hit": "in fy2018 capex was 1,577 million and dividends rose sharply",
        "miss": "the board approved a new share repurchase program",
    }
    evidence = "capex was 1,577 million"
    assert gold_chunk_ids(chunks, evidence, "overlap") == {"hit"}
    assert gold_chunk_ids(chunks, evidence, "containment") == {"hit"}
    assert gold_chunk_ids(chunks, evidence, "jaccard") == set()
    assert gold_chunk_ids(chunks, evidence, "jaccard", threshold=0.4) == {"hit"}


def test_overlap_matches_contained_and_split_evidence():
    short_evidence = token_set("capex was 1,577 million")
    big_chunk = token_set(
        "in fy2018 capex was 1,577 million and dividends rose sharply"
    )
    assert overlap_coefficient(short_evidence, big_chunk) == 1.0
    long_evidence = token_set(" ".join(f"word{i}" for i in range(100)))
    first_half = token_set(" ".join(f"word{i}" for i in range(50)))
    assert containment(long_evidence, first_half) == 0.5
    assert overlap_coefficient(long_evidence, first_half) == 1.0
    assert overlap_coefficient(frozenset(), big_chunk) == 0.0


def test_overlap_is_the_primary_matcher():
    assert PRIMARY_MATCHER == "overlap"
    assert next(iter(MATCHERS)) == PRIMARY_MATCHER
