from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from scripts.compare_runs import numeric_summary, parse_contrast, parse_run
from scripts.eval_retrieval import (
    gold_size_stats,
    is_gold_filing,
    load_filing_chunks,
    question_metrics,
    summarize_scope,
)
from src.rag.retriever import RetrievedChunk


def make_chunk(chroma_id: str, ticker: str, fy: str, source_set: str) -> RetrievedChunk:
    return RetrievedChunk(
        text="text",
        score=0.9,
        metadata={
            "chroma_id": chroma_id,
            "ticker": ticker,
            "fy": fy,
            "source_set": source_set,
        },
    )


RETRIEVED = [
    make_chunk("corpus-copy", "MMM", "2018", "corpus"),
    make_chunk("other-company", "KO", "2018", "eval"),
    make_chunk("gold-1", "MMM", "2018", "eval"),
    make_chunk("gold-2", "MMM", "2018", "eval"),
]


def test_is_gold_filing_requires_the_financebench_copy():
    assert is_gold_filing(RETRIEVED[2].metadata, "MMM", "2018")
    assert not is_gold_filing(RETRIEVED[0].metadata, "MMM", "2018")
    assert not is_gold_filing(RETRIEVED[1].metadata, "MMM", "2018")
    assert not is_gold_filing(RETRIEVED[2].metadata, "MMM", "2019")


def test_question_metrics_filing_and_evidence_recall():
    metrics = question_metrics(
        RETRIEVED,
        {"jaccard": [set()], "containment": [{"gold-2"}, {"absent"}]},
        "MMM",
        "2018",
        ks=(1, 3, 4),
    )
    assert metrics["retrieved_ids"] == [
        "corpus-copy",
        "other-company",
        "gold-1",
        "gold-2",
    ]
    assert metrics["filing_hit"] == {"1": False, "3": True, "4": True}
    assert metrics["evidence_counts"]["containment"] == {
        "n_evidence": 2,
        "n_matchable": 2,
        "gold_sizes": [1, 1],
    }
    assert metrics["evidence_counts"]["jaccard"] == {
        "n_evidence": 1,
        "n_matchable": 0,
        "gold_sizes": [0],
    }
    assert metrics["evidence_recall"]["jaccard"] is None
    assert metrics["evidence_recall"]["containment"] == {"1": 0.0, "3": 0.0, "4": 0.5}


def test_summarize_scope_counts_only_matchable_questions():
    counts = {
        "overlap": {"n_evidence": 2, "n_matchable": 1, "gold_sizes": [3, 0]},
        "jaccard": {"n_evidence": 2, "n_matchable": 0, "gold_sizes": [0, 0]},
        "containment": {"n_evidence": 2, "n_matchable": 1, "gold_sizes": [1, 0]},
    }
    rows = [
        {
            "filing_hit": {"1": True},
            "evidence_counts": counts,
            "evidence_recall": {
                "overlap": {"1": 1.0},
                "jaccard": None,
                "containment": {"1": 1.0},
            },
        },
        {
            "filing_hit": {"1": False},
            "evidence_counts": counts,
            "evidence_recall": {
                "overlap": {"1": 0.0},
                "jaccard": None,
                "containment": {"1": 0.0},
            },
        },
    ]
    summary = summarize_scope(rows, ks=(1,))
    assert summary["n_questions"] == 2
    assert summary["filing_recall"]["1"]["mean"] == pytest.approx(0.5)
    overlap = summary["evidence_recall"]["overlap"]
    assert overlap["n_questions"] == 2
    assert overlap["n_evidence"] == 4
    assert overlap["n_matchable_evidence"] == 2
    assert overlap["gold_chunks_per_matchable_evidence"] == {
        "median": 3.0,
        "p90": 3.0,
        "max": 3.0,
    }
    assert overlap["1"]["mean"] == pytest.approx(0.5)
    assert summary["evidence_recall"]["jaccard"] == {
        "n_questions": 0,
        "n_evidence": 4,
        "n_matchable_evidence": 0,
        "gold_chunks_per_matchable_evidence": None,
        "1": None,
    }


def test_compare_runs_argument_parsers():
    assert parse_run("ft-doc=results/x/raw.jsonl") == (
        "ft-doc",
        Path("results/x/raw.jsonl"),
    )
    assert parse_contrast("ft-doc:base-doc") == ("ft-doc", "base-doc")
    for bad in ("nopath", "=path", "name="):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_run(bad)
    for bad in ("only", ":b", "a:"):
        with pytest.raises(argparse.ArgumentTypeError):
            parse_contrast(bad)


class GetCollection:
    def __init__(self):
        self.kwargs = None

    def get(self, **kwargs):
        self.kwargs = kwargs
        return {"ids": ["eval-1", "corpus-1"], "documents": ["alpha", "beta"]}


def test_load_filing_chunks_reads_only_the_financebench_copy():
    collection = GetCollection()
    chunks = load_filing_chunks(collection, "3M_2018_10K")
    assert chunks == {"eval-1": "alpha", "corpus-1": "beta"}
    assert collection.kwargs == {
        "where": {"$and": [{"ticker": "MMM"}, {"fy": "2018"}, {"source_set": "eval"}]},
        "include": ["documents"],
    }


def test_numeric_summary_reports_n_and_ci():
    scored = {
        "n_numeric_gold": 4,
        "n_correct": 1,
        "extraction_failure_rate": 0.25,
        "per_question": [
            {"question_id": "a", "correct": True},
            {"question_id": "b", "correct": False},
            {"question_id": "c", "correct": False},
            {"question_id": "d", "correct": False},
        ],
    }
    summary = numeric_summary(scored, seed=1)
    assert summary["n_numeric_gold"] == 4
    assert summary["n_correct"] == 1
    assert summary["accuracy"]["n"] == 4
    assert summary["accuracy"]["mean"] == pytest.approx(0.25)


def test_gold_size_stats():
    assert gold_size_stats([]) is None
    assert gold_size_stats([1, 2, 3, 4, 100]) == {
        "median": 3.0,
        "p90": 4.0,
        "max": 100.0,
    }
