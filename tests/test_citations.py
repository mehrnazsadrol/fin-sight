from __future__ import annotations

from src.eval.citations import citation_stats


def make_record(prediction, chunk_ids):
    return {"prediction": prediction, "retrieved_chunk_ids": chunk_ids}


def test_empty_records():
    stats = citation_stats([])
    assert stats == {
        "n": 0,
        "cited": 0,
        "citation_rate": 0.0,
        "citation_validity_rate": 0.0,
    }


def test_no_citations():
    stats = citation_stats([make_record("Revenue was $5B.", ["c1", "c2"])])
    assert stats["n"] == 1
    assert stats["cited"] == 0
    assert stats["citation_rate"] == 0.0
    assert stats["citation_validity_rate"] == 0.0


def test_valid_and_invalid_citations():
    records = [
        make_record("Revenue was $5B. [doc_1]", ["c1", "c2", "c3", "c4"]),
        make_record("Margin fell. [doc_2] [doc_4]", ["c1", "c2", "c3", "c4"]),
        make_record("Cash rose. [doc_7]", ["c1", "c2", "c3", "c4"]),
        make_record("No citation here.", ["c1", "c2", "c3", "c4"]),
    ]
    stats = citation_stats(records)
    assert stats["n"] == 4
    assert stats["cited"] == 3
    assert stats["citation_rate"] == 0.75
    assert stats["citation_validity_rate"] == 2 / 3


def test_citation_out_of_range_when_no_chunks():
    stats = citation_stats([make_record("Answer. [doc_1]", [])])
    assert stats["cited"] == 1
    assert stats["citation_validity_rate"] == 0.0
