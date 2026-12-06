from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from src.rag.retriever import (
    DEFAULT_MIN_SCORE,
    RetrievedChunk,
    build_where,
    eval_doc_scope,
    retrieve,
    retrieve_from_eval_doc,
)


class FakeEncoder:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(texts)
        return [[0.1, 0.2, 0.3] for _ in texts]


class FakeCollection:
    def __init__(self, response: dict[str, Any]) -> None:
        self._response = response
        self.query_kwargs: dict[str, Any] | None = None

    def query(self, **kwargs: Any) -> dict[str, Any]:
        self.query_kwargs = kwargs
        return self._response


def make_response(
    documents: list[str],
    metadatas: list[dict[str, Any]],
    distances: list[float],
) -> dict[str, Any]:
    return {
        "ids": [[f"id_{i}" for i in range(len(documents))]],
        "documents": [documents],
        "metadatas": [metadatas],
        "distances": [distances],
    }


def test_default_min_score_constant() -> None:
    assert DEFAULT_MIN_SCORE == 0.3


def test_build_where_ticker_and_fy() -> None:
    assert build_where("AAPL", "2022", None) == {
        "$and": [{"ticker": "AAPL"}, {"fy": "2022"}]
    }


def test_build_where_ticker_only() -> None:
    assert build_where("AAPL", None, None) == {"ticker": "AAPL"}


def test_build_where_fy_only() -> None:
    assert build_where(None, "2022", None) == {"fy": "2022"}


def test_build_where_source_set_combined() -> None:
    assert build_where("AAPL", "2022", "eval") == {
        "$and": [{"ticker": "AAPL"}, {"fy": "2022"}, {"source_set": "eval"}]
    }


def test_build_where_source_set_only() -> None:
    assert build_where(None, None, "eval") == {"source_set": "eval"}


def test_build_where_none() -> None:
    assert build_where(None, None, None) is None


def test_retrieve_score_computation() -> None:
    response = make_response(["a"], [{"chunk_id": "c1"}], [0.2])
    collection = FakeCollection(response)
    results = retrieve("q", collection, FakeEncoder(), ticker="AAPL")
    assert results is not None
    assert results[0].score == pytest.approx(0.8)
    assert isinstance(results[0], RetrievedChunk)


def test_retrieve_stamps_chroma_id_from_response_ids() -> None:
    response = make_response(
        ["a", "b"], [{"chunk_id": "shared"}, {"chunk_id": "shared"}], [0.1, 0.2]
    )
    collection = FakeCollection(response)
    results = retrieve("q", collection, FakeEncoder(), ticker="AAPL")
    assert results is not None
    assert [chunk.metadata["chroma_id"] for chunk in results] == ["id_0", "id_1"]
    assert results[0].metadata["chunk_id"] == "shared"


def test_retrieve_top_k_respected() -> None:
    response = make_response(["a"], [{}], [0.1])
    collection = FakeCollection(response)
    retrieve("q", collection, FakeEncoder(), ticker="AAPL", top_k=3)
    assert collection.query_kwargs is not None
    assert collection.query_kwargs["n_results"] == 3


def test_retrieve_drops_below_min_score() -> None:
    response = make_response(
        ["keep", "drop"],
        [{"chunk_id": "k"}, {"chunk_id": "d"}],
        [0.4, 0.9],
    )
    collection = FakeCollection(response)
    results = retrieve("q", collection, FakeEncoder(), ticker="AAPL")
    assert results is not None
    assert len(results) == 1
    assert results[0].metadata["chunk_id"] == "k"


def test_retrieve_all_below_min_score_returns_none() -> None:
    response = make_response(["a", "b"], [{}, {}], [0.9, 0.95])
    collection = FakeCollection(response)
    results = retrieve("q", collection, FakeEncoder(), ticker="AAPL")
    assert results is None


def test_retrieve_empty_response_returns_none() -> None:
    response = make_response([], [], [])
    collection = FakeCollection(response)
    results = retrieve("q", collection, FakeEncoder(), ticker="AAPL")
    assert results is None


def test_retrieve_sorted_descending() -> None:
    response = make_response(
        ["low", "high", "mid"],
        [{"chunk_id": "low"}, {"chunk_id": "high"}, {"chunk_id": "mid"}],
        [0.5, 0.1, 0.3],
    )
    collection = FakeCollection(response)
    results = retrieve("q", collection, FakeEncoder(), ticker="AAPL")
    assert results is not None
    assert [chunk.metadata["chunk_id"] for chunk in results] == ["high", "mid", "low"]
    scores = [chunk.score for chunk in results]
    assert scores == sorted(scores, reverse=True)


def test_retrieve_min_score_configurable() -> None:
    response = make_response(["a"], [{}], [0.5])
    collection = FakeCollection(response)
    assert retrieve("q", collection, FakeEncoder(), ticker="AAPL") is not None
    assert (
        retrieve("q", collection, FakeEncoder(), ticker="AAPL", min_score=0.6) is None
    )


def test_retrieve_no_filter_warns() -> None:
    response = make_response(["a"], [{}], [0.1])
    collection = FakeCollection(response)
    with pytest.warns(UserWarning):
        retrieve("q", collection, FakeEncoder())
    assert collection.query_kwargs is not None
    assert collection.query_kwargs["where"] is None


def test_retrieve_passes_where_filter() -> None:
    response = make_response(["a"], [{}], [0.1])
    collection = FakeCollection(response)
    retrieve("q", collection, FakeEncoder(), ticker="AAPL", fy="2022")
    assert collection.query_kwargs is not None
    assert collection.query_kwargs["where"] == {
        "$and": [{"ticker": "AAPL"}, {"fy": "2022"}]
    }


def test_retrieve_embeds_query() -> None:
    response = make_response(["a"], [{}], [0.1])
    collection = FakeCollection(response)
    encoder = FakeEncoder()
    retrieve("what is revenue", collection, encoder, ticker="AAPL")
    assert encoder.calls == [["what is revenue"]]


@pytest.mark.parametrize(
    ("doc_name", "expected"),
    [
        ("3M_2018_10K", ("MMM", "2018")),
        ("3M_2023Q2_10Q", ("MMM", "2023Q2")),
        ("AMCOR_2022_8K_dated-2022-07-01", ("AMCR", "2022-07-01")),
        ("AES_2022_10K", ("AES", "2022")),
    ],
)
def test_eval_doc_scope_matches_indexer_metadata(doc_name, expected) -> None:
    assert eval_doc_scope(doc_name) == expected


def test_retrieve_from_eval_doc_filters_to_the_filing() -> None:
    response = make_response(["a"], [{}], [0.1])
    collection = FakeCollection(response)
    retrieve_from_eval_doc("q", collection, FakeEncoder(), "3M_2018_10K", top_k=2)
    assert collection.query_kwargs is not None
    assert collection.query_kwargs["where"] == {
        "$and": [{"ticker": "MMM"}, {"fy": "2018"}, {"source_set": "eval"}]
    }
    assert collection.query_kwargs["n_results"] == 2


def test_every_eval_question_scopes_to_exactly_one_indexed_filing() -> None:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "data" / "index_manifest.json").read_text())
    eval_keys = [
        (document["ticker"], document["fy"])
        for document in manifest["documents"]
        if document["source_set"] == "eval"
    ]
    assert len(eval_keys) == len(set(eval_keys))
    questions = [
        json.loads(line)
        for line in (root / "data" / "financebench_eval.jsonl").read_text().splitlines()
    ]
    scopes = {eval_doc_scope(question["doc_name"]) for question in questions}
    assert scopes <= set(eval_keys)
