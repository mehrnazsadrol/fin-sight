from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from typing import Any

from src.rag.indexer import (
    COLLECTION_NAME,
    DEFAULT_DB_PATH,
    SOURCE_SET_EVAL,
    Encoder,
    SentenceTransformerEncoder,
    get_collection,
    parse_eval_doc_name,
    resolve_eval_ticker,
)

DEFAULT_TOP_K = 5
DEFAULT_MIN_SCORE = 0.3


@dataclass(frozen=True)
class RetrievedChunk:
    text: str
    score: float
    metadata: dict[str, Any]


def build_where(
    ticker: str | None,
    fy: str | None,
    source_set: str | None,
) -> dict[str, Any] | None:
    clauses: list[dict[str, Any]] = []
    if ticker is not None:
        clauses.append({"ticker": ticker})
    if fy is not None:
        clauses.append({"fy": fy})
    if source_set is not None:
        clauses.append({"source_set": source_set})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def eval_doc_scope(doc_name: str) -> tuple[str, str]:
    slug, fy, _ = parse_eval_doc_name(doc_name)
    return resolve_eval_ticker(slug), fy


def retrieve(
    query: str,
    collection: Any,
    encoder: Encoder,
    ticker: str | None = None,
    fy: str | None = None,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
    source_set: str | None = None,
) -> list[RetrievedChunk] | None:
    where = build_where(ticker, fy, source_set)
    if where is None:
        warnings.warn(
            "retrieve called with no metadata filter; querying the entire index.",
            stacklevel=2,
        )
    embedding = encoder.encode([query])[0]
    response = collection.query(
        query_embeddings=[embedding],
        n_results=top_k,
        where=where,
        include=["documents", "metadatas", "distances"],
    )
    documents = (response.get("documents") or [[]])[0]
    metadatas = (response.get("metadatas") or [[]])[0]
    distances = (response.get("distances") or [[]])[0]
    ids = (response.get("ids") or [[]])[0]
    results: list[RetrievedChunk] = []
    for text, metadata, distance, chroma_id in zip(
        documents, metadatas, distances, ids
    ):
        score = 1.0 - float(distance)
        if score < min_score:
            continue
        results.append(
            RetrievedChunk(
                text=text,
                score=score,
                metadata={**dict(metadata or {}), "chroma_id": chroma_id},
            )
        )
    if not results:
        return None
    results.sort(key=lambda chunk: chunk.score, reverse=True)
    return results


def retrieve_from_eval_doc(
    query: str,
    collection: Any,
    encoder: Encoder,
    doc_name: str,
    top_k: int = DEFAULT_TOP_K,
    min_score: float = DEFAULT_MIN_SCORE,
) -> list[RetrievedChunk] | None:
    ticker, fy = eval_doc_scope(doc_name)
    return retrieve(
        query,
        collection,
        encoder,
        ticker=ticker,
        fy=fy,
        top_k=top_k,
        min_score=min_score,
        source_set=SOURCE_SET_EVAL,
    )


def open_collection(
    db_path: str = DEFAULT_DB_PATH,
    name: str = COLLECTION_NAME,
) -> Any:
    import chromadb

    client = chromadb.PersistentClient(path=str(db_path))
    return get_collection(client, name)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Query the ChromaDB filing index for ranked chunks."
    )
    parser.add_argument("query")
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--ticker", default=None)
    parser.add_argument("--fy", default=None)
    parser.add_argument("--source-set", default=None)
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--min-score", type=float, default=DEFAULT_MIN_SCORE)
    args = parser.parse_args()
    collection = open_collection(args.db_path)
    encoder = SentenceTransformerEncoder()
    results = retrieve(
        args.query,
        collection,
        encoder,
        ticker=args.ticker,
        fy=args.fy,
        top_k=args.top_k,
        min_score=args.min_score,
        source_set=args.source_set,
    )
    if results is None:
        print("No chunks cleared the score threshold.")
        return
    for chunk in results:
        print(f"{chunk.score:.4f}\t{chunk.metadata.get('chunk_id')}\t{chunk.text[:80]}")


if __name__ == "__main__":
    main()
