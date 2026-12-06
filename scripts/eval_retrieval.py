from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

from src.eval.bootstrap import bootstrap_mean_ci
from src.eval.retrieval_metrics import (
    DEFAULT_MATCH_THRESHOLD,
    MATCHERS,
    PRIMARY_MATCHER,
    RECALL_KS,
    gold_chunk_ids,
    recall_at_k,
)
from src.rag.indexer import DEFAULT_DB_PATH, SOURCE_SET_EVAL, SentenceTransformerEncoder
from src.rag.retriever import (
    DEFAULT_MIN_SCORE,
    RetrievedChunk,
    build_where,
    eval_doc_scope,
    open_collection,
    retrieve,
    retrieve_from_eval_doc,
)
from src.utils.seed import DEFAULT_SEED, set_seed

logger = logging.getLogger(__name__)

DEFAULT_EVAL_SET = "data/financebench_eval.jsonl"
DEFAULT_OUTPUT = "results/retrieval_metrics.json"
SCOPES = ("shared", "document")


def is_gold_filing(metadata: Mapping[str, Any], ticker: str, fy: str) -> bool:
    return (
        metadata.get("source_set") == SOURCE_SET_EVAL
        and metadata.get("ticker") == ticker
        and metadata.get("fy") == fy
    )


def question_metrics(
    retrieved: Sequence[RetrievedChunk],
    gold_by_method: Mapping[str, Sequence[Collection[str]]],
    ticker: str,
    fy: str,
    ks: Sequence[int] = RECALL_KS,
) -> dict[str, Any]:
    ids = [str(chunk.metadata["chroma_id"]) for chunk in retrieved]
    filing = [is_gold_filing(chunk.metadata, ticker, fy) for chunk in retrieved]
    return {
        "retrieved_ids": ids,
        "filing_hit": {str(k): any(filing[:k]) for k in ks},
        "evidence_counts": {
            method: {
                "n_evidence": len(gold),
                "n_matchable": sum(1 for gold_ids in gold if gold_ids),
                "gold_sizes": [len(gold_ids) for gold_ids in gold],
            }
            for method, gold in gold_by_method.items()
        },
        "evidence_recall": {
            method: (
                {str(k): recall_at_k(ids, gold, k) for k in ks} if any(gold) else None
            )
            for method, gold in gold_by_method.items()
        },
    }


def gold_size_stats(sizes: Sequence[int]) -> dict[str, float] | None:
    if not sizes:
        return None
    ordered = sorted(sizes)
    return {
        "median": float(statistics.median(ordered)),
        "p90": float(ordered[int(0.9 * (len(ordered) - 1))]),
        "max": float(ordered[-1]),
    }


def summarize_scope(
    rows: Sequence[Mapping[str, Any]],
    ks: Sequence[int] = RECALL_KS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "n_questions": len(rows),
        "filing_recall": {
            str(k): bootstrap_mean_ci(
                [float(row["filing_hit"][str(k)]) for row in rows], seed=seed
            )
            for k in ks
        },
        "evidence_recall": {},
    }
    for method in MATCHERS:
        scored = [
            row["evidence_recall"][method]
            for row in rows
            if row["evidence_recall"][method] is not None
        ]
        summary["evidence_recall"][method] = {
            "n_questions": len(scored),
            "n_evidence": sum(
                row["evidence_counts"][method]["n_evidence"] for row in rows
            ),
            "n_matchable_evidence": sum(
                row["evidence_counts"][method]["n_matchable"] for row in rows
            ),
            "gold_chunks_per_matchable_evidence": gold_size_stats(
                [
                    size
                    for row in rows
                    for size in row["evidence_counts"][method]["gold_sizes"]
                    if size
                ]
            ),
            **{
                str(k): (
                    bootstrap_mean_ci([item[str(k)] for item in scored], seed=seed)
                    if scored
                    else None
                )
                for k in ks
            },
        }
    return summary


def load_filing_chunks(collection: Any, doc_name: str) -> dict[str, str]:
    ticker, fy = eval_doc_scope(doc_name)
    response = collection.get(
        where=build_where(ticker, fy, SOURCE_SET_EVAL), include=["documents"]
    )
    return dict(zip(response["ids"], response["documents"]))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db-path", default=DEFAULT_DB_PATH)
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--threshold", type=float, default=DEFAULT_MATCH_THRESHOLD)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    set_seed(args.seed)
    collection = open_collection(args.db_path)
    encoder = SentenceTransformerEncoder()
    questions = [json.loads(line) for line in Path(args.eval_set).open()]
    max_k = max(RECALL_KS)
    rows: dict[str, list[dict[str, Any]]] = {scope: [] for scope in SCOPES}
    for index, item in enumerate(questions, start=1):
        filing_chunks = load_filing_chunks(collection, item["doc_name"])
        gold_by_method = {
            method: [
                gold_chunk_ids(
                    filing_chunks, evidence["evidence_text"], method, args.threshold
                )
                for evidence in item["evidence"]
            ]
            for method in MATCHERS
        }
        ticker, fy = eval_doc_scope(item["doc_name"])
        retrieved = {
            "shared": retrieve(item["question"], collection, encoder, top_k=max_k),
            "document": retrieve_from_eval_doc(
                item["question"], collection, encoder, item["doc_name"], top_k=max_k
            ),
        }
        for scope in SCOPES:
            metrics = question_metrics(
                retrieved[scope] or [], gold_by_method, ticker, fy
            )
            rows[scope].append({"question_id": item["question_id"], **metrics})
        if index % 25 == 0:
            logger.info("Scored retrieval for %d/%d questions", index, len(questions))
    result = {
        "config": {
            "eval_set": args.eval_set,
            "n_questions": len(questions),
            "ks": list(RECALL_KS),
            "primary_matcher": PRIMARY_MATCHER,
            "match_threshold": args.threshold,
            "min_score": DEFAULT_MIN_SCORE,
            "seed": args.seed,
        },
        "scopes": {
            scope: summarize_scope(rows[scope], seed=args.seed) for scope in SCOPES
        },
        "per_question": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    for scope in SCOPES:
        summary = result["scopes"][scope]
        primary = summary["evidence_recall"][PRIMARY_MATCHER]
        logger.info(
            "%s: filing R@4=%.3f | evidence R@4 (%s, n=%d)=%s",
            scope,
            summary["filing_recall"]["4"]["mean"],
            PRIMARY_MATCHER,
            primary["n_questions"],
            (primary["4"] or {}).get("mean"),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
