from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

from src.utils.seed import DEFAULT_SEED

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "microsoft/Phi-3-mini-128k-instruct"
DEFAULT_EVAL_SET = "data/financebench_eval.jsonl"


def load_questions(path: str | Path, limit: int | None = None) -> list[dict[str, Any]]:
    with Path(path).open() as handle:
        questions = [json.loads(line) for line in handle]
    return questions[:limit] if limit is not None else questions


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def build_retriever() -> Any:
    from src.eval.harness import ChromaRetriever
    from src.rag.indexer import SentenceTransformerEncoder
    from src.rag.retriever import open_collection

    return ChromaRetriever(open_collection(), SentenceTransformerEncoder())


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--rag", action="store_true")
    parser.add_argument(
        "--retrieval-scope", choices=("shared", "document"), default="shared"
    )
    parser.add_argument("--eval-set", default=DEFAULT_EVAL_SET)
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO)
    args = parse_args(argv)
    from src.eval.harness import DEFAULT_MAX_NEW_TOKENS, EvalHarness

    device = resolve_device(args.device)
    questions = load_questions(args.eval_set, args.limit)
    retriever = build_retriever() if args.rag else None
    logger.info(
        "Running %s | rag=%s | scope=%s | device=%s | questions=%d",
        args.model,
        args.rag,
        args.retrieval_scope,
        device,
        len(questions),
    )
    harness = EvalHarness(
        args.model,
        retriever=retriever,
        use_rag=args.rag,
        retrieval_scope=args.retrieval_scope,
        max_new_tokens=args.max_new_tokens or DEFAULT_MAX_NEW_TOKENS,
        device=device,
    )
    records = harness.run(
        questions,
        run_id=args.run_id,
        results_dir=args.results_dir,
        seed=args.seed,
    )
    logger.info(
        "Wrote %d records to %s/%s", len(records), args.results_dir, args.run_id
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
