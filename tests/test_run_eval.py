from __future__ import annotations

import json

from scripts.run_eval import load_questions, parse_args, resolve_device


def test_load_questions_with_limit(tmp_path) -> None:
    path = tmp_path / "eval.jsonl"
    rows = [{"question_id": f"q{i}", "question": f"question {i}"} for i in range(5)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert len(load_questions(path)) == 5
    limited = load_questions(path, limit=2)
    assert [row["question_id"] for row in limited] == ["q0", "q1"]


def test_resolve_device_passthrough() -> None:
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("mps") == "mps"
    assert resolve_device("auto") in ("cpu", "mps", "cuda")


def test_parse_args_defaults() -> None:
    args = parse_args([])
    assert args.model == "microsoft/Phi-3-mini-128k-instruct"
    assert args.rag is False
    assert args.device == "auto"
    assert args.limit is None
    args_rag = parse_args(["--rag", "--limit", "3", "--device", "cpu"])
    assert args_rag.rag is True
    assert args_rag.limit == 3
    assert args_rag.device == "cpu"


def test_parse_args_retrieval_scope() -> None:
    assert parse_args([]).retrieval_scope == "shared"
    assert parse_args(["--rag", "--retrieval-scope", "document"]).retrieval_scope == (
        "document"
    )
