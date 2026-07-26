from __future__ import annotations

import json

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from src.eval.harness import EvalHarness, validate_record
from src.rag.retriever import RetrievedChunk
from src.utils.seed import set_seed

VOCAB_WORDS = [
    "[UNK]",
    "revenue",
    "was",
    "billion",
    "total",
    "what",
    "the",
    "question",
    "answer",
    "financial",
]

QUESTIONS = [
    {"question_id": "q1", "question": "What was total revenue?"},
    {"question_id": "q2", "question": "What was the billion answer?"},
]


def build_tiny_model_dir(tmp_path):
    set_seed(0)
    vocab = {word: index for index, word in enumerate(VOCAB_WORDS)}
    tokenizer_object = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer_object.pre_tokenizer = WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer_object,
        unk_token="[UNK]",
        eos_token="[UNK]",
        pad_token="[UNK]",
    )
    config = GPT2Config(
        vocab_size=len(vocab),
        n_positions=512,
        n_embd=16,
        n_layer=1,
        n_head=2,
        eos_token_id=0,
        bos_token_id=0,
    )
    model = GPT2LMHeadModel(config)
    model_dir = tmp_path / "tiny_model"
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    return str(model_dir)


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    def retrieve(self, query, k):
        self.calls.append((query, k))
        return self.chunks


def make_chunk(chunk_id: str) -> RetrievedChunk:
    return RetrievedChunk(
        text="revenue was billion",
        score=0.9,
        metadata={
            "chunk_id": chunk_id,
            "ticker": "MMM",
            "filing": "10-K",
            "fy": "2018",
            "section": "MD&A",
        },
    )


def run_harness(model_dir, tmp_path, run_id, **kwargs):
    harness = EvalHarness(model_dir, max_new_tokens=8, **kwargs)
    records = harness.run(
        QUESTIONS, run_id=run_id, results_dir=str(tmp_path / "results")
    )
    return harness, records


def test_no_rag_records_and_files(tmp_path):
    model_dir = build_tiny_model_dir(tmp_path)
    _, records = run_harness(model_dir, tmp_path, "no-rag")
    assert len(records) == 2
    for record in records:
        validate_record(record)
        assert record["retrieved_chunk_ids"] == []
        assert record["prompt_tokens"] > 0
        assert record["generation_tokens"] > 0

    run_dir = tmp_path / "results" / "no-rag"
    lines = (run_dir / "raw_predictions.jsonl").read_text().splitlines()
    assert [json.loads(line)["id"] for line in lines] == ["q1", "q2"]
    meta = json.loads((run_dir / "run_meta.json").read_text())
    assert meta["use_rag"] is False
    assert meta["num_questions"] == 2
    assert meta["prompt_template_version"] == "v1"
    assert len(meta["questions_sha256"]) == 64


def test_rag_path_logs_chunk_ids(tmp_path):
    model_dir = build_tiny_model_dir(tmp_path)
    retriever = FakeRetriever([make_chunk("c1"), make_chunk("c2")])
    _, records = run_harness(
        model_dir, tmp_path, "rag", retriever=retriever, use_rag=True
    )
    assert retriever.calls == [
        (QUESTIONS[0]["question"], 4),
        (QUESTIONS[1]["question"], 4),
    ]
    for record in records:
        assert record["retrieved_chunk_ids"] == ["c1", "c2"]


def test_none_retrieval_yields_empty_chunk_ids(tmp_path):
    model_dir = build_tiny_model_dir(tmp_path)
    retriever = FakeRetriever(None)
    _, records = run_harness(
        model_dir, tmp_path, "rag-none", retriever=retriever, use_rag=True
    )
    for record in records:
        assert record["retrieved_chunk_ids"] == []


def test_deterministic_across_fresh_instances(tmp_path):
    model_dir = build_tiny_model_dir(tmp_path)
    _, first = run_harness(model_dir, tmp_path, "det-1")
    _, second = run_harness(model_dir, tmp_path, "det-2")
    assert [record["prediction"] for record in first] == [
        record["prediction"] for record in second
    ]


def test_use_rag_without_retriever_raises(tmp_path):
    model_dir = build_tiny_model_dir(tmp_path)
    with pytest.raises(ValueError):
        EvalHarness(model_dir, use_rag=True)


def test_validate_record_rejects_bad_records():
    good = {
        "id": "q1",
        "question": "q",
        "prediction": "p",
        "prompt_tokens": 3,
        "generation_tokens": 1,
        "retrieved_chunk_ids": [],
    }
    validate_record(good)
    with pytest.raises(ValueError):
        validate_record({**good, "prompt_tokens": "3"})
    missing = dict(good)
    del missing["prediction"]
    with pytest.raises(ValueError):
        validate_record(missing)
    with pytest.raises(ValueError):
        validate_record({**good, "retrieved_chunk_ids": [1]})
