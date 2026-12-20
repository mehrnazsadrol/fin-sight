from __future__ import annotations

import json

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from src.eval.harness import ChromaRetriever, EvalHarness, validate_record
from src.prompt_template import PROMPT_TEMPLATE_HASH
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
    assert meta["prompt_template_version"] == "v2"
    assert meta["prompt_template_hash"] == PROMPT_TEMPLATE_HASH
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


def load_tiny_model_and_tokenizer(model_dir):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    return (
        AutoModelForCausalLM.from_pretrained(model_dir),
        AutoTokenizer.from_pretrained(model_dir),
    )


def test_injected_model_and_tokenizer_are_used(tmp_path):
    import torch

    model_dir = build_tiny_model_dir(tmp_path)
    model, tokenizer = load_tiny_model_and_tokenizer(model_dir)
    harness = EvalHarness(
        "injected-label", model=model, tokenizer=tokenizer, max_new_tokens=8
    )
    assert harness.model is model
    assert harness.tokenizer is tokenizer
    assert harness.device == next(model.parameters()).device
    assert isinstance(harness.device, torch.device)
    records = harness.run(
        QUESTIONS, run_id="injected", results_dir=str(tmp_path / "results")
    )
    assert len(records) == 2
    meta = json.loads((tmp_path / "results" / "injected" / "run_meta.json").read_text())
    assert meta["model_name_or_path"] == "injected-label"
    assert meta["device"] == str(next(model.parameters()).device)


def test_injecting_model_without_tokenizer_raises(tmp_path):
    model_dir = build_tiny_model_dir(tmp_path)
    model, tokenizer = load_tiny_model_and_tokenizer(model_dir)
    with pytest.raises(ValueError):
        EvalHarness("label", model=model)
    with pytest.raises(ValueError):
        EvalHarness("label", tokenizer=tokenizer)


def test_resume_reuses_answered_questions(tmp_path):
    model_dir = build_tiny_model_dir(tmp_path)
    harness = EvalHarness(model_dir, max_new_tokens=8)
    harness.run(QUESTIONS[:1], run_id="resume", results_dir=str(tmp_path / "results"))
    predictions_path = tmp_path / "results" / "resume" / "raw_predictions.jsonl"
    stored = json.loads(predictions_path.read_text().splitlines()[0])
    stored["prediction"] = "SENTINEL"
    predictions_path.write_text(json.dumps(stored) + "\n")
    records = harness.run(
        QUESTIONS, run_id="resume", results_dir=str(tmp_path / "results")
    )
    assert [record["id"] for record in records] == ["q1", "q2"]
    assert records[0]["prediction"] == "SENTINEL"
    lines = predictions_path.read_text().splitlines()
    assert [json.loads(line)["id"] for line in lines] == ["q1", "q2"]


def test_resume_discards_truncated_trailing_line(tmp_path):
    model_dir = build_tiny_model_dir(tmp_path)
    harness = EvalHarness(model_dir, max_new_tokens=8)
    harness.run(
        QUESTIONS[:1], run_id="truncated", results_dir=str(tmp_path / "results")
    )
    predictions_path = tmp_path / "results" / "truncated" / "raw_predictions.jsonl"
    with predictions_path.open("a") as handle:
        handle.write('{"id": "q2", "question": "wh')
    records = harness.run(
        QUESTIONS, run_id="truncated", results_dir=str(tmp_path / "results")
    )
    assert [record["id"] for record in records] == ["q1", "q2"]
    lines = predictions_path.read_text().splitlines()
    assert len(lines) == 2
    for line in lines:
        validate_record(json.loads(line))


def test_resume_discards_schema_invalid_trailing_record(tmp_path):
    from src.eval.harness import load_completed_records

    model_dir = build_tiny_model_dir(tmp_path)
    harness = EvalHarness(model_dir, max_new_tokens=8)
    harness.run(QUESTIONS[:1], run_id="invalid", results_dir=str(tmp_path / "results"))
    predictions_path = tmp_path / "results" / "invalid" / "raw_predictions.jsonl"
    with predictions_path.open("a") as handle:
        handle.write(json.dumps({"id": "q2", "question": "incomplete"}) + "\n")
    completed = load_completed_records(predictions_path)
    assert [record["id"] for record in completed] == ["q1"]
    records = harness.run(
        QUESTIONS, run_id="invalid", results_dir=str(tmp_path / "results")
    )
    assert [record["id"] for record in records] == ["q1", "q2"]
    for line in predictions_path.read_text().splitlines():
        validate_record(json.loads(line))


def test_extra_meta_recorded_and_reserved_keys_rejected(tmp_path):
    model_dir = build_tiny_model_dir(tmp_path)
    harness = EvalHarness(model_dir, max_new_tokens=8)
    harness.run(
        QUESTIONS,
        run_id="extra-meta",
        results_dir=str(tmp_path / "results"),
        extra_meta={"adapter_sha256": "abc123"},
    )
    meta = json.loads(
        (tmp_path / "results" / "extra-meta" / "run_meta.json").read_text()
    )
    assert meta["adapter_sha256"] == "abc123"
    with pytest.raises(ValueError):
        harness.run(
            QUESTIONS,
            run_id="extra-meta-clash",
            results_dir=str(tmp_path / "results"),
            extra_meta={"seed": 1},
        )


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


DOC_QUESTIONS = [
    {
        "question_id": "q1",
        "question": "What was total revenue?",
        "doc_name": "3M_2018_10K",
    },
    {
        "question_id": "q2",
        "question": "What was the billion answer?",
        "doc_name": "AES_2022_10K",
    },
]


class ScopedFakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.calls = []

    def retrieve(self, query, k, doc_name=None):
        self.calls.append((query, k, doc_name))
        return self.chunks


def test_document_scope_passes_doc_name_and_records_scope(tmp_path):
    model_dir = build_tiny_model_dir(tmp_path)
    retriever = ScopedFakeRetriever([make_chunk("c1")])
    harness = EvalHarness(
        model_dir,
        max_new_tokens=8,
        retriever=retriever,
        use_rag=True,
        retrieval_scope="document",
    )
    records = harness.run(
        DOC_QUESTIONS, run_id="doc", results_dir=str(tmp_path / "results")
    )
    assert retriever.calls == [
        (DOC_QUESTIONS[0]["question"], 4, "3M_2018_10K"),
        (DOC_QUESTIONS[1]["question"], 4, "AES_2022_10K"),
    ]
    assert [record["retrieved_chunk_ids"] for record in records] == [["c1"], ["c1"]]
    meta = json.loads((tmp_path / "results" / "doc" / "run_meta.json").read_text())
    assert meta["retrieval_scope"] == "document"


def test_shared_scope_keeps_two_argument_retrieve_call_and_records_scope(tmp_path):
    model_dir = build_tiny_model_dir(tmp_path)
    retriever = FakeRetriever([make_chunk("c1")])
    run_harness(model_dir, tmp_path, "shared", retriever=retriever, use_rag=True)
    assert retriever.calls == [
        (QUESTIONS[0]["question"], 4),
        (QUESTIONS[1]["question"], 4),
    ]
    meta = json.loads((tmp_path / "results" / "shared" / "run_meta.json").read_text())
    assert meta["retrieval_scope"] == "shared"


def test_no_rag_records_null_scope(tmp_path):
    model_dir = build_tiny_model_dir(tmp_path)
    run_harness(model_dir, tmp_path, "norag-scope")
    meta = json.loads(
        (tmp_path / "results" / "norag-scope" / "run_meta.json").read_text()
    )
    assert meta["retrieval_scope"] is None


def test_document_scope_without_doc_name_raises(tmp_path):
    model_dir = build_tiny_model_dir(tmp_path)
    harness = EvalHarness(
        model_dir,
        max_new_tokens=8,
        retriever=ScopedFakeRetriever([]),
        use_rag=True,
        retrieval_scope="document",
    )
    with pytest.raises(ValueError, match="doc_name"):
        harness.run(QUESTIONS, run_id="nodoc", results_dir=str(tmp_path / "results"))


def test_invalid_scope_and_document_scope_without_rag_raise(tmp_path):
    model_dir = build_tiny_model_dir(tmp_path)
    with pytest.raises(ValueError, match="retrieval_scope"):
        EvalHarness(model_dir, retrieval_scope="global")
    with pytest.raises(ValueError, match="use_rag"):
        EvalHarness(model_dir, retrieval_scope="document")


class RecordingCollection:
    def __init__(self):
        self.where = "unset"

    def query(self, **kwargs):
        self.where = kwargs["where"]
        return {
            "ids": [["id_0"]],
            "documents": [["revenue was billion"]],
            "metadatas": [[{"chunk_id": "c0"}]],
            "distances": [[0.1]],
        }


class ConstantEncoder:
    def encode(self, texts):
        return [[0.1, 0.2] for _ in texts]


def test_chroma_retriever_scopes_only_when_doc_name_given():
    collection = RecordingCollection()
    retriever = ChromaRetriever(collection, ConstantEncoder())
    with pytest.warns(UserWarning):
        retriever.retrieve("q", k=4)
    assert collection.where is None
    retriever.retrieve("q", k=4, doc_name="3M_2018_10K")
    assert collection.where == {
        "$and": [{"ticker": "MMM"}, {"fy": "2018"}, {"source_set": "eval"}]
    }
