from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from scripts.build_raft import (
    JACCARD_MAX,
    assemble_record,
    build_all,
    build_gold_chunk_text,
    filter_distractor_candidates,
    parse_finqa_id,
    per_id_rng,
    validate,
)
from src.prompt_template import REFUSAL_TEXT


class FakeTokenizer:
    def __init__(self) -> None:
        self.index: dict[str, int] = {}
        self.words: list[str] = []

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = []
        for word in text.split():
            if word not in self.index:
                self.index[word] = len(self.words)
                self.words.append(word)
            ids.append(self.index[word])
        return ids

    def decode(self, ids: list[int]) -> str:
        return " ".join(self.words[i] for i in ids)


@dataclass
class FakeChunk:
    text: str
    metadata: dict = field(default_factory=dict)


def make_chunk(text: str, chunk_id: str = "c1", ticker: str = "MSFT", fy: str = "2015"):
    return FakeChunk(
        text=text,
        metadata={
            "chunk_id": chunk_id,
            "ticker": ticker,
            "filing": "10-K",
            "fy": fy,
            "section": "item_7",
            "source_set": "corpus",
        },
    )


def make_raw(n_sentences: int = 10, gold: tuple[int, ...] = (4,)) -> dict:
    sentences = [f"sentence {i} filler words here ." for i in range(n_sentences)]
    return {
        "pre_text": sentences[:5],
        "post_text": sentences[5:],
        "table": [["year", "revenue"], ["2015", "1577"]],
        "gold_inds": {f"text_{i}": sentences[i] for i in gold},
    }


def make_record(record_id: str = "ADI/2009/page_49.pdf-1") -> dict:
    return {
        "id": record_id,
        "question": "what is the interest expense in 2009?",
        "context_text": "some context",
        "context_tables": [],
        "gold_answer_numeric": 380.0,
        "gold_answer_prose": "The answer is approximately 380.",
    }


def test_per_id_rng_deterministic_and_distinct() -> None:
    a1 = per_id_rng(42, "id-a").random()
    a2 = per_id_rng(42, "id-a").random()
    b = per_id_rng(42, "id-b").random()
    other_seed = per_id_rng(7, "id-a").random()
    assert a1 == a2
    assert a1 != b
    assert a1 != other_seed


def test_parse_finqa_id() -> None:
    assert parse_finqa_id("ADI/2009/page_49.pdf-1") == ("ADI", "2009")
    assert parse_finqa_id("weird") == ("weird", "unknown")


def test_build_gold_chunk_contains_evidence_and_table() -> None:
    raw = make_raw(gold=(4,))
    raw["gold_inds"]["table_1"] = "2015 | 1577"
    text = build_gold_chunk_text(raw, FakeTokenizer(), budget=200)
    assert "sentence 4" in text
    assert "2015 | 1577" in text
    assert "year | revenue" in text


def test_build_gold_chunk_respects_budget() -> None:
    raw = make_raw(n_sentences=100, gold=(50,))
    tokenizer = FakeTokenizer()
    text = build_gold_chunk_text(raw, tokenizer, budget=30)
    assert "sentence 50" in text
    assert len(tokenizer.encode(text)) <= 30 + 10


def test_build_gold_chunk_pads_neighbors() -> None:
    raw = make_raw(n_sentences=10, gold=(4,))
    text = build_gold_chunk_text(raw, FakeTokenizer(), budget=60)
    assert "sentence 3" in text or "sentence 5" in text


def test_build_gold_chunk_no_gold_inds_falls_back() -> None:
    raw = make_raw(gold=())
    raw["gold_inds"] = {}
    text = build_gold_chunk_text(raw, FakeTokenizer(), budget=50)
    assert text


def test_filter_drops_high_jaccard() -> None:
    gold = "alpha beta gamma delta epsilon"
    near_duplicate = make_chunk("alpha beta gamma delta zeta")
    unrelated = make_chunk("totally different words entirely present")
    kept = filter_distractor_candidates([near_duplicate, unrelated], gold, None)
    assert kept == [unrelated]
    assert JACCARD_MAX == 0.3


def test_filter_drops_numeric_leakage() -> None:
    gold = "alpha beta gamma"
    leaky = make_chunk("expense was $380 million that year")
    clean = make_chunk("revenue grew nicely in other segments")
    kept = filter_distractor_candidates([leaky, clean], gold, 380.0)
    assert kept == [clean]


def test_filter_excludes_same_ticker_fy_for_refusals() -> None:
    gold = "alpha beta gamma"
    same = make_chunk("unrelated words one", ticker="ADI", fy="2009")
    other = make_chunk("unrelated words two", ticker="MSFT", fy="2015")
    kept = filter_distractor_candidates(
        [same, other], gold, None, exclude_ticker_fy=("ADI", "2009")
    )
    assert kept == [other]


def test_assemble_record_citation_and_distractors() -> None:
    record = make_record()
    distractors = [
        make_chunk(f"distractor {i} text", chunk_id=f"c{i}") for i in range(3)
    ]
    output = assemble_record(
        record, "gold evidence text", distractors, True, FakeTokenizer(), 42
    )
    assert output["has_gold"] is True
    assert 1 <= output["gold_position"] <= 4
    assert output["answer"].endswith(f"[doc_{output['gold_position']}] (context)")
    assert output["answer"].startswith(record["gold_answer_prose"])
    assert sorted(output["distractor_ids"]) == ["c0", "c1", "c2"]
    assert "gold evidence text" in output["prompt"]
    assert "[doc_4]" in output["prompt"]
    assert "[doc_5]" not in output["prompt"]


def test_assemble_refusal_record() -> None:
    record = make_record()
    distractors = [
        make_chunk(f"distractor {i} text", chunk_id=f"c{i}") for i in range(3)
    ]
    output = assemble_record(
        record, "gold evidence text", distractors, False, FakeTokenizer(), 42
    )
    assert output["has_gold"] is False
    assert output["gold_position"] == 0
    assert output["answer"] == REFUSAL_TEXT
    assert "gold evidence text" not in output["prompt"]


def test_gold_position_varies_across_ids() -> None:
    positions = set()
    distractors = [
        make_chunk(f"distractor {i} text", chunk_id=f"c{i}") for i in range(3)
    ]
    for i in range(20):
        record = make_record(record_id=f"ADI/2009/page_{i}.pdf-1")
        output = assemble_record(
            record, "gold evidence text", distractors, True, FakeTokenizer(), 42
        )
        positions.add(output["gold_position"])
    assert len(positions) > 1


def fake_retrieve(question: str):
    return [
        make_chunk(f"corpus chunk {i} about unrelated topics", chunk_id=f"chunk_{i}")
        for i in range(20)
    ]


def build_fake_dataset(n: int = 100):
    records = []
    raw_by_id = {}
    for i in range(n):
        record_id = f"TICK{i % 7}/20{i % 20:02d}/page_{i}.pdf-1"
        records.append({**make_record(record_id), "gold_answer_numeric": None})
        raw_by_id[record_id] = make_raw()
    return records, raw_by_id


def test_build_all_refusal_fraction_and_determinism() -> None:
    records, raw_by_id = build_fake_dataset(100)
    first, first_stats = build_all(
        records, raw_by_id, fake_retrieve, FakeTokenizer(), seed=42
    )
    second, second_stats = build_all(
        records, raw_by_id, fake_retrieve, FakeTokenizer(), seed=42
    )
    assert first == second
    assert first_stats["prompt_tokens"] == second_stats["prompt_tokens"]
    assert 0.20 <= first_stats["refusal_fraction"] <= 0.30
    assert first_stats["n_records"] == 100
    different = build_all(records, raw_by_id, fake_retrieve, FakeTokenizer(), seed=7)[0]
    assert different != first


def test_validate_thresholds() -> None:
    good_stats = {
        "refusal_fraction": 0.25,
        "prompt_tokens": {"p95": 900},
    }
    outputs = [{"id": str(i)} for i in range(6000)]
    validate(outputs, good_stats)
    with pytest.raises(ValueError):
        validate(outputs[:100], good_stats)
    with pytest.raises(ValueError):
        validate(outputs, {**good_stats, "refusal_fraction": 0.10})
    with pytest.raises(ValueError):
        validate(outputs, {**good_stats, "prompt_tokens": {"p95": 1100}})


RAFT_PATH = Path("data/raft_train.jsonl")
CHROMA_PATH = Path("data/chroma_db")

try:
    import chromadb

    HAS_CHROMA = True
except ImportError:
    chromadb = None
    HAS_CHROMA = False


@pytest.mark.skipif(
    not (HAS_CHROMA and RAFT_PATH.exists() and CHROMA_PATH.exists()),
    reason="requires built raft_train.jsonl and local chroma index",
)
def test_emitted_distractors_are_corpus_only() -> None:
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    collection = client.get_collection("finsight_filings")
    distractor_ids = set()
    with RAFT_PATH.open() as handle:
        for line in handle:
            distractor_ids.update(json.loads(line)["distractor_ids"])
    assert distractor_ids
    id_list = sorted(distractor_ids)
    for start in range(0, len(id_list), 500):
        batch = id_list[start : start + 500]
        result = collection.get(ids=batch, include=["metadatas"])
        assert len(result["ids"]) == len(batch)
        for chroma_id, metadata in zip(result["ids"], result["metadatas"]):
            assert metadata["source_set"] == "corpus", chroma_id
